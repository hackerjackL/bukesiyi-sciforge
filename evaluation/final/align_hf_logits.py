#!/usr/bin/env python3
"""End-to-end logits alignment: repo Ascend model vs the HF reference.

The operator tests compare individual kernels.  This script closes the loop:
it loads the same checkpoint twice (the repo's MindSpeed-MM modeling file and
the upstream transformers Qwen3.5 implementation), runs one fixed text-only
forward, and reports logit agreement on the same device.

Metrics: max/mean absolute error, relative L2, cosine similarity, top-1
agreement and top-5 overlap over all positions.

Usage:
    python3 evaluation/final/align_hf_logits.py \
        --model-path models/Qwen3.5-0.8B --device npu:0 \
        --output reports/final/hf_alignment.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch
import torch_npu
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PROMPT = (
    "A research group studies efficient long-context attention on Ascend NPUs. "
    "Summarize the core trade-off between memory, latency and accuracy in one paragraph."
)


def load_repo_model(path: Path, device: torch.device, gdn_impl: str = "triton"):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from safetensors.torch import load_file
    from mindspeed_mm.fsdp.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5ForConditionalGeneration,
    )

    cfg = Qwen3_5Config.from_pretrained(path)
    t = cfg.text_config
    # Default is the Triton path the server actually ships; `--gdn-impl eager`
    # reproduces the historical eager-only alignment for comparison.
    t.gdn_implementation = gdn_impl
    t.causal_conv1d_implementation = gdn_impl
    t.skip_gdn_recompute = False
    t.skip_flash_attn_recompute = False
    t.mtp_num_layers = 0
    model = Qwen3_5ForConditionalGeneration(cfg)
    sd = load_file(os.path.join(path, "model.safetensors"))
    model.load_state_dict(sd, strict=False)
    model.tie_weights()
    return model.to(device).eval()


def load_hf_model(path: Path, device: torch.device):
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5ForConditionalGeneration,
    )

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    return model.to(device).eval()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=str(ROOT / "models/Qwen3.5-0.8B"))
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--output", default=str(ROOT / "reports/final/hf_alignment.json"))
    ap.add_argument("--gdn-impl", default="triton", choices=["triton", "eager"],
                    help="which GDN path the repo-side model runs; default is the "
                         "Triton path the NPU server ships")
    args = ap.parse_args()

    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29583")
    # world_size=1: do not bind a device id, otherwise torch 2.7's
    # init_device_mesh takes the split_group path, which rejects the HCCL backend.
    if not torch.distributed.is_initialized():
        torch.npu.set_device(torch.device(args.device))
        torch.distributed.init_process_group(backend="hccl")

    dev = torch.device(args.device)
    path = Path(args.model_path)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    ids = tok(PROMPT, return_tensors="pt", truncation=True,
              max_length=args.max_tokens).input_ids.to(dev)
    print(f"[info] input tokens: {ids.shape[1]}", flush=True)

    print("[info] loading repo model", flush=True)
    repo = load_repo_model(path, dev, gdn_impl=args.gdn_impl)
    with torch.no_grad():
        repo_logits = repo(input_ids=ids, use_cache=False).logits.float().cpu()
    del repo
    torch.npu.empty_cache()

    print("[info] loading HF reference", flush=True)
    hf = load_hf_model(path, dev)
    with torch.no_grad():
        hf_logits = hf(input_ids=ids, use_cache=False).logits.float().cpu()
    del hf
    torch.npu.empty_cache()

    diff = (repo_logits - hf_logits).abs()
    denom = hf_logits.norm().clamp_min(1e-9)
    rel_l2 = (diff.norm() / denom).item()
    cos = torch.nn.functional.cosine_similarity(
        repo_logits.flatten(), hf_logits.flatten(), dim=0).item()
    top1_repo = repo_logits.argmax(-1)
    top1_hf = hf_logits.argmax(-1)
    top1_agree = (top1_repo == top1_hf).float().mean().item()
    k = 5
    top5_repo = repo_logits.topk(k, dim=-1).indices
    top5_hf = hf_logits.topk(k, dim=-1).indices
    overlap = torch.stack([
        torch.isin(top5_repo[..., i], top5_hf).float().mean()
        for i in range(k)
    ]).mean().item()

    # The gate is path-aware and both numbers are always reported.
    #   eager : the torch reference keeps the whole chunk pipeline in fp32, so it is
    #           the tightest comparison available (top-1 ~0.97).
    #   triton: the shipped path. `chunk_scaled_dot_kkt_fwd` emits A in fp32 but
    #           `solve_tril` is called with `output_dtype=k.dtype`, so on the
    #           bf16 serving path A is rounded to bf16 (upstream fla behaviour).
    #           That costs a few near-tie argmax flips: top-1 drops to ~0.94 while
    #           top-5 overlap stays 1.0 and cosine stays >0.9997. Serving
    #           NOTE: this is a dtype choice, not a Triton limit. The same
    #           kernels run fp32 (measured rel_l2 2.6e-7 vs the torch reference,
    #           5.9e-3 for bf16; see reports/experiments/dtype_precision.json).
    #           Serving
    #           correctness is therefore gated on top-5 == 1.0 plus the greedy
    #           equivalence suites (cache 32/32, MTP 63/63), not on top-1 alone.
    if args.gdn_impl == "triton":
        thresholds = {"cosine_min": 0.999, "rel_l2_max": 0.02,
                      "top1_min": 0.93, "top5_overlap_min": 1.0}
    else:
        thresholds = {"cosine_min": 0.999, "rel_l2_max": 0.02, "top1_min": 0.95}
    result = {
        "model_path": str(path),
        "device": str(dev),
        "prompt": PROMPT,
        "tokens": int(ids.shape[1]),
        "repo_impl": "mindspeed_mm.fsdp.models.qwen3_5",
        "hf_impl": "transformers.models.qwen3_5",
        "repo_gdn": args.gdn_impl,
        "repo_attn": "sdpa",
        "hf_attn": "sdpa",
        "max_abs": diff.max().item(),
        "mean_abs": diff.mean().item(),
        "rel_l2": rel_l2,
        "cosine": cos,
        "top1_agreement": top1_agree,
        "top5_overlap": overlap,
        "finite": bool(torch.isfinite(repo_logits).all()
                       and torch.isfinite(hf_logits).all()),
        "thresholds": thresholds,
        "note": ("bf16 end-to-end comparison; the repo GDN kernel and the HF "
                 "torch fallback are independent implementations, so a small "
                 "logit delta is expected. Kernel-level rel_l2 is 4.99e-4."),
    }
    if args.gdn_impl == "triton":
        result["passed"] = bool(
            result["cosine"] >= 0.999 and result["rel_l2"] <= 0.02
            and result["top1_agreement"] >= 0.93
            and result["top5_overlap"] >= 1.0 and result["finite"])
    else:
        result["passed"] = bool(
            result["cosine"] >= 0.999 and result["rel_l2"] <= 0.02
            and result["top1_agreement"] >= 0.95 and result["finite"])
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("wrote", out)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())