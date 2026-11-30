#!/usr/bin/env python3
"""Decode-time GDN kernel: Triton fused-recurrent vs the eager reference.

The chunk kernel (``tests/triton/gdn_bench.py``) covers prefill. Decoding with a
KV/state cache takes the *recurrent* branch instead, which used to fall back to
``torch_recurrent_gated_delta_rule``: five ``transpose().contiguous().float()``
copies plus a Python loop, per linear-attention layer, per generated token.

This script benchmarks the in-repo Triton fused-recurrent kernel
(``mindspeed_mm/fsdp/ops/gdn/triton/fused_recurrent_gated_delta_rule.py``)
against that eager reference on the Qwen3.5-0.8B GDN shape, and checks the
numerical agreement so the speedup cannot come from a silently wrong kernel.

Exit code is non-zero on a numerical mismatch.  JSON result is written to
``reports/final/fused_recurrent_bench.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch_npu

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
torch.manual_seed(42)

from mindspeed_mm.fsdp.models.qwen3_5.modeling_qwen3_5 import (  # noqa: E402
    torch_recurrent_gated_delta_rule,
)
from mindspeed_mm.fsdp.ops.gdn.triton.fused_recurrent_gated_delta_rule import (  # noqa: E402
    fused_recurrent_gated_delta_rule,
)

# Qwen3.5-0.8B GDN geometry: 16 K/V heads, dk = dv = 128
B, H, K, V = 1, 16, 128, 128


def make_inputs(T: int, dtype: torch.dtype, device: str):
    q = torch.randn(B, T, H, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype)
    g = -torch.rand(B, T, H, device=device, dtype=torch.float32) * 0.1
    beta = torch.rand(B, T, H, device=device, dtype=dtype)
    state = torch.randn(B, H, K, V, device=device, dtype=torch.float32)
    return q, k, v, g, beta, state


def bench(fn, iters: int = 50, warmup: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--dtype", default="bfloat16",
                    choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--output", default=str(ROOT / "reports/final/fused_recurrent_bench.json"))
    args = ap.parse_args()

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32}[args.dtype]
    dev = args.device
    rows = []

    for T in (1, 2, 4):
        q, k, v, g, beta, state = make_inputs(T, dtype, dev)
        o_ref, s_ref = torch_recurrent_gated_delta_rule(
            q, k, v, g, beta, initial_state=state.clone(),
            output_final_state=True, use_qk_l2norm_in_kernel=True)
        o_tri, s_tri = fused_recurrent_gated_delta_rule(
            q, k, v, g, beta, initial_state=state.clone(),
            output_final_state=True, use_qk_l2norm_in_kernel=True)

        d_out = (o_ref.float() - o_tri.float()).abs().max().item()
        d_state = (s_ref.float() - s_tri.float()).abs().max().item()
        cos = torch.nn.functional.cosine_similarity(
            o_ref.float().flatten(), o_tri.float().flatten(), dim=0).item()

        # tolerance scales with dtype: bf16 has ~3 decimal digits
        tol = 5e-2 if dtype in (torch.bfloat16, torch.float16) else 1e-4
        ok = d_out <= tol and d_state <= tol and cos >= 0.999

        ms_ref, ms_tri = [], []
        for _ in range(args.repeats):
            ms_ref.append(bench(lambda: torch_recurrent_gated_delta_rule(
                q, k, v, g, beta, initial_state=state,
                output_final_state=True, use_qk_l2norm_in_kernel=True)))
            ms_tri.append(bench(lambda: fused_recurrent_gated_delta_rule(
                q, k, v, g, beta, initial_state=state,
                output_final_state=True, use_qk_l2norm_in_kernel=True)))

        import statistics
        ref_med, tri_med = statistics.median(ms_ref), statistics.median(ms_tri)
        rows.append({
            "tokens_per_call": T,
            "shape": f"B={B},H={H},dk={K},dv={V}",
            "eager_ms_median": round(ref_med, 4),
            "triton_ms_median": round(tri_med, 4),
            "speedup": round(ref_med / tri_med, 2),
            "out_max_abs": round(d_out, 8),
            "state_max_abs": round(d_state, 8),
            "out_cosine": round(cos, 6),
            "passed": ok,
        })
        print(f"T={T}: eager {ref_med:.3f} ms -> triton {tri_med:.3f} ms "
              f"({ref_med / tri_med:.2f}x), out_max_abs {d_out:.2e}, "
              f"cos {cos:.6f} -> {'PASS' if ok else 'FAIL'}", flush=True)

    out = {
        "device": dev,
        "dtype": args.dtype,
        "note": ("decode-time GDN recurrence; the chunk kernel covers prefill. "
                 "T=1 is the single-token decode step, T=2 is the MTP verify "
                 "forward. Median of repeats x 50 iterations."),
        "results": rows,
        "all_passed": all(r["passed"] for r in rows),
    }
    p = Path(args.output)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", p)
    return 0 if out["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
