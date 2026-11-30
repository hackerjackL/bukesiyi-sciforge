#!/usr/bin/env python3
"""GDN / causal_conv1d speed benchmark (Triton-Ascend vs eager).

Writes reports/final/gdn_bench.json with every repeat, median/min/max, and the
exact shapes.  Speed alone is not a correctness claim; run
tests/triton/gdn_eager_vs_triton.py for rel_l2 and tests/test_npu_operators.py
for the strict operator suite.

Usage:
    python3 tests/triton/gdn_bench.py [--repeats 5] [--device npu:0]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import torch_npu

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
torch.manual_seed(42)

import mindspeed_mm.fsdp.models.qwen3_5.modeling_qwen3_5 as mq
from mindspeed_mm.fsdp.ops.gdn.chunk_gated_delta_rule import chunk_gated_delta_rule
from mindspeed_mm.fsdp.ops.gdn.triton_core.causal_conv1d import causal_conv1d_triton

torch_chunk = mq.torch_chunk_gated_delta_rule


def bench(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1000  # ms


def summarize(name, shape, eager_runs, triton_runs):
    eager = statistics.median(eager_runs)
    triton = statistics.median(triton_runs)
    return {
        "name": name,
        "shape": shape,
        "eager_ms_runs": [round(x, 3) for x in eager_runs],
        "triton_ms_runs": [round(x, 3) for x in triton_runs],
        "eager_ms_median": round(eager, 3),
        "triton_ms_median": round(triton, 3),
        "eager_ms_min": round(min(eager_runs), 3),
        "triton_ms_min": round(min(triton_runs), 3),
        "speedup_median": round(eager / triton, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--output", default=str(ROOT / "reports/final/gdn_bench.json"))
    args = ap.parse_args()
    dev = args.device

    # ---- GDN chunk: the model's real shape ----
    Hh, dk, dv, L2 = 16, 128, 128, 1024
    q = torch.randn(1, L2, Hh, dk, device=dev, dtype=torch.float16)
    k = torch.randn(1, L2, Hh, dk, device=dev, dtype=torch.float16)
    v = torch.randn(1, L2, Hh, dv, device=dev, dtype=torch.float16)
    g = -torch.rand(1, L2, Hh, device=dev, dtype=torch.float32) * 0.1
    beta = torch.rand(1, L2, Hh, device=dev, dtype=torch.float16)

    gdn_eager, gdn_triton = [], []
    for _ in range(args.repeats):
        gdn_eager.append(bench(lambda: torch_chunk(
            q, k, v, g, beta, use_qk_l2norm_in_kernel=True)))
        gdn_triton.append(bench(lambda: chunk_gated_delta_rule(
            q, k, v, g, beta, scale=dk ** -0.5,
            use_qk_l2norm_in_kernel=True)))
    gdn = summarize(
        "gdn_chunk",
        f"B=1,T={L2},H={Hh},dk={dk},dv={dv}",
        gdn_eager, gdn_triton,
    )
    print(gdn)

    # ---- causal_conv1d ----
    B, T, D, K = 1, 1024, 1024, 4
    x = torch.randn(B, T, D, device=dev, dtype=torch.float16)
    w = torch.randn(D, K, device=dev, dtype=torch.float16)

    def conv_eager():
        return torch.nn.functional.conv1d(
            x.float().transpose(1, 2), w.float().flip(-1).unsqueeze(1),
            padding=K - 1, groups=D)

    conv_eager_ms, conv_triton_ms = [], []
    for _ in range(args.repeats):
        conv_eager_ms.append(bench(conv_eager))
        conv_triton_ms.append(bench(
            lambda: causal_conv1d_triton(x, w, H=1, bias=None, activation=None)))
    conv = summarize(
        "causal_conv1d",
        f"B={B},T={T},D={D},K={K}",
        conv_eager_ms, conv_triton_ms,
    )
    print(conv)

    out = {
        "environment": {
            "device": dev,
            "torch": torch.__version__,
            "torch_npu": getattr(torch_npu, "__version__", "unknown"),
            "cann": os.environ.get("ASCEND_HOME_PATH", ""),
            "repeats": args.repeats,
            "inner_iters": 50,
            "warmup_iters": 10,
            "note": "median of repeats; each repeat is a 50-iteration mean",
        },
        "results": {"gdn_chunk": gdn, "causal_conv1d": conv},
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
    print("wrote", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())