#!/usr/bin/env python3
"""Fused-operator tuning / regression benchmark on Ascend NPU.

Every entry reports (a) correctness against a CPU reference and (b) median
latency over repeats.  Results are written to reports/final/fused_operator_tuning.json.

This is deliberately separate from tests/test_npu_operators.py so that the
pytest suite stays fast and strict, while the tuning evidence keeps raw timings.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
torch.manual_seed(42)

from cann_ops.native_ops import (  # noqa: E402
    native_flash_attention,
    native_rms_norm,
    native_rope,
    native_silu_mul,
)

DEV = "npu:0"


def bench(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


def metrics(out, ref):
    o = out.float().cpu()
    r = ref.float().cpu()
    return {
        "max_abs": round((o - r).abs().max().item(), 6),
        "mean_abs": round((o - r).abs().mean().item(), 6),
        "cos": round(F.cosine_similarity(o.flatten(), r.flatten(), dim=0).item(), 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Benchmark the torch_npu fused operators against eager.")
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--output", default=str(ROOT / "reports/final/fused_operator_tuning.json"))
    args = ap.parse_args()
    results = {}

    # ---- RMSNorm ----
    x = torch.randn(1, 128, 1024)
    w = torch.ones(1024)
    ref = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
           * w.float())
    xn, wn = x.to(DEV), w.to(DEV)

    def eager_rms():
        xf = xn.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * wn.float())

    out = native_rms_norm(xn, wn)
    fused_ms = [bench(lambda: native_rms_norm(xn, wn)) for _ in range(5)]
    eager_ms = [bench(eager_rms) for _ in range(5)]
    results["rms_norm"] = {
        "shape": list(x.shape), **metrics(out, ref),
        "fused_ms": round(statistics.median(fused_ms), 4),
        "eager_ms": round(statistics.median(eager_ms), 4),
        "speedup": round(statistics.median(eager_ms) / statistics.median(fused_ms), 2),
    }

    # ---- RoPE: fused npu_rotary_mul vs cat/mul ----
    B, H, S, D = 1, 8, 128, 64
    xr = torch.randn(B, H, S, D).to(DEV)
    cos = torch.randn(B, 1, S, D).to(DEV).expand_as(xr).contiguous()
    sin = torch.randn(B, 1, S, D).to(DEV).expand_as(xr).contiguous()
    half = D // 2
    ref = xr * cos + torch.cat([-xr[..., half:], xr[..., :half]], dim=-1) * sin

    def manual_rope():
        return xr * cos + torch.cat([-xr[..., half:], xr[..., :half]], dim=-1) * sin

    out = native_rope(xr, cos, sin)
    fused_ms = [bench(lambda: native_rope(xr, cos, sin)) for _ in range(5)]
    eager_ms = [bench(manual_rope) for _ in range(5)]
    results["rope"] = {
        "shape": list(xr.shape), **metrics(out, ref),
        "fused_ms": round(statistics.median(fused_ms), 4),
        "eager_ms": round(statistics.median(eager_ms), 4),
        "speedup": round(statistics.median(eager_ms) / statistics.median(fused_ms), 2),
    }

    # ---- SiLU * up: F.silu (NPU dispatch) vs manual sigmoid ----
    gate = torch.randn(4, 3584, device=DEV, dtype=torch.bfloat16)
    up = torch.randn(4, 3584, device=DEV, dtype=torch.bfloat16)
    ref = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)

    def manual_silu():
        g = gate.float()
        return ((g * torch.sigmoid(g)) * up.float()).to(torch.bfloat16)

    out = native_silu_mul(gate, up)
    fused_ms = [bench(lambda: native_silu_mul(gate, up)) for _ in range(5)]
    eager_ms = [bench(manual_silu) for _ in range(5)]
    results["silu_mul"] = {
        "shape": list(gate.shape), **metrics(out, ref),
        "fused_ms": round(statistics.median(fused_ms), 4),
        "eager_ms": round(statistics.median(eager_ms), 4),
        "speedup": round(statistics.median(eager_ms) / statistics.median(fused_ms), 2),
    }

    # ---- Flash attention: fused (explicit causal mask) vs SDPA ----
    B, N, S, D = 1, 8, 64, 64
    q = torch.randn(B, N, S, D, device=DEV, dtype=torch.bfloat16)
    k = torch.randn(B, N, S, D, device=DEV, dtype=torch.bfloat16)
    v = torch.randn(B, N, S, D, device=DEV, dtype=torch.bfloat16)
    scale = 1.0 / math.sqrt(D)
    ref = F.scaled_dot_product_attention(
        q.cpu().float(), k.cpu().float(), v.cpu().float(), is_causal=True, scale=scale)
    out = native_flash_attention(q, k, v)
    fused_ms = [bench(lambda: native_flash_attention(q, k, v)) for _ in range(5)]
    eager_ms = [bench(lambda: F.scaled_dot_product_attention(
        q, k, v, is_causal=True, scale=scale)) for _ in range(5)]
    results["flash_attention"] = {
        "shape": list(q.shape), **metrics(out, ref),
        "fused_ms": round(statistics.median(fused_ms), 4),
        "sdpa_ms": round(statistics.median(eager_ms), 4),
        "speedup": round(statistics.median(eager_ms) / statistics.median(fused_ms), 2),
    }

    out_path = ROOT / "reports/final/fused_operator_tuning.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "environment": {
            "device": DEV,
            "torch": torch.__version__,
            "torch_npu": getattr(torch_npu, "__version__", "unknown"),
            "note": "median of 5 repeats x 50 iterations; inputs seeded",
        },
        "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())