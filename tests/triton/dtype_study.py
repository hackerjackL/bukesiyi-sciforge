#!/usr/bin/env python3
"""GDN dtype study: accuracy and kernel speed for fp32 / fp16 / bf16.

The Triton GDN kernels accept all three dtypes.  What normally blocks fp32 is
an explicit policy guard copied from upstream fla, which raises before the
kernel is launched; this script measures the forward path directly
(`chunk_gated_delta_rule_fwd` + `fused_recurrent_gated_delta_rule`), so no guard
is involved and no source file is modified.

Writes:
    reports/experiments/dtype_precision.json
    reports/experiments/dtype_speed.json

Usage:
    python3 -I tests/triton/dtype_study.py [--device npu:0] [--repeats 5]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import torch_npu  # noqa: F401  (registers the NPU backend)

from mindspeed_mm.fsdp.models.qwen3_5.modeling_qwen3_5 import (
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)

DTYPES = [("float32", torch.float32),
          ("float16", torch.float16),
          ("bfloat16", torch.bfloat16)]

# Model-real GDN shape: 16 K/V heads, dk = dv = 128 (models/Qwen3.5-0.8B/config.json)
B, T, H, DK, DV = 1, 1024, 16, 128, 128


def bench(fn, iters: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0


def median_ms(fn, repeats: int, iters: int, warmup: int):
    runs = [bench(fn, iters, warmup) for _ in range(repeats)]
    return statistics.median(runs), min(runs), max(runs)


def rel_cos(a: torch.Tensor, b: torch.Tensor):
    a, b = a.float(), b.float()
    rel = ((a - b).norm() / b.norm()).item()
    cos = torch.nn.functional.cosine_similarity(
        a.flatten(), b.flatten(), dim=0).item()
    return rel, cos, (a - b).abs().max().item()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--prefill-tokens", type=int, default=T)
    args = ap.parse_args()

    torch.npu.set_device(args.device)
    torch.manual_seed(42)

    # Imported after the device is set so the kernels compile for this NPU.
    from mindspeed_mm.fsdp.ops.gdn.chunk_gated_delta_rule import (
        chunk_gated_delta_rule_fwd,
    )
    from mindspeed_mm.fsdp.ops.gdn.triton.fused_recurrent_gated_delta_rule import (
        fused_recurrent_gated_delta_rule,
    )

    Tp = args.prefill_tokens
    precision = {"shape": f"B={B},T=512,H={H},dk={DK},dv={DV}",
                 "prefill_chunk": {}, "decode_recurrent": {}}
    speed = {"environment": {
        "device": args.device, "repeats": args.repeats,
        "inner_iters": args.iters, "warmup_iters": args.warmup,
        "shape": f"B={B},T={Tp},H={H},dk={DK},dv={DV}"},
        "prefill_chunk": {}, "decode_recurrent": {}}

    for name, dt in DTYPES:
        # g is passed in *log space, un-cumsum'd*: both the kernel
        # (chunk_local_cumsum) and the torch reference (g.cumsum) cumsum it
        # internally.  Pre-cumsumming here would double-count.
        q = torch.randn(B, Tp, H, DK, device=args.device, dtype=dt)
        k = torch.randn(B, Tp, H, DK, device=args.device, dtype=dt)
        v = torch.randn(B, Tp, H, DV, device=args.device, dtype=dt)
        g = -torch.rand(B, Tp, H, device=args.device, dtype=torch.float32) * 0.1
        beta = torch.rand(B, Tp, H, device=args.device, dtype=dt)

        # ---- accuracy: prefill (chunk kernel) ----
        g_c, o_t, _A, ht_t = chunk_gated_delta_rule_fwd(
            q=q, k=k, v=v, g=g, beta=beta, scale=DK ** -0.5,
            initial_state=None, output_final_state=True)
        o_e, ht_e = torch_chunk_gated_delta_rule(
            q, k, v, g, beta, chunk_size=64,
            use_qk_l2norm_in_kernel=True, output_final_state=True)
        torch.npu.synchronize()
        rel, cos, mx = rel_cos(o_t, o_e)
        srel, _scos, _smx = rel_cos(ht_t, ht_e)
        precision["prefill_chunk"][name] = {
            "out_rel_l2": rel, "out_cos": cos, "out_max_abs": mx,
            "state_rel_l2": srel,
            "finite": bool(torch.isfinite(o_t.float()).all())}

        # ---- speed: prefill ----
        e = median_ms(lambda: torch_chunk_gated_delta_rule(
            q, k, v, g, beta, use_qk_l2norm_in_kernel=True),
            args.repeats, args.iters, args.warmup)
        t = median_ms(lambda: chunk_gated_delta_rule_fwd(
            q=q, k=k, v=v, g=g, beta=beta, scale=DK ** -0.5,
            initial_state=None, output_final_state=False),
            args.repeats, args.iters, args.warmup)
        speed["prefill_chunk"][name] = {
            "eager_ms_median": round(e[0], 4), "eager_ms_min": round(e[1], 4),
            "eager_ms_max": round(e[2], 4),
            "triton_ms_median": round(t[0], 4), "triton_ms_min": round(t[1], 4),
            "triton_ms_max": round(t[2], 4),
            "speedup_median": round(e[0] / t[0], 2)}

        # ---- decode: 1 token, initial state present ----
        q1 = torch.randn(B, 1, H, DK, device=args.device, dtype=dt)
        k1 = torch.randn(B, 1, H, DK, device=args.device, dtype=dt)
        v1 = torch.randn(B, 1, H, DV, device=args.device, dtype=dt)
        g1 = -torch.rand(B, 1, H, device=args.device, dtype=torch.float32) * 0.1
        b1 = torch.rand(B, 1, H, device=args.device, dtype=dt)
        h0 = torch.zeros(B, H, DK, DV, device=args.device, dtype=torch.float32)

        o_t2, ht_t2 = fused_recurrent_gated_delta_rule(
            q1, k1, v1, g1, b1, initial_state=h0,
            output_final_state=True, use_qk_l2norm_in_kernel=True)
        o_e2, ht_e2 = torch_recurrent_gated_delta_rule(
            q1, k1, v1, g1, b1, h0, True, use_qk_l2norm_in_kernel=True)
        torch.npu.synchronize()
        rel2, cos2, mx2 = rel_cos(o_t2, o_e2)
        srel2, _, _ = rel_cos(ht_t2, ht_e2)
        precision["decode_recurrent"][name] = {
            "out_rel_l2": rel2, "out_cos": cos2, "out_max_abs": mx2,
            "state_rel_l2": srel2,
            "finite": bool(torch.isfinite(o_t2.float()).all())}

        e2 = median_ms(lambda: torch_recurrent_gated_delta_rule(
            q1, k1, v1, g1, b1, h0, False, use_qk_l2norm_in_kernel=True),
            args.repeats, args.iters, args.warmup)
        t2 = median_ms(lambda: fused_recurrent_gated_delta_rule(
            q1, k1, v1, g1, b1, initial_state=h0,
            output_final_state=False, use_qk_l2norm_in_kernel=True),
            args.repeats, args.iters, args.warmup)
        speed["decode_recurrent"][name] = {
            "eager_ms_median": round(e2[0], 4),
            "triton_ms_median": round(t2[0], 4),
            "speedup_median": round(e2[0] / t2[0], 2)}

        print(f"{name:9s} prefill rel_l2={rel:.3e} {e[0]:.3f}->{t[0]:.3f} ms "
              f"({e[0]/t[0]:.2f}x) | decode rel_l2={rel2:.3e} "
              f"{e2[0]:.3f}->{t2[0]:.3f} ms ({e2[0]/t2[0]:.2f}x)", flush=True)

    out = ROOT / "reports/experiments"
    out.mkdir(parents=True, exist_ok=True)
    (out / "dtype_precision.json").write_text(
        json.dumps(precision, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "dtype_speed.json").write_text(
        json.dumps(speed, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote reports/experiments/dtype_precision.json")
    print("wrote reports/experiments/dtype_speed.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
