#!/usr/bin/env python3
"""GDN chunk kernel: Triton vs the repo's eager reference (correctness only).

Exit code is non-zero on a numerical mismatch so CI can gate on it.  The JSON
result is written to reports/final/gdn_precision.json.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import torch
import torch_npu

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
def main() -> int:
    torch.manual_seed(42)

    # repo's own eager implementation as the trusted baseline
    spec = importlib.util.spec_from_file_location(
        "mq", ROOT / "mindspeed_mm/fsdp/models/qwen3_5/modeling_qwen3_5.py")
    mq = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mq)
    except Exception as e:  # noqa: BLE001
        print("module load warn:", e)

    torch_chunk = mq.torch_chunk_gated_delta_rule
    from mindspeed_mm.fsdp.ops.gdn.chunk_gated_delta_rule import chunk_gated_delta_rule  # noqa: E402

    Hh, dk, dv, L2 = 2, 32, 32, 64
    q = torch.randn(1, L2, Hh, dk, device="npu:0", dtype=torch.float16)
    k = torch.randn(1, L2, Hh, dk, device="npu:0", dtype=torch.float16)
    v = torch.randn(1, L2, Hh, dv, device="npu:0", dtype=torch.float16)
    g = -torch.rand(1, L2, Hh, device="npu:0", dtype=torch.float32) * 0.1
    beta = torch.rand(1, L2, Hh, device="npu:0", dtype=torch.float16)

    kw = dict(use_qk_l2norm_in_kernel=True)
    ref = torch_chunk(q, k, v, g, beta, **kw)
    ref = ref[0] if isinstance(ref, tuple) else ref
    o = chunk_gated_delta_rule(q, k, v, g, beta, scale=dk ** -0.5, **kw)
    o = o[0] if isinstance(o, tuple) else o

    diff = (o.float() - ref.float()).abs()
    rel_l2 = (diff.norm() / ref.float().norm().clamp_min(1e-6)).item()
    max_abs = diff.max().item()
    nan_ref = int(ref.isnan().sum())
    nan_out = int(o.isnan().sum())
    passed = (rel_l2 < 0.02) and max_abs < 0.02 and nan_ref == 0 and nan_out == 0

    result = {
        "shape": f"B=1,T={L2},H={Hh},dk={dk},dv={dv}",
        "dtype": "float16",
        "eager_shape": list(ref.shape),
        "triton_shape": list(o.shape),
        "max_abs": max_abs,
        "rel_l2": rel_l2,
        "nan_eager": nan_ref,
        "nan_triton": nan_out,
        "threshold_rel_l2": 0.02,
        "passed": bool(passed),
    }
    print("eager out:", tuple(ref.shape), "nan=", nan_ref)
    print("triton out:", tuple(o.shape), "nan=", nan_out)
    print(f"max_abs={max_abs:.6f} rel_l2={rel_l2:.6f}")
    print("TRITON == EAGER (verified)" if passed else "MISMATCH")

    out = ROOT / "reports/final/gdn_precision.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("wrote", out)
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    raise SystemExit(main())