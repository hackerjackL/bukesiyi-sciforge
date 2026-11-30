# -*- coding: utf-8 -*-
"""GDN fwd chain per-sub-kernel timing — locate the hotspot for round-2 optimization.

Wraps each triton stage function called by chunk_gated_delta_rule_fwd with
NPU-event timing, then runs the full forward and reports the stage breakdown.
Usage: python3 tests/triton/gdn_stage_profile.py
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch, torch_npu  # noqa: E402

def main() -> None:
    torch.manual_seed(42)

    import mindspeed_mm.fsdp.ops.gdn.chunk_gated_delta_rule as cgr  # noqa: E402
    from mindspeed_mm.fsdp.ops.gdn.chunk_gated_delta_rule import chunk_gated_delta_rule  # noqa: E402

    STAGES = [
        "chunk_local_cumsum",
        "chunk_scaled_dot_kkt_fwd",
        "solve_tril",
        "recompute_w_u_fwd",
        "chunk_gated_delta_rule_fwd_h",
        "chunk_fwd_o",
    ]

    stats = {s: {"t": 0.0, "n": 0} for s in STAGES}
    _active = {"on": False}


    def make_wrapper(name, fn):
        def wrapper(*args, **kwargs):
            if not _active["on"]:
                return fn(*args, **kwargs)
            t0 = time.perf_counter()
            out = fn(*args, **kwargs)
            torch.npu.synchronize()
            stats[name]["t"] += (time.perf_counter() - t0) * 1000
            stats[name]["n"] += 1
            return out
        wrapper.__name__ = name
        return wrapper


    # patch the names as bound inside the chunk_gated_delta_rule module
    for s in STAGES:
        fn = getattr(cgr, s, None)
        if fn is None:
            print(f"[warn] stage {s} not bound in module, skip")
            continue
        setattr(cgr, s, make_wrapper(s, fn))

    B, T, H, dk, dv, CS = 1, 1024, 16, 128, 128, 32
    dev = "npu:0"
    q = torch.randn(B, T, H, dk, device=dev, dtype=torch.float16)
    k = torch.randn(B, T, H, dk, device=dev, dtype=torch.float16)
    v = torch.randn(B, T, H, dv, device=dev, dtype=torch.float16)
    g = -torch.rand(B, T, H, device=dev, dtype=torch.float32) * 0.1
    beta = torch.rand(B, T, H, device=dev, dtype=torch.float16)

    kw = dict(use_qk_l2norm_in_kernel=True)
    N = 60
    # autotune + compile warmup (timing off)
    for _ in range(3):
        chunk_gated_delta_rule(q, k, v, g, beta, scale=dk ** -0.5, chunk_size=CS, **kw)
    torch.npu.synchronize()

    t_all0 = time.perf_counter()
    _active["on"] = True
    for _ in range(N):
        chunk_gated_delta_rule(q, k, v, g, beta, scale=dk ** -0.5, chunk_size=CS, **kw)
    torch.npu.synchronize()
    _active["on"] = False
    total_ms = (time.perf_counter() - t_all0) * 1000 / N

    print(f"\n=== GDN fwd stage breakdown (B={B},T={T},H={H},dk={dk},dv={dv},chunk={CS}, N={N}) ===")
    print(f"total: {total_ms:.3f} ms/call")
    s = 0.0
    for name in STAGES:
        st = stats[name]
        if st["n"] == 0:
            continue
        per = st["t"] / N
        s += per
        print(f"  {name:38s} {per:8.3f} ms  ({per/total_ms*100:5.1f}%)  calls/call={st['n']/N:.0f}")
    print(f"  {'(glue/permute/other)':38s} {total_ms - s:8.3f} ms  ({(total_ms-s)/total_ms*100:5.1f}%)")

    json.dump({"total_ms": round(total_ms, 3),
               "stages": {n: {"ms_per_call": round(stats[n]["t"] / N, 4), "calls": stats[n]["n"]}
                          for n in STAGES if stats[n]["n"]}},
              open("/tmp/gdn_stage_profile.json", "w"), indent=2)
    print("saved /tmp/gdn_stage_profile.json")



if __name__ == "__main__":
    main()