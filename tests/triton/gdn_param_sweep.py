# -*- coding: utf-8 -*-
"""GDN fwd single-config timing (env: GDN_FWDH_BV / GDN_FWDH_MB / GDN_CHUNK)."""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch, torch_npu  # noqa: E402

def main() -> None:
    torch.manual_seed(0)
    from mindspeed_mm.fsdp.ops.gdn.chunk_gated_delta_rule import chunk_gated_delta_rule  # noqa: E402

    B, T, H, dk, dv = 1, 1024, 16, 128, 128
    CS = int(os.environ.get("GDN_CHUNK", "32"))
    dev = "npu:0"
    q = torch.randn(B, T, H, dk, device=dev, dtype=torch.float16)
    k = torch.randn(B, T, H, dk, device=dev, dtype=torch.float16)
    v = torch.randn(B, T, H, dv, device=dev, dtype=torch.float16)
    g = -torch.rand(B, T, H, device=dev, dtype=torch.float32) * 0.1
    beta = torch.rand(B, T, H, device=dev, dtype=torch.float16)

    fn = lambda: chunk_gated_delta_rule(q, k, v, g, beta, scale=dk ** -0.5, chunk_size=CS,
                                        use_qk_l2norm_in_kernel=True)
    for _ in range(10):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        fn()
    torch.npu.synchronize()
    ms = (time.perf_counter() - t0) / 50 * 1000

    print(json.dumps({"BV": os.environ.get("GDN_FWDH_BV", "128"),
                      "MB": os.environ.get("GDN_FWDH_MB", "0"),
                      "chunk": CS, "triton_ms": round(ms, 3)}))



if __name__ == "__main__":
    main()