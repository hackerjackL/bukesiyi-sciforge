#!/usr/bin/env python3
"""
Ascend NPU operator unit tests + precision verification.
Checks the torch_npu fused operators (npu_rms_norm / npu_rotary_mul /
npu_swiglu / npu_fusion_attention) and the linear-attention path against CPU
reference implementations.

测试项:
  1. native_rms_norm:     vs torch RMSNorm CPU baseline
  2. native_rope:         vs HuggingFace RoPE CPU baseline
  3. native_silu_mul:     vs F.silu(gate) * up CPU baseline
  4. native_flash_attention: vs F.scaled_dot_product_attention CPU baseline
  5. native_linear_attention: vs Python reference implementation
"""

import os
import sys
import time
import json
import math
import torch
import torch.nn.functional as F
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch_npu

# Keep every operator comparison reproducible.
torch.manual_seed(42)

# 强制 NPU
assert torch.npu.is_available(), "NPU 不可用"
NPU = torch.device('npu:0')
print(f"✅ NPU: {torch.npu.get_device_name(0)}")


def cpu_rms_norm(x, weight, eps=1e-6):
    """CPU 参考实现"""
    variance = x.float().pow(2).mean(-1, keepdim=True)
    x_norm = x.float() * torch.rsqrt(variance + eps)
    return (x_norm * weight.float()).to(x.dtype)


def cpu_rope(x, cos, sin):
    """CPU 参考实现"""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin


def cpu_silu_mul(gate, up):
    """CPU 参考实现"""
    return F.silu(gate.float()) * up.float()


def cpu_linear_attention(q, k, v, beta, g, l2norm=True):
    """CPU 参考实现"""
    B, H, T, K = q.shape
    V = v.shape[-1]
    
    if l2norm:
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
    
    beta_f = torch.sigmoid(beta)
    g_f = torch.exp(g)
    
    state = torch.zeros(B, H, K, V, dtype=torch.float32)
    outputs = []
    
    for t in range(T):
        k_t = k[:, :, t, :]
        v_t = v[:, :, t, :]
        q_t = q[:, :, t, :]
        beta_t = beta_f[:, :, t].unsqueeze(-1)
        g_t = g_f[:, :, t].unsqueeze(-1).unsqueeze(-1)
        
        state = state * g_t
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        out_t = (state * q_t.unsqueeze(-1)).sum(dim=-2)
        outputs.append(out_t)
    
    return torch.stack(outputs, dim=2)


def compare(name, npu_val, cpu_val, max_atol=1e-2, min_cos=0.999):
    """Compare NPU and CPU results with explicit, non-negotiable thresholds.

    Both a shape/scale-sensitive check (cosine) and an absolute-error check are
    required.  The old `rtol=1.0` shortcut let a 0.518-cosine flash-attention
    result pass; that is exactly the kind of false positive this suite forbids.
    """
    npu_np = npu_val.float().cpu()
    cpu_np = cpu_val.float().cpu()

    max_diff = (npu_np - cpu_np).abs().max().item()
    mean_diff = (npu_np - cpu_np).abs().mean().item()
    cos_sim = F.cosine_similarity(npu_np.flatten().unsqueeze(0),
                                  cpu_np.flatten().unsqueeze(0)).item()

    passed = (cos_sim >= min_cos) and (max_diff <= max_atol)
    status = '✅' if passed else '❌'
    print(f"  {status} {name}: max_diff={max_diff:.6f} mean_diff={mean_diff:.6f} "
          f"cos_sim={cos_sim:.6f} (need cos>={min_cos}, max_diff<={max_atol})")

    return {
        'name': name,
        'max_diff': round(max_diff, 6),
        'mean_diff': round(mean_diff, 6),
        'cosine_similarity': round(cos_sim, 6),
        'passed': passed,
    }


def benchmark(name, fn, warmup=3, repeats=10):
    """性能基准测试"""
    # Warmup
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    
    # Benchmark
    t0 = time.time()
    for _ in range(repeats):
        fn()
    torch.npu.synchronize()
    elapsed = (time.time() - t0) / repeats
    
    print(f"  ⏱️  {name}: {elapsed*1000:.2f} ms/run")
    return {'name': name, 'time_ms': round(elapsed * 1000, 2)}


def _run_rms_norm():
    """测试 RMSNorm"""
    print("\n=== RMSNorm ===")
    from cann_ops.native_ops import native_rms_norm
    
    shapes = [(1, 32, 1024), (2, 64, 1024), (1, 128, 1024)]
    results = []
    
    for shape in shapes:
        B, S, H = shape
        x_cpu = torch.randn(B, S, H)
        w_cpu = torch.ones(H)
        x_npu = x_cpu.to(NPU)
        w_npu = w_cpu.to(NPU)
        
        cpu_out = cpu_rms_norm(x_cpu, w_cpu)
        npu_out = native_rms_norm(x_npu, w_npu)
        
        r = compare(f"rms_norm_{shape}", npu_out, cpu_out)
        results.append(r)
    
    # Benchmark
    x = torch.randn(1, 128, 1024, device=NPU, dtype=torch.bfloat16)
    w = torch.ones(1024, device=NPU, dtype=torch.bfloat16)
    benchmark("rms_norm_bf16", lambda: native_rms_norm(x, w))

    assert all(r["passed"] for r in results), results
    return results


def _run_rope():
    """测试 RoPE"""
    print("\n=== RoPE ===")
    from cann_ops.native_ops import native_rope
    
    B, H, S, D = 1, 8, 128, 64
    x = torch.randn(B, H, S, D)
    cos = torch.randn(B, 1, S, D).expand_as(x)
    sin = torch.randn(B, 1, S, D).expand_as(x)
    
    cpu_out = cpu_rope(x, cos, sin)
    npu_out = native_rope(x.to(NPU), cos.to(NPU), sin.to(NPU))
    
    r = compare("rope", npu_out, cpu_out)
    
    # Benchmark
    x_npu = x.to(NPU).to(torch.bfloat16)
    cos_npu = cos.to(NPU).to(torch.bfloat16)
    sin_npu = sin.to(NPU).to(torch.bfloat16)
    benchmark("rope_bf16", lambda: native_rope(x_npu, cos_npu, sin_npu))

    assert r["passed"], r
    return [r]


def _run_silu_mul():
    """测试 SiLU Mul"""
    print("\n=== SiLU Mul ===")
    from cann_ops.native_ops import native_silu_mul
    
    shapes = [(1, 3584), (2, 3584), (4, 3584)]
    results = []
    
    for shape in shapes:
        gate = torch.randn(shape)
        up = torch.randn(shape)
        
        cpu_out = cpu_silu_mul(gate, up)
        npu_out = native_silu_mul(gate.to(NPU), up.to(NPU))
        
        r = compare(f"silu_mul_{shape}", npu_out, cpu_out)
        results.append(r)
    
    # Benchmark
    gate = torch.randn(4, 3584, device=NPU, dtype=torch.bfloat16)
    up = torch.randn(4, 3584, device=NPU, dtype=torch.bfloat16)
    benchmark("silu_mul_bf16", lambda: native_silu_mul(gate, up))

    assert all(r["passed"] for r in results), results
    return results


def _run_flash_attention():
    """测试 Flash Attention"""
    print("\n=== Flash Attention ===")
    from cann_ops.native_ops import native_flash_attention
    
    B, N, S, D = 1, 8, 64, 64
    q = torch.randn(B, N, S, D, device=NPU, dtype=torch.bfloat16)
    k = torch.randn(B, N, S, D, device=NPU, dtype=torch.bfloat16)
    v = torch.randn(B, N, S, D, device=NPU, dtype=torch.bfloat16)
    
    try:
        npu_out = native_flash_attention(q, k, v)
        
        # CPU reference
        scale = 1.0 / math.sqrt(D)
        cpu_out = F.scaled_dot_product_attention(
            q.cpu().float(), k.cpu().float(), v.cpu().float(),
            is_causal=True, scale=scale
        )
        
        r = compare("flash_attention", npu_out, cpu_out, max_atol=2e-2, min_cos=0.999)
        
        # Benchmark
        benchmark("flash_attention_bf16", lambda: native_flash_attention(q, k, v))

        assert r["passed"], r
        return [r]
    except Exception as e:
        print(f"  ❌ Flash Attention error: {e}")
        raise AssertionError(f"flash_attention failed: {e}") from e


def _run_linear_attention():
    """测试 Linear Attention"""
    print("\n=== Linear Attention ===")
    from cann_ops.native_ops import native_linear_attention
    
    B, H, T, K, V = 1, 4, 32, 64, 64
    q = torch.randn(B, H, T, K)
    k = torch.randn(B, H, T, K)
    v = torch.randn(B, H, T, V)
    beta = torch.randn(B, H, T)
    g = torch.randn(B, H, T)
    
    cpu_out = cpu_linear_attention(q, k, v, beta, g)
    npu_out = native_linear_attention(q.to(NPU), k.to(NPU), v.to(NPU),
                                       beta.to(NPU), g.to(NPU))
    
    r = compare("linear_attention", npu_out, cpu_out, max_atol=5e-2, min_cos=0.999)
    
    # Benchmark
    q_npu = q.to(NPU).to(torch.bfloat16)
    k_npu = k.to(NPU).to(torch.bfloat16)
    v_npu = v.to(NPU).to(torch.bfloat16)
    beta_npu = beta.to(NPU).to(torch.bfloat16)
    g_npu = g.to(NPU).to(torch.bfloat16)
    benchmark("linear_attention_bf16",
              lambda: native_linear_attention(q_npu, k_npu, v_npu, beta_npu, g_npu))

    assert r["passed"], r
    return [r]


def main():
    import math
    
    print("=" * 60)
    print("Ascend NPU 算子精度 + 性能测试")
    print(f"时间: {datetime.now().isoformat()}")
    print(f"NPU: {torch.npu.get_device_name(0)}")
    print("=" * 60)
    
    all_results = {}
    all_benchmarks = []
    
    all_results['rms_norm'] = _run_rms_norm()
    all_results['rope'] = _run_rope()
    all_results['silu_mul'] = _run_silu_mul()
    all_results['flash_attention'] = _run_flash_attention()
    all_results['linear_attention'] = _run_linear_attention()
    
    # 汇总
    print("\n" + "=" * 60)
    print("汇总:")
    total = 0
    passed = 0
    for op_name, results in all_results.items():
        for r in results:
            total += 1
            if r.get('passed', False):
                passed += 1
            status = '✅' if r.get('passed', False) else '❌'
            print(f"  {status} {r['name']}: cos_sim={r.get('cosine_similarity', 'N/A')}")
    
    print(f"\n总计: {passed}/{total} 通过")
    print("=" * 60)
    
    # 保存报告
    report_file = PROJECT_ROOT / 'reports' / f'operator_test_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    report_file.parent.mkdir(exist_ok=True)
    with open(report_file, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'device': torch.npu.get_device_name(0),
            'results': all_results,
            'summary': {'total': total, 'passed': passed},
        }, f, indent=2, default=str)
    print(f"\n报告: {report_file}")
    
    return 0 if passed == total else 1


if __name__ == '__main__':
    sys.exit(main())


# ---------------------------------------------------------------------------
# pytest entry points: the runners return evidence dicts, these wrappers keep
# pytest's contract (return None) and surface a non-zero exit on any mismatch.
# ---------------------------------------------------------------------------
def test_rms_norm():
    _run_rms_norm()


def test_rope():
    _run_rope()


def test_silu_mul():
    _run_silu_mul()


def test_flash_attention():
    _run_flash_attention()


def test_linear_attention():
    _run_linear_attention()
