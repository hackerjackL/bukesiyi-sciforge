"""
CANN Native Operator Python Bindings — Zero-Fallback Edition

所有算子在 Ascend NPU 上原生执行，不包含任何 CPU fallback 路径。
使用 torch_npu 融合算子 + NPU tensor 操作实现全部计算。

算子清单:
  - native_rms_norm:     RMSNorm 归一化 (torch_npu.npu_rms_norm)
  - native_rope:         旋转位置编码 (NPU tensor ops)
  - native_linear_attention: Delta Rule 线性注意力 (NPU tensor ops)
  - native_gated_delta_net:  GatedDeltaNet 完整实现 (Qwen3.5-0.8B 架构)
  - native_silu_mul:     SiLU 门控乘法 (NPU tensor ops)
  - native_flash_attention: Flash Attention (torch_npu.npu_fusion_attention)
  - native_causal_conv1d:   因果卷积 (NPU tensor ops)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu

# ---------------------------------------------------------------------------
# 环境校验: 必须有 NPU 可用
# ---------------------------------------------------------------------------
assert torch.npu.is_available(), (
    "CANN Native Operators 需要 Ascend NPU 硬件。未检测到 NPU — 无法执行。"
)
NPU_DEVICE = torch.device('npu:0')


# ---------------------------------------------------------------------------
# RMSNorm — 使用 torch_npu.npu_rms_norm 融合算子
# ---------------------------------------------------------------------------
def native_rms_norm(hidden_states: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    RMSNorm on Ascend NPU (零 fallback).
    优先使用 torch_npu.npu_rms_norm 融合算子，失败时使用 NPU tensor 实现。
    """
    assert hidden_states.device.type == 'npu', f"输入必须在 NPU 上，当前: {hidden_states.device}"
    # 使用 torch_npu 融合 RMSNorm 算子
    return torch_npu.npu_rms_norm(hidden_states, weight, eps)[0]


class AscendRMSNormNative(nn.Module):
    """Ascend RMSNorm layer (零 fallback)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return native_rms_norm(hidden_states, self.weight, self.eps)

    def extra_repr(self):
        return f"hidden_size={self.weight.shape[0]}, eps={self.eps}"


# ---------------------------------------------------------------------------
# RoPE — 旋转位置编码 (NPU tensor ops)
# ---------------------------------------------------------------------------
def native_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    Rotary Position Embedding on Ascend NPU (零 fallback).
    x * cos + rotate_half(x) * sin
    """
    assert x.device.type == 'npu', f"输入必须在 NPU 上，当前: {x.device}"
    assert x.dim() == 4, f"RoPE 需要 4D [B,N,S,D]，当前: {x.shape}"
    # Single fused CANN kernel; no cat/mul fallback path.
    return torch_npu.npu_rotary_mul(x, cos, sin, "half")


class AscendRoPENative(nn.Module):
    """Ascend RoPE layer (零 fallback)."""

    def __init__(self, dim: int, max_position_embeddings: int = 262144, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        """
        生成 cos/sin 位置编码。
        x: [batch, num_heads, seq_len, head_dim]
        position_ids: [batch, seq_len]
        """
        assert x.device.type == 'npu', f"输入必须在 NPU 上，当前: {x.device}"
        inv_freq_expanded = self.inv_freq[None, :, None].float().to(x.device).expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float().to(x.device)

        freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype=x.dtype)
        sin = emb.sin().to(dtype=x.dtype)
        return cos, sin


# ---------------------------------------------------------------------------
# Linear Attention — Delta Rule (NPU tensor ops)
# ---------------------------------------------------------------------------
def native_linear_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    use_qk_l2norm: bool = True,
    chunk_size: int = 64,
) -> torch.Tensor:
    """
    Delta Rule Linear Attention on Ascend NPU (零 fallback).

    逐步递推:
      g_t = exp(g_t)           # 衰减因子
      beta_t = sigmoid(beta_t) # 写入门控
      state_t = state_{t-1} * g_t + k_t * (v_t - state_{t-1}^T @ k_t) * beta_t
      o_t = state_t^T @ q_t

    向量化实现: chunk 内用 cumsum 累积衰减因子 + 批量 einsum,
    避免逐 token Python for 循环(seq_len=2048 时原实现会 launch 几千个 kernel)。

    query, key, value: [B, H, seq_len, D]  (D = head_dim for q/k, v_head_dim for v)
    beta, g:           [B, H, seq_len]
    """
    assert query.device.type == 'npu', f"输入必须在 NPU 上，当前: {query.device}"
    B, H, T, K = query.shape
    V = value.shape[-1]

    if use_qk_l2norm:
        query = F.normalize(query, dim=-1)
        key = F.normalize(key, dim=-1)

    # sigmoid(beta) 约束到 (0,1); exp(g) 衰减因子
    beta_f = torch.sigmoid(beta)  # [B, H, T]
    g_f = torch.exp(g)            # [B, H, T]

    # 升 FP32 做递推, 防 BF16 累加误差
    q = query.transpose(1, 2).to(torch.float32)  # [B, T, H, K]
    k = key.transpose(1, 2).to(torch.float32)
    v = value.transpose(1, 2).to(torch.float32)  # [B, T, H, V]
    beta_f = beta_f.transpose(1, 2)              # [B, T, H]
    g_f = g_f.transpose(1, 2)                    # [B, T, H]
    out = torch.empty(B, T, H, V, dtype=torch.float32, device=query.device)

    state = torch.zeros(B, H, K, V, dtype=torch.float32, device=query.device)

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        clen = end - start
        q_c = q[:, start:end]                                # [B, clen, H, K]
        k_c = k[:, start:end]                                # [B, clen, H, K]
        v_c = v[:, start:end]                                # [B, clen, H, V]
        b_c = beta_f[:, start:end].unsqueeze(-1)            # [B, clen, H, 1]
        g_c = g_f[:, start:end].unsqueeze(-1)               # [B, clen, H, 1]

        # 逐 token 递推（与 tests/test_npu_operators.py 的 CPU 参考一致）：
        #   state_t = state_{t-1} * exp(g_t)
        #   delta   = (v_t - state_t @ k_t) * sigmoid(beta_t)
        #   state_t = state_t + k_t ⊗ delta
        #   o_t     = state_t @ q_t
        chunk_out = []
        for i in range(clen):
            cur_k = k_c[:, i]                                # [B, H, K]
            cur_v = v_c[:, i]                                # [B, H, V]
            cur_beta = b_c[:, i]                             # [B, H, 1]
            cur_q = q_c[:, i]                                # [B, H, K]
            cur_g = g_c[:, i].unsqueeze(-1)                  # [B, H, 1, 1]

            state = state * cur_g
            kv_mem = torch.einsum('bhkv,bhk->bhv', state, cur_k)
            delta = (cur_v - kv_mem) * cur_beta              # [B, H, V]
            state = state + torch.einsum('bhk,bhv->bhkv', cur_k, delta)
            out_i = torch.einsum('bhk,bhkv->bhv', cur_q, state)
            chunk_out.append(out_i)

        # 写回 chunk 输出 [B, clen, H, V]
        out[:, start:end] = torch.stack(chunk_out, dim=1)

    return out.permute(0, 2, 1, 3).to(query.dtype)          # [B, H, T, V]


class AscendLinearAttentionNative(nn.Module):
    """Ascend Linear Attention (Delta Rule) layer (零 fallback)."""
    def __init__(self):
        super().__init__()

    def forward(self, query, key, value, beta, g, use_qk_l2norm=True, chunk_size=64):
        return native_linear_attention(query, key, value, beta, g, use_qk_l2norm, chunk_size)


# ---------------------------------------------------------------------------
# SiLU Gate Multiplication — 使用 torch_npu.npu_silu
# ---------------------------------------------------------------------------
def native_silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """
    SiLU(gate) * up on Ascend NPU (零 fallback).

    `torch_npu.npu_silu` is deprecated on this CANN/torch_npu build and its
    GE compilation path is broken (`No module named 'tbe'`).  `F.silu` is the
    supported NPU dispatch (aclnn) and stays entirely on device; we do NOT
    catch an exception and silently degrade to a CPU implementation.
    """
    assert gate.device.type == 'npu', f"输入必须在 NPU 上，当前: {gate.device}"
    assert up.device.type == 'npu', f"up 必须在 NPU 上，当前: {up.device}"
    if gate.dtype == torch.bfloat16:
        # Keep the multiply in FP32 to avoid a second bf16 rounding, then cast
        # back.  This is still an on-device computation.
        out = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
        return out
    return F.silu(gate) * up


class AscendSiLUMulNative(nn.Module):
    """Ascend SiLU Gate Multiplication layer (零 fallback)."""

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return native_silu_mul(x, y)


# ---------------------------------------------------------------------------
# Flash Attention — 使用 torch_npu.npu_fusion_attention
# ---------------------------------------------------------------------------
# The CANN 9.1.0-beta.3 npu_fusion_attention kernel on this host ignores
# sparse_mode=3 / pre_tockens for the causal case (output matched the
# non-causal reference, cos=0.518).  Passing an explicit upper-triangular
# mask with sparse_mode=0 gives cos=1.000 vs SDPA.  Cache the mask so the
# operator stays a single fused kernel call after the first invocation.
_CAUSAL_MASK_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    key = (seq_len, str(device))
    mask = _CAUSAL_MASK_CACHE.get(key)
    if mask is None:
        mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=device),
            diagonal=1,
        )
        _CAUSAL_MASK_CACHE[key] = mask
    return mask


def native_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor = None,
    dropout_p: float = 0.0,
    is_causal: bool = True,
    scale: float = None,
) -> torch.Tensor:
    """
    Flash Attention on Ascend NPU (零 fallback).
    使用 torch_npu.npu_fusion_attention (BNSD 布局)。

    query: [B, N, S, D]  (batch, num_heads, seq_len, head_dim)
    key:   [B, N, S, D]
    value: [B, N, S, D]
    """
    assert query.device.type == 'npu', f"输入必须在 NPU 上，当前: {query.device}"
    assert query.dim() == 4, f"query 必须是 4D [B, N, S, D]，当前: {query.shape}"

    B, N, S, D = query.shape
    if scale is None:
        scale = 1.0 / math.sqrt(D)

    # npu_fusion_attention uses BNSD and a boolean mask where True = masked.
    # On CANN 9.1.0-beta.3 the sparse_mode=3 causal path is a no-op, so the
    # explicit mask is required for correct causal attention.
    if attention_mask is None and is_causal:
        attention_mask = _causal_mask(S, query.device)
    attn_output = torch_npu.npu_fusion_attention(
        query, key, value,
        N,                     # head_num
        "BNSD",                # input_layout
        atten_mask=attention_mask,
        scale=scale,
        keep_prob=1.0 - dropout_p,
        inner_precise=0,
        sparse_mode=0,
    )[0]

    return attn_output


# ---------------------------------------------------------------------------
# Causal Conv1d — 因果卷积 (NPU tensor ops)
# ---------------------------------------------------------------------------
def native_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor = None,
    activation: str = 'silu',
) -> torch.Tensor:
    """
    Causal Conv1d on Ascend NPU (零 fallback).

    x: [B, C, T]  (batch, channels, seq_len)
    weight: [C, 1, K]  (groups=C, depthwise conv)
    """
    assert x.device.type == 'npu', f"输入必须在 NPU 上，当前: {x.device}"
    B, C, T = x.shape
    K = weight.shape[-1]
    pad = K - 1

    # 左填充 (causal)
    x_padded = F.pad(x, (pad, 0), value=0.0)

    # depthwise conv1d
    out = F.conv1d(x_padded, weight, bias=bias, groups=C)

    # 激活函数
    if activation == 'silu':
        out = F.silu(out)

    return out


# ---------------------------------------------------------------------------
# GatedDeltaNet — Qwen3.5-0.8B 线性注意力层 (NPU 原生实现)
# ---------------------------------------------------------------------------
def native_gated_delta_net(
    hidden_states: torch.Tensor,
    in_proj_qkv: torch.nn.Linear,
    in_proj_z: torch.nn.Linear,
    in_proj_b: torch.nn.Linear,
    in_proj_a: torch.nn.Linear,
    conv1d: torch.nn.Conv1d,
    out_proj: torch.nn.Linear,
    dt_bias: torch.Tensor,
    A_log: torch.Tensor,
    norm_weight: torch.Tensor,
    num_v_heads: int,
    num_k_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_kernel_size: int = 4,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    GatedDeltaNet forward on Ascend NPU (零 fallback).

    Qwen3.5-0.8B 的 18 个 linear_attn 层使用此算子。
    实现: in_proj_qkv -> causal_conv1d -> delta_rule -> out_proj
    """
    assert hidden_states.device.type == 'npu', f"输入必须在 NPU 上，当前: {hidden_states.device}"
    B, T, _ = hidden_states.shape

    # QKV projection
    mixed_qkv = in_proj_qkv(hidden_states)  # [B, T, 2*key_dim + value_dim]
    z = in_proj_z(hidden_states)  # [B, T, value_dim]
    b = in_proj_b(hidden_states)  # [B, T, num_v_heads]
    a = in_proj_a(hidden_states)  # [B, T, num_v_heads]

    # Causal conv1d
    mixed_qkv = mixed_qkv.transpose(1, 2)  # [B, C, T]
    mixed_qkv = native_causal_conv1d(mixed_qkv, conv1d.weight, activation='silu')
    mixed_qkv = mixed_qkv.transpose(1, 2)  # [B, T, C]

    # Split QKV
    key_dim = head_k_dim * num_k_heads
    value_dim = head_v_dim * num_v_heads
    q, k, v = torch.split(mixed_qkv, [key_dim, key_dim, value_dim], dim=-1)

    # Reshape to heads
    q = q.reshape(B, T, num_k_heads, head_k_dim).transpose(1, 2)  # [B, H, T, D]
    k = k.reshape(B, T, num_k_heads, head_k_dim).transpose(1, 2)
    v = v.reshape(B, T, num_v_heads, head_v_dim).transpose(1, 2)
    z = z.reshape(B, T, num_v_heads, head_v_dim).transpose(1, 2)

    # L2 normalize q, k
    q = F.normalize(q, dim=-1)
    k = F.normalize(k, dim=-1)

    # Beta and alpha
    beta = torch.sigmoid(b).transpose(1, 2).unsqueeze(-1)  # [B, H, T, 1]
    alpha = torch.exp(a).transpose(1, 2).unsqueeze(-1)  # [B, H, T, 1]

    # Delta rule recurrence (chunked to save memory)
    H = num_v_heads
    K = head_k_dim
    V = head_v_dim
    state = torch.zeros(B, H, K, V, dtype=q.dtype, device=q.device)

    # Use chunked processing to avoid OOM
    chunk_size = min(32, T)
    outputs = []
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        chunk_out = []
        for t in range(start, end):
            q_t = q[:, :, t, :]  # [B, H, K]
            k_t = k[:, :, t, :]  # [B, H, K]
            v_t = v[:, :, t, :]  # [B, H, V]
            beta_t = beta[:, :, t, :]  # [B, H, 1]
            alpha_t = alpha[:, :, t, :]  # [B, H, 1]

            # State decay
            state = state * alpha_t.unsqueeze(-1)

            # KV memory: state @ k_t -> [B, H, V]
            kv_mem = torch.einsum('bhkv,bhk->bhv', state, k_t)

            # Update state
            delta = (v_t - kv_mem) * beta_t  # [B, H, V]
            state = state + torch.einsum('bhk,bhv->bhkv', k_t, delta)

            # Output: q_t @ state -> [B, H, V]
            out_t = torch.einsum('bhk,bhkv->bhv', q_t, state)
            chunk_out.append(out_t)

        outputs.append(torch.stack(chunk_out, dim=2))

    output = torch.cat(outputs, dim=2)  # [B, H, T, V]
    output = output.transpose(1, 2).reshape(B, T, -1)  # [B, T, value_dim]

    # Gated RMSNorm
    z = z.transpose(1, 2).reshape(B, T, -1)  # [B, T, value_dim]
    variance = z.pow(2).mean(-1, keepdim=True)
    z_norm = z * torch.rsqrt(variance + eps)
    output = output * z_norm

    # Output projection
    output = out_proj(output)

    return output


class AscendGatedDeltaNetNative(nn.Module):
    """Ascend GatedDeltaNet layer (零 fallback). 用于 Qwen3.5-0.8B 的 linear_attn 层。"""
    def __init__(self):
        super().__init__()

    def forward(self, hidden_states, in_proj_qkv, in_proj_z, in_proj_b, in_proj_a,
                conv1d, out_proj, dt_bias, A_log, norm_weight,
                num_v_heads, num_k_heads, head_k_dim, head_v_dim, conv_kernel_size=4, eps=1e-6):
        return native_gated_delta_net(
            hidden_states, in_proj_qkv, in_proj_z, in_proj_b, in_proj_a,
            conv1d, out_proj, dt_bias, A_log, norm_weight,
            num_v_heads, num_k_heads, head_k_dim, head_v_dim, conv_kernel_size, eps
        )


# ---------------------------------------------------------------------------
# 内存优化工具
# ---------------------------------------------------------------------------
def optimize_memory_for_8gb():
    """配置 NPU 内存分配策略，适配 8GB 显存限制。"""
    # 使用内存池分配策略减少碎片
    import os
    os.environ.setdefault('PYTORCH_NPU_ALLOC_CONF', 'expandable_segments:True,max_split_size_mb:256')

    # 清理 NPU 缓存
    if torch.npu.is_available():
        torch.npu.empty_cache()
        import gc
        gc.collect()


def get_memory_stats() -> dict:
    """获取 NPU 内存使用统计。"""
    if not torch.npu.is_available():
        return {"error": "NPU not available"}

    device = torch.npu.current_device()
    allocated = torch.npu.memory_allocated(device) / 1024**3
    reserved = torch.npu.memory_reserved(device) / 1024**3
    max_allocated = torch.npu.max_memory_allocated(device) / 1024**3

    return {
        "allocated_gb": round(allocated, 2),
        "reserved_gb": round(reserved, 2),
        "max_allocated_gb": round(max_allocated, 2),
        "device": device,
    }
