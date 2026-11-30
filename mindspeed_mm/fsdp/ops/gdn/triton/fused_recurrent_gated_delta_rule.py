# -*- coding: utf-8 -*-
# Copyright (c) 2026, Huawei Technologies Co., Ltd.  All rights reserved.
#
# Fused single-step recurrent GatedDeltaNet kernel for Ascend NPU (Triton).
#
# This is the decode-time counterpart of ``chunk_gated_delta_rule``: where the
# chunk kernel processes a whole sequence block at once (prefill), this kernel
# walks the recurrence one token at a time while keeping the delta-rule state
# ``S`` (shape ``[B, H, K, V]``) resident in the core's local buffer.  It is the
# only GDN path used when a request decodes with a cache, so it is what makes
# the serving stack free of the eager ``torch_recurrent_gated_delta_rule``
# reference (which materialises five ``transpose().contiguous().float()``
# copies and a Python loop per layer per step).
#
# Recurrence implemented (matches ``torch_recurrent_gated_delta_rule`` and
# ``fla.ops.gated_delta_rule.fused_recurrent_gated_delta_rule``):
#
#     S   <- S * exp(g_t)                       # per-(k, v) log decay
#     kv  <- sum_k S * k_t                       # state read-out
#     d   <- (v_t - kv) * beta_t                 # delta-rule correction
#     S   <- S + k_t (x) d                       # rank-1 state update
#     o_t <- sum_k S * q_t
#
# with q/k L2-normalised inside the kernel when ``use_qk_l2norm`` is set, which
# is what the Qwen3.5 modeling code always requests.

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def fused_recurrent_gated_delta_rule_fwd_kernel(
    q,
    k,
    v,
    g,
    beta,
    o,
    h0,
    ht,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    scale,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_L2NORM: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_nh // H, i_nh % H

    # delta-rule state tile, kept in the local buffer across the whole walk
    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
        p_h0 = h0 + (i_b * H + i_h) * K * V \
            + tl.arange(0, BK)[:, None] * V + (i_v * BV + tl.arange(0, BV))[None, :]
        b_h += tl.load(p_h0, mask=tl.arange(0, BK)[:, None] < K, other=0.0).to(tl.float32)

    o_base = (i_b * T * H + i_h) * V
    qk_base = (i_b * T * H + i_h) * K
    gb_base = (i_b * T * H + i_h)

    for i_t in range(T):
        b_q = tl.load(q + qk_base + i_t * H * K + tl.arange(0, BK),
                      mask=tl.arange(0, BK) < K, other=0.0).to(tl.float32)
        b_k = tl.load(k + qk_base + i_t * H * K + tl.arange(0, BK),
                      mask=tl.arange(0, BK) < K, other=0.0).to(tl.float32)
        if USE_L2NORM:
            # align with l2norm(): x * rsqrt(sum(x^2) + eps), eps = 1e-6
            b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q, axis=0) + 1e-6) * scale
            b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, axis=0) + 1e-6)
        else:
            b_q = b_q * scale

        b_v = tl.load(v + o_base + i_t * H * V + i_v * BV + tl.arange(0, BV),
                      mask=tl.arange(0, BV) < V, other=0.0).to(tl.float32)
        b_g = tl.exp(tl.load(g + gb_base + i_t * H).to(tl.float32))
        b_beta = tl.load(beta + gb_base + i_t * H).to(tl.float32)

        b_h = b_h * b_g
        b_kv = tl.sum(b_h * b_k[:, None], axis=0)
        b_delta = (b_v - b_kv) * b_beta
        b_h = b_h + b_k[:, None] * b_delta[None, :]
        b_o = tl.sum(b_h * b_q[:, None], axis=0)
        tl.store(o + o_base + i_t * H * V + i_v * BV + tl.arange(0, BV),
                 b_o.to(o.dtype.element_ty), mask=tl.arange(0, BV) < V)

    if ht is not None:
        p_ht = ht + (i_b * H + i_h) * K * V \
            + tl.arange(0, BK)[:, None] * V + (i_v * BV + tl.arange(0, BV))[None, :]
        tl.store(p_ht, b_h,
                 mask=(tl.arange(0, BK)[:, None] < K) & (tl.arange(0, BV)[None, :] < V))


def fused_recurrent_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    scale: Optional[float] = None,
    BV: int = 64,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Single-step-capable fused recurrent GatedDeltaNet (Ascend NPU, Triton).

    Args:
        query/key: ``[B, T, H, K]`` (channels-last, no transpose needed).
        value: ``[B, T, H, V]``.
        g: ``[B, T, H]`` log decay (already negated by the caller).
        beta: ``[B, T, H]`` write gate in (0, 1).
        initial_state: ``[B, H, K, V]`` float32 delta-rule state, or None.
        output_final_state: also return the state after the last token.
        use_qk_l2norm_in_kernel: normalise q/k inside the kernel (the Qwen3.5
            modeling path always sets this).
        scale: softmax-like scale for the read-out; defaults to ``K ** -0.5``.

    Returns:
        ``(core_attn_out, final_state)`` with ``core_attn_out`` in the input
        dtype and ``[B, T, H, V]``; ``final_state`` is float32 ``[B, H, K, V]``
        or None.
    """
    B, T, H, K = query.shape
    V = value.shape[-1]
    if scale is None:
        scale = K ** -0.5
    if not query.is_contiguous():
        query = query.contiguous()
    if not key.is_contiguous():
        key = key.contiguous()
    if not value.is_contiguous():
        value = value.contiguous()
    if not g.is_contiguous():
        g = g.contiguous()
    if not beta.is_contiguous():
        beta = beta.contiguous()

    core_attn_out = torch.empty(B, T, H, V, device=query.device, dtype=query.dtype)
    final_state = torch.empty(B, H, K, V, device=query.device, dtype=torch.float32) \
        if output_final_state else None

    fused_recurrent_gated_delta_rule_fwd_kernel[(triton.cdiv(V, BV), B * H)](
        query, key, value, g, beta, core_attn_out, initial_state, final_state, T,
        H=H, K=K, V=V, scale=scale, BK=triton.next_power_of_2(K), BV=BV,
        USE_INITIAL_STATE=initial_state is not None,
        USE_L2NORM=use_qk_l2norm_in_kernel,
    )
    return core_attn_out, final_state
