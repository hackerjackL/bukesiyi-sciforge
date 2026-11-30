"""
CANN Native Operators Package - Qwen3.5-0.8B Ascend Optimization

All operators are 100% native on Ascend NPU. No CPU/PyTorch fallback.
"""

from .native_ops import (
    native_rms_norm,
    native_linear_attention,
    native_rope,
    native_silu_mul,
    native_flash_attention,
    AscendRMSNormNative,
    AscendLinearAttentionNative,
    AscendRoPENative,
    AscendSiLUMulNative,
    optimize_memory_for_8gb,
    get_memory_stats,
)

CANN_OPS_AVAILABLE = True

__all__ = [
    "native_rms_norm",
    "native_linear_attention",
    "native_rope",
    "native_silu_mul",
    "native_flash_attention",
    "AscendRMSNormNative",
    "AscendLinearAttentionNative",
    "AscendRoPENative",
    "AscendSiLUMulNative",
    "optimize_memory_for_8gb",
    "get_memory_stats",
    "CANN_OPS_AVAILABLE",
]
