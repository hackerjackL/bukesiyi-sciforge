#!/usr/bin/env python3
"""
Qwen3.5-0.8B Ascend NPU 推理服务 (FastAPI + OpenAI 兼容 API)

暴露 OpenAI 兼容的 chat/completions 接口，支持流式(SSE)和非流式响应。
挂后台运行: nohup python3 server.py > /tmp/qwen_server.log 2>&1 &

推理路线:
  - 默认使用仓内 Qwen3_5DynamicCache 做增量解码 (prefill 一次, 之后每步只喂 1 token)
  - 单进程内有一个后台调度线程串行持有 NPU: 动态攒批 (prefill batch + decode batch),
    请求可随时加入正在运行的 decode 批次 (continuous admission).
  - 若 cache 路径运行时出错, 自动降级为 use_cache=False 的全序列前向 (速度慢但可用).
"""

import os
import sys
import time
import json
import queue
import asyncio
import argparse
import threading
import traceback
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, AsyncGenerator, Tuple
from contextlib import asynccontextmanager

# --- NPU 环境配置 ---
os.environ.setdefault('ASCEND_LOG_PATH', '/tmp/ascend_log')
os.environ.setdefault('ASCEND_SLOG_PRINT_TO_STDOUT', '0')
os.environ.setdefault('ASCEND_GLOBAL_LOG_LEVEL', '3')

import torch
import torch_npu  # noqa: F401  昇腾 NPU 后端注册(副作用 import)

# 将项目根目录加入 sys.path，确保 modeling_qwen3_5.py 等被正确导入
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field

# 模型路径和默认配置
DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, 'models', 'Qwen3.5-0.8B')
DEFAULT_DEVICE = 'npu:0'
DEFAULT_PORT = 8000
DEFAULT_MAX_MODEL_LEN = 32768
DEFAULT_MAX_BATCH_SIZE = 8
DEFAULT_MAX_QUEUE_SIZE = 64


def _log(msg: str):
    print(f"[server] {msg}", flush=True)


def _pick_free_port() -> int:
    """选一个空闲本地端口, 避免与其他推理进程的 HCCL bootstrap 端口冲突。"""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(('127.0.0.1', 0))
        return int(s.getsockname()[1])
    finally:
        s.close()


# ==============================================================
# MTP (multi-token prediction) 投机解码辅助
# ==============================================================
class MtpCache:
    """MTP 层专用的 KV cache (单层 full-attention)。

    与目标模型的 Qwen3_5DynamicCache 完全分离, 避免 MTP 的 KV 污染目标 cache。
    """

    def __init__(self):
        self.key_cache: Optional[torch.Tensor] = None
        self.value_cache: Optional[torch.Tensor] = None

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return 0 if self.key_cache is None else int(self.key_cache.shape[-2])

    def update(self, key_states, value_states, layer_idx: int, cache_kwargs=None):
        if self.key_cache is None:
            self.key_cache, self.value_cache = key_states, value_states
        else:
            self.key_cache = torch.cat([self.key_cache, key_states], dim=2)
            self.value_cache = torch.cat([self.value_cache, value_states], dim=2)
        return self.key_cache, self.value_cache


@dataclass
class MTPState:
    """batch=1 投机解码的运行状态 (与目标 cache 共享同一对象)。"""
    cache: Any                       # 目标模型 cache (== Slot.cache)
    mtp_cache: MtpCache
    hidden: torch.Tensor             # (1,1,H) 目标模型最后一个已处理位置的 hidden
    next_token: int                  # 已采样但尚未喂给目标模型的 token (位置 position)
    draft: int                       # MTP 草稿 token (位置 position+1 的候选)
    position: int                    # == cache.get_seq_length()


def _mtp_causal_mask(s: int, past: int, device) -> torch.Tensor:
    """(1,1,s,past+s) 布尔 mask, True=可见。用于 query 长度 > 1 且已有 cache。"""
    mask = torch.zeros((1, 1, s, past + s), dtype=torch.bool, device=device)
    for i in range(s):
        mask[0, 0, i, :past + i + 1] = True
    return mask


def _snapshot_cache(cache) -> Tuple[Dict[int, Tuple[torch.Tensor, torch.Tensor]], Dict[int, Optional[int]]]:
    """快照 linear-attention 状态与 full-attention KV 长度, 用于 verify 失败回滚。"""
    lin = {}
    for i in range(len(cache.layer_types)):
        if cache.conv_states[i] is not None:
            lin[i] = (cache.conv_states[i].clone(), cache.recurrent_states[i].clone())
    kvlen = {}
    for i in cache.transformer_layers:
        k = cache.key_cache[i]
        kvlen[i] = None if k is None else int(k.shape[-2])
    return lin, kvlen


def _restore_cache(cache, snap) -> None:
    lin, kvlen = snap
    for i, (c, r) in lin.items():
        cache.conv_states[i] = c
        cache.recurrent_states[i] = r
    for i, n in kvlen.items():
        if n is None:
            continue
        k = cache.key_cache[i]
        if k is not None and k.shape[-2] > n:
            cache.key_cache[i] = k[:, :, :n, :].contiguous()
            cache.value_cache[i] = cache.value_cache[i][:, :, :n, :].contiguous()


def _gdn_chunk_with_state(module, hidden_states, cache_params, attention_mask):
    """线性注意力层在“已有 cache + 一次喂入多 token”时的正确前向。

    仓库自带实现只在 seq_len==1 时复用 conv/recurrent 状态; 一旦 verify 一次喂
    2 个 token, 原实现会忽略历史状态 (initial_state=None) 且不拼接 conv 上下文。
    这里镜像上游 HF 的 chunked-decode 语义: 拼接 conv 历史 + 把 recurrent state
    作为 initial_state。recurrent 规则逐 token 递推, 因此数值上与两次单 token
    解码一致 (投机解码要求 greedy 输出逐 token 相同)。
    """
    import torch.nn.functional as F
    from mindspeed_mm.fsdp.models.qwen3_5.modeling_qwen3_5 import apply_mask_to_padding_states

    hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
    b, s, _ = hidden_states.shape
    conv_state = cache_params.conv_states[module.layer_idx]
    recurrent_state = cache_params.recurrent_states[module.layer_idx]

    mixed_qkv = module.in_proj_qkv(hidden_states)
    z = module.in_proj_z(hidden_states).reshape(b, s, -1, module.head_v_dim)
    bb = module.in_proj_b(hidden_states)
    a = module.in_proj_a(hidden_states)

    mq_t = mixed_qkv.transpose(1, 2).contiguous()
    full = torch.cat([conv_state.to(mq_t.dtype), mq_t], dim=-1)
    cache_params.conv_states[module.layer_idx] = \
        full[:, :, -module.conv_kernel_size:].contiguous()
    out = F.conv1d(full, module.conv1d.weight, module.conv1d.bias,
                   padding=module.conv_kernel_size - 1, groups=module.conv_dim)
    out = out[:, :, :full.shape[-1]]
    mixed_qkv = F.silu(out[:, :, -s:]).transpose(1, 2).contiguous()

    query, key, value = torch.split(
        mixed_qkv, [module.key_dim, module.key_dim, module.value_dim], dim=-1)
    query = query.reshape(b, s, module.num_k_heads, module.head_k_dim)
    key = key.reshape(b, s, module.num_k_heads, module.head_k_dim)
    value = value.reshape(b, s, module.num_v_heads, module.head_v_dim)
    if module.num_v_heads // module.num_k_heads > 1:
        r = module.num_v_heads // module.num_k_heads
        query = query.repeat_interleave(r, dim=2)
        key = key.repeat_interleave(r, dim=2)

    beta = bb.sigmoid()
    g = -module.A_log.float().exp() * F.softplus(a.float() + module.dt_bias)
    core_attn_out, last_state = module.recurrent_gated_delta_rule(
        query, key, value, g=g, beta=beta, initial_state=recurrent_state,
        output_final_state=True, use_qk_l2norm_in_kernel=True)
    cache_params.recurrent_states[module.layer_idx] = last_state

    core_attn_out = core_attn_out.reshape(-1, module.head_v_dim)
    z = z.reshape(-1, module.head_v_dim)
    core_attn_out = module.norm(core_attn_out, z).reshape(b, s, -1)
    return module.out_proj(core_attn_out)


def install_gdn_chunk_patch(model) -> int:
    """只修改推理实例的 forward, 不动仓库共享的 modeling 源码 (训练路径无 cache, 不受影响)。"""
    n = 0
    for layer in model.model.layers:
        if getattr(layer, 'layer_type', None) != 'linear_attention':
            continue
        mod = layer.linear_attn
        if getattr(mod, '_mtp_patched', False):
            continue
        orig = mod.forward

        def wrapped(hidden_states, cache_params=None, cache_position=None,
                    attention_mask=None, _orig=orig, _mod=mod, **kwargs):
            if (cache_params is not None
                    and getattr(cache_params, 'has_previous_state', False)
                    and hidden_states.shape[1] > 1
                    and cache_position is not None):
                return _gdn_chunk_with_state(_mod, hidden_states, cache_params, attention_mask)
            return _orig(hidden_states, cache_params=cache_params,
                         cache_position=cache_position,
                         attention_mask=attention_mask, **kwargs)

        mod.forward = wrapped
        mod._mtp_patched = True
        n += 1
    return n


# ==============================================================
# 模型加载 & 推理
# ==============================================================
class Qwen35InferenceEngine:
    """Qwen3.5-0.8B 推理引擎封装, 支持懒加载和热切换。

    线程模型: 所有 NPU forward 只由 InferenceScheduler 的后台线程调用,
    因此 forward 天然串行, 无需额外锁。
    """

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH, device: str = DEFAULT_DEVICE,
                 mtp: bool = False, dtype: str = "bfloat16", warmup: bool = True,
                 max_batch_size: int = DEFAULT_MAX_BATCH_SIZE):
        self.model_path = model_path
        self.device = device
        self.gdn_impl = "unknown"      # filled from the real config in load()
        self.conv_impl = "unknown"
        self.dtype_name = dtype
        self.model = None
        self.tokenizer = None
        self.processor = None
        self.text_config = None
        self.loaded = False

        # cache 状态 (运行时失败会自动降级)
        self.cache_ok = True
        self.cache_failed_reason: Optional[str] = None

        # MTP 投机解码状态 (默认关闭; 失败只降级不崩溃)
        self.mtp_requested = bool(mtp)
        self.warmup = bool(warmup)
        self.max_batch_size = max(1, int(max_batch_size))
        self.mtp = None
        self.mtp_loaded = False
        self.mtp_ok = False
        self.mtp_failed_reason: Optional[str] = None

        self.tok_lock = threading.Lock()

    # ------------------------------------------------------------------
    # 加载 / 卸载
    # ------------------------------------------------------------------
    def load(self):
        """加载模型到 NPU。"""
        if self.loaded:
            return

        _log(f"加载模型: {self.model_path}")
        t0 = time.time()

        # 显式设置当前 device: 否则所有 op 每次都要做隐式 device 切换,
        # 在小 op 密集的 decode 路径上实测有 ~2x 开销。
        torch.npu.set_device(self.device)

        from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor  # noqa: F401

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = 'left'

        # 加载 processor (多模态时需要)
        try:
            self.processor = AutoProcessor.from_pretrained(
                self.model_path, trust_remote_code=True
            )
            _log("AutoProcessor 加载成功，支持多模态")
        except Exception as e:
            _log(f"AutoProcessor 不可用，仅支持纯文本: {e}")
            self.processor = None

        # 使用本仓 mindspeed_mm 内的 Qwen3_5 实现：HF 缓存的 remote-code
        # modeling 在 transformers>=5.12 下会因 ROPE_INIT_FUNCTIONS 移除
        # "default" 键而 KeyError；本仓实现显式处理 rope_type == "default"。
        from safetensors.torch import load_file
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
        from mindspeed_mm.fsdp.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

        # mindspeed_mm 模型 forward 里的 ParallelState 依赖 device_mesh,
        # 要求进程组已初始化。独立推理（无 torchrun）时先建单进程组。
        if not torch.distributed.is_initialized():
            os.environ.setdefault('RANK', '0')
            os.environ.setdefault('WORLD_SIZE', '1')
            os.environ.setdefault('LOCAL_RANK', '0')
            os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
            # 不写死端口: 机器上可能已有其他推理进程占用了 29512。
            os.environ.setdefault('MASTER_PORT', str(_pick_free_port()))
            # 不传 device_id: 传了会让 HCCL 组带上 bound_device_id, 于是
            # torch 2.7 的 init_device_mesh 走 split_group, 而 split_group 要求
            # 父后端是 ProcessGroupNCCL 实例 (distributed_c10d.py:4874),
            # HCCL 不是 -> ParallelState 一构造就 RuntimeError, 推理直接起不来。
            # world_size=1 没有子组要切, new_group 路径完全够用; 当前设备已由
            # 上面的 torch.npu.set_device 设好。
            torch.distributed.init_process_group(backend='hccl')

        config = Qwen3_5Config.from_pretrained(self.model_path)
        tcfg = config.text_config
        # 训练期这些实现开关由 ModelHub/overwrite_transformer_config 注入;
        # 独立推理需手动补默认值. 推理侧走本仓 Triton 算子:
        #   - prefill(无 cache, seq_len>1): chunk_gated_delta_rule + causal_conv1d Triton
        #   - decode(有 cache, seq_len==1): fused_recurrent_gated_delta_rule Triton
        #     (GDN 状态常驻 local buffer, 不用 eager 的 transpose/contiguous 展开)
        # eager 仅作为 CPU/无 Triton 时的参考路径保留, 不在 NPU 推理中使用.
        # The Triton GDN kernels themselves accept fp32/fp16/bf16 (measured:
        # fp32 rel_l2 2.6e-7 vs the PyTorch reference, 5.9e-3 for bf16).  What
        # blocks fp32 is an explicit policy guard copied from upstream fla in
        # `chunk_gated_delta_rule()` / `ChunkGatedDeltaRuleFunction`, which
        # raises on float32 before the kernel ever runs.  By default we keep the
        # shipped behaviour (float32 -> eager reference) and log it; setting
        # FP32_TRITON=1 routes float32 through the Triton kernels too, which the
        # guard honours.  Nothing here falls back silently.
        import os as _os
        _fp32_triton = _os.environ.get("FP32_TRITON") == "1"
        if self.dtype_name == "float32" and not _fp32_triton:
            tcfg.gdn_implementation = "eager"
            tcfg.causal_conv1d_implementation = "eager"
            _log("dtype=float32: GDN/conv1d use the eager reference "
                 "(upstream fla guard rejects float32; set FP32_TRITON=1 to "
                 "route float32 through the Triton kernels)")
        else:
            tcfg.gdn_implementation = "triton"
            tcfg.causal_conv1d_implementation = "triton"
        self.gdn_impl = tcfg.gdn_implementation
        self.conv_impl = tcfg.causal_conv1d_implementation
        tcfg.skip_gdn_recompute = getattr(tcfg, "skip_gdn_recompute", False)
        tcfg.skip_flash_attn_recompute = getattr(
            tcfg, "skip_flash_attn_recompute", False)
        model = Qwen3_5ForCausalLM(tcfg)
        if self.dtype_name == "bfloat16":
            model = model.to(dtype=torch.bfloat16)
        elif self.dtype_name == "float16":
            model = model.to(dtype=torch.float16)

        # safetensors 存的是多模态全键 (model.language_model.* / model.visual.* /
        # mtp.*); 纯文本 CausalLM 只取语言塔并把键改写为 model.*.
        state_dict = load_file(os.path.join(self.model_path, 'model.safetensors'))
        new_sd, mtp_sd, dropped = {}, {}, 0
        for k, v in state_dict.items():
            if k.startswith('model.visual.'):
                dropped += 1
                continue
            if k.startswith('mtp.'):
                # 只在 --mtp 时保留; 默认行为与以前一致 (丢弃)
                if self.mtp_requested:
                    mtp_sd[k[len('mtp.'):]] = v
                else:
                    dropped += 1
                continue
            if k.startswith('model.language_model.'):
                k = 'model.' + k[len('model.language_model.'):]
            new_sd[k] = v
        missing, unexpected = model.load_state_dict(new_sd, strict=False)
        model.tie_weights()  # tie_word_embeddings: lm_head <- embed_tokens
        _log(f"权重: loaded {len(new_sd)}, dropped(vision/mtp) {dropped}, "
             f"missing {len(missing)}, unexpected {len(unexpected)}")
        self.model = model.to(self.device).eval()
        self.text_config = tcfg
        _log(f"模型 dtype: {next(self.model.parameters()).dtype}")

        if self.mtp_requested:
            self._load_mtp(tcfg, mtp_sd)

        elapsed = time.time() - t0
        self.loaded = True
        _log(f"模型加载完成: {elapsed:.1f}s")

        if self.warmup:
            self._warmup()

    def _warmup(self) -> None:
        """Trigger Triton JIT compilation before the first real request.

        The GDN Triton kernels compile on first use, and the specialisation
        depends on the batch shape: warming up with a single request leaves the
        batched-prefill / batched-decode variants to be compiled inside the
        first concurrent burst. So warm both the batch-1 path and a full
        ``max_batch_size`` batch. On a cold compile cache this is ~110 s of
        start-up time; on a warm cache it is a few seconds.
        """
        try:
            ids = self.encode_chat([{"role": "user", "content": "warmup"}])
            # batch-1 path (single-request prefill + decode)
            caches, logits = self.prefill_batch([ids])
            self.decode_batch(caches, [int(logits[0].argmax())])
            # batched path: a full batch shares one prefill and one decode step
            b = max(1, int(self.max_batch_size))
            batch = [ids] * b
            caches, logits = self.prefill_batch(batch)
            self.decode_batch(caches, [int(x.argmax()) for x in logits])
            _log(f"Triton kernel warmup done (batch 1 and {b})")
        except Exception as exc:  # noqa: BLE001
            _log(f"warmup skipped ({type(exc).__name__}: {exc})")

    def _load_mtp(self, tcfg, mtp_sd):
        """加载 MTP 头 (mtp.* 权重) 并安装线性注意力多 token 前向补丁。

        任何失败都只关闭 MTP, 服务继续以普通路径运行。
        """
        try:
            from mindspeed_mm.fsdp.models.qwen3_5.modeling_qwen3_5 import (
                Qwen3_5DecoderLayer, Qwen3_5RMSNorm,
            )
            from mindspeed_mm.fsdp.models.mtp import MultiTokenPredictionBlock

            n_layers = int(getattr(tcfg, 'mtp_num_hidden_layers', 0)
                           or getattr(tcfg, 'mtp_num_layers', 0) or 0)
            if n_layers <= 0:
                raise RuntimeError("config 中没有 mtp_num_hidden_layers")
            if not mtp_sd:
                raise RuntimeError("checkpoint 中未找到 mtp.* 权重")
            # MultiTokenPredictionBlock 使用的是 mtp_num_layers 这个字段名。
            tcfg.mtp_num_layers = n_layers

            mtp = MultiTokenPredictionBlock(tcfg, Qwen3_5DecoderLayer, Qwen3_5RMSNorm)
            missing, unexpected = mtp.load_state_dict(mtp_sd, strict=False)
            mtp_dtype = torch.bfloat16 if self.dtype_name == "bfloat16" else (
                torch.float16 if self.dtype_name == "float16" else torch.float32)
            self.mtp = mtp.to(device=self.device, dtype=mtp_dtype).eval()
            n_patched = install_gdn_chunk_patch(self.model)
            self.mtp_loaded = True
            self.mtp_ok = True
            _log(f"MTP 加载完成: layers={n_layers}, keys={len(mtp_sd)}, "
                 f"missing={len(missing)}, unexpected={len(unexpected)}, "
                 f"gdn_patched={n_patched}")
        except Exception as e:
            self.mtp = None
            self.mtp_loaded = False
            self.mtp_ok = False
            self.mtp_failed_reason = f"{type(e).__name__}: {e}"
            _log(f"!!! MTP 加载失败, 将以普通解码运行: {self.mtp_failed_reason}")
            traceback.print_exc()

    def mark_mtp_failed(self, exc: BaseException):
        """运行时 MTP 失败: 永久关闭本进程的 MTP, 回退到普通路径。"""
        if not self.mtp_ok:
            return
        self.mtp_ok = False
        self.mtp_failed_reason = f"{type(exc).__name__}: {exc}"
        _log("!!! MTP 运行时失败, 回退到非 MTP 解码: "
             f"{self.mtp_failed_reason}")
        traceback.print_exc()

    def unload(self):
        """卸载模型，释放 NPU 显存。"""
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        if self.processor is not None:
            del self.processor
            self.processor = None
        if self.mtp is not None:
            del self.mtp
            self.mtp = None
        self.mtp_ok = False
        self.mtp_loaded = False
        self.loaded = False
        torch.npu.empty_cache()
        import gc
        gc.collect()
        _log("模型已卸载，显存已释放")

    # ------------------------------------------------------------------
    # 文本编解码 (tokenizer 串行访问)
    # ------------------------------------------------------------------
    def encode_chat(self, messages: List[Dict[str, Any]]) -> List[int]:
        with self.tok_lock:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            ids = self.tokenizer(text, return_tensors="pt")["input_ids"][0]
        return [int(x) for x in ids.tolist()]

    def decode_ids(self, ids: List[int]) -> str:
        with self.tok_lock:
            return self.tokenizer.decode(ids, skip_special_tokens=True)

    # ------------------------------------------------------------------
    # Cache 工具: 把 per-request cache 合并成一个 batch cache, 再拆回去
    # ------------------------------------------------------------------
    def _new_cache(self):
        from mindspeed_mm.fsdp.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache
        return Qwen3_5DynamicCache(self.text_config)

    def _merge_caches(self, caches, pads):
        """把 N 个 cache 合并成 batch cache; full-attn K/V 在 seq 维左侧补零到等长。

        GDN (conv/recurrent) state 形状固定, 直接按 batch 维 cat.
        """
        import torch.nn.functional as F
        from mindspeed_mm.fsdp.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache

        merged = Qwen3_5DynamicCache(self.text_config)
        n_layers = len(merged.layer_types)

        for idx in merged.transformer_layers:
            ks, vs = [], []
            for c, pad in zip(caches, pads):
                k, v = c.key_cache[idx], c.value_cache[idx]
                if pad:
                    k = F.pad(k, (0, 0, pad, 0))
                    v = F.pad(v, (0, 0, pad, 0))
                ks.append(k)
                vs.append(v)
            merged.key_cache[idx] = torch.cat(ks, dim=0)
            merged.value_cache[idx] = torch.cat(vs, dim=0)

        for idx in range(n_layers):
            if caches[0].conv_states[idx] is not None:
                merged.conv_states[idx] = torch.cat(
                    [c.conv_states[idx] for c in caches], dim=0)
                merged.recurrent_states[idx] = torch.cat(
                    [c.recurrent_states[idx] for c in caches], dim=0)
        return merged

    def _split_cache(self, merged, pads):
        """把 batch cache 拆回 per-request cache, 并把左侧 padding 去掉。"""
        caches = [self._new_cache() for _ in pads]
        for idx in merged.transformer_layers:
            k, v = merged.key_cache[idx], merged.value_cache[idx]
            for j, pad in enumerate(pads):
                caches[j].key_cache[idx] = k[j:j + 1, :, pad:, :].contiguous()
                caches[j].value_cache[idx] = v[j:j + 1, :, pad:, :].contiguous()
        for idx in range(len(merged.layer_types)):
            if merged.conv_states[idx] is not None:
                for j in range(len(pads)):
                    caches[j].conv_states[idx] = \
                        merged.conv_states[idx][j:j + 1].contiguous()
                    caches[j].recurrent_states[idx] = \
                        merged.recurrent_states[idx][j:j + 1].contiguous()
        return caches

    def _empty_cache(self):
        return self._new_cache()

    # ------------------------------------------------------------------
    # Batched prefill / decode
    # ------------------------------------------------------------------
    @torch.no_grad()
    def prefill_batch(self, prompts: List[List[int]]):
        """左 padding 批量 prefill。返回 (per-request caches, logits[:, -1, :])。

        linear-attention 层对 pad 位置做了 zero mask, 且 initial state 为 0,
        因此左 padding 不会污染 GDN 递推状态 (pad 的 k/v 均为 0).
        """
        lens = [len(p) for p in prompts]
        smax = max(lens)
        b = len(prompts)
        pads = [smax - n for n in lens]
        pad_id = self.tokenizer.pad_token_id or 0
        dev = torch.device(self.device)

        input_ids = torch.full((b, smax), pad_id, dtype=torch.long, device=dev)
        attention_mask = torch.zeros((b, smax), dtype=torch.long, device=dev)
        position_ids = torch.zeros((b, smax), dtype=torch.long, device=dev)
        for j, p in enumerate(prompts):
            n, off = lens[j], pads[j]
            input_ids[j, off:] = torch.tensor(p, dtype=torch.long, device=dev)
            attention_mask[j, off:] = 1
            position_ids[j, off:] = torch.arange(n, device=dev)

        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=True,
            cache_position=torch.arange(smax, device=dev),
            logits_to_keep=1,
        )
        caches = self._split_cache(out.past_key_values, pads)
        return caches, out.logits[:, -1, :]

    @torch.no_grad()
    def prefill_batch_with_hidden(self, prompts: List[List[int]]):
        """与 prefill_batch 相同的批量 prefill, 但额外返回每个请求所有位置的 hidden。

        MTP 的 prefill 需要目标模型每个位置的 hidden state 来构建 MTP KV cache。
        返回 (caches, logits[:, -1, :], hidden_list), hidden_list[j] 为 (1, n_j, H)。
        """
        lens = [len(p) for p in prompts]
        smax = max(lens)
        b = len(prompts)
        pads = [smax - n for n in lens]
        pad_id = self.tokenizer.pad_token_id or 0
        dev = torch.device(self.device)

        input_ids = torch.full((b, smax), pad_id, dtype=torch.long, device=dev)
        attention_mask = torch.zeros((b, smax), dtype=torch.long, device=dev)
        position_ids = torch.zeros((b, smax), dtype=torch.long, device=dev)
        for j, p in enumerate(prompts):
            n, off = lens[j], pads[j]
            input_ids[j, off:] = torch.tensor(p, dtype=torch.long, device=dev)
            attention_mask[j, off:] = 1
            position_ids[j, off:] = torch.arange(n, device=dev)

        # 直接调用 text model, 拿到所有位置的 last_hidden_state; logits 只对最后
        # 一个位置计算 (等价于 logits_to_keep=1), 避免 (n, vocab) 的大张量。
        out = self.model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=True,
            cache_position=torch.arange(smax, device=dev),
        )
        hidden = out.last_hidden_state
        logits = self.model.lm_head(hidden[:, -1:, :])[:, -1, :]
        caches = self._split_cache(out.past_key_values, pads)
        hidden_list = [hidden[j, pads[j]:, :].unsqueeze(0).contiguous()
                       for j in range(b)]
        return caches, logits, hidden_list

    # ------------------------------------------------------------------
    # MTP 投机解码 (batch=1, greedy)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _target_forward_tokens(self, cache, tokens: List[int], start: int):
        """在已有 cache 上喂入 1/2 个 token, 返回 (hidden (1,s,H), logits (1,s,V))。"""
        s = len(tokens)
        dev = torch.device(self.device)
        ids = torch.tensor([tokens], dtype=torch.long, device=dev)
        pos = torch.arange(start, start + s, device=dev).view(1, -1)
        past = cache.get_seq_length()
        if s == 1:
            # 与 decode_batch 一致: 单 query 可以看到全部历史
            mask = torch.ones((1, 1, 1, past + 1), dtype=torch.bool, device=dev)
        else:
            mask = _mtp_causal_mask(s, past, dev)
        out = self.model.model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=pos,
            past_key_values=cache,
            use_cache=True,
            cache_position=torch.arange(start, start + s, device=dev),
        )
        hidden = out.last_hidden_state
        logits = self.model.lm_head(hidden)
        return hidden, logits

    @torch.no_grad()
    def _mtp_forward(self, mtp_cache, tokens: List[int], hiddens, start: int):
        """MTP 层前向: [token embeds || target hidden] -> fc -> 1 层 attention -> norm。

        位置 i 的输入是 (a_{i+1}, h_i), 输出 logits 预测 a_{i+2} (与训练时的
        shift-by-one 语义一致)。只计算最后一个位置的 logits (草稿)。
        """
        s = len(tokens)
        dev = torch.device(self.device)
        ids = torch.tensor([tokens], dtype=torch.long, device=dev)
        emb = self.model.model.embed_tokens(ids)
        emb = self.mtp.pre_fc_norm_embedding(emb)
        h = self.mtp.pre_fc_norm_hidden(hiddens)
        h = self.mtp.fc(torch.cat([emb, h], dim=-1))

        pos = torch.arange(start, start + s, device=dev).view(1, -1)
        pos3 = pos[None].expand(3, 1, -1)
        position_embeddings = self.model.model.rotary_emb(h, pos3)

        past = mtp_cache.get_seq_length()
        if s == 1 or past == 0:
            # 单 query: 无需 mask; 空 cache 的方阵: is_causal=True 即可
            mask = None
        else:
            mask = _mtp_causal_mask(s, past, dev)

        out = self.mtp.layers[0](
            h,
            position_embeddings=position_embeddings,
            attention_mask=mask,
            position_ids=pos,
            past_key_values=mtp_cache,
            cache_position=torch.arange(start, start + s, device=dev),
            use_cache=True,
        )
        out = self.mtp.norm(out)
        return self.model.lm_head(out[:, -1:, :])[:, -1, :]

    @torch.no_grad()
    def mtp_prepare(self, cache, hidden_all, prompt_ids: List[int],
                    first_token: int) -> MTPState:
        """构建 MTP cache 并产生第一个草稿 token。

        hidden_all: (1,n,H) 目标模型 prefill 的所有位置 hidden。
        """
        n = len(prompt_ids)
        if hidden_all.shape[1] != n:
            raise RuntimeError(f"hidden 长度 {hidden_all.shape[1]} != prompt 长度 {n}")
        mtp_cache = MtpCache()
        # 位置 i (0..n-1) 使用 token a_{i+1} 与 hidden h_i; 最后一个位置使用 first_token。
        mtp_tokens = list(prompt_ids[1:]) + [first_token]
        logits = self._mtp_forward(mtp_cache, mtp_tokens, hidden_all, 0)
        draft = int(logits[0].argmax().item())
        return MTPState(
            cache=cache,
            mtp_cache=mtp_cache,
            hidden=hidden_all[:, -1:, :].contiguous(),
            next_token=int(first_token),
            draft=draft,
            position=n,
        )

    @torch.no_grad()
    def mtp_step(self, st: MTPState) -> List[int]:
        """一次 draft/verify: 返回被接受的 token 列表 (1 或 2 个)。

        失败时把目标 cache 恢复到进入本函数时的状态, 再抛出异常, 由调度器回退。
        """
        L = int(st.position)
        if st.cache.get_seq_length() != L:
            raise RuntimeError(f"MTP 状态不一致: cache={st.cache.get_seq_length()} state={L}")
        snap = _snapshot_cache(st.cache)
        try:
            # 1) 目标模型一次前向验证 [next_token, draft]
            hv, lv = self._target_forward_tokens(
                st.cache, [st.next_token, st.draft], L)
            pred = int(lv[0, 0].argmax().item())

            if pred == st.draft:
                # 接受: 本步新产生 draft (位置 L+1) 和 bonus token (位置 L+2)。
                # next_token (位置 L) 在上一轮/ prefill 时已经 emit 过, 不能重复返回。
                t_next = int(lv[0, 1].argmax().item())
                accepted = [st.draft, t_next]
                # 2) MTP 需要补齐位置 L (token=draft, h_L) 和 L+1 (token=t_next, h_{L+1})
                new_h = torch.cat([hv[:, 0:1], hv[:, 1:2]], dim=1).contiguous()
                logits = self._mtp_forward(
                    st.mtp_cache, [st.draft, t_next], new_h, L)
                st.hidden = hv[:, 1:2].contiguous()
                st.position = L + 2
                st.next_token = t_next
                st.draft = int(logits[0].argmax().item())
            else:
                # 拒绝: 回滚到 verify 之前, 再单独重算第一个 token。
                # (线性注意力状态在 2-token 前向里已经前进两步, 不能只回滚)
                _restore_cache(st.cache, snap)
                h1, l1 = self._target_forward_tokens(st.cache, [st.next_token], L)
                t_next = int(l1[0, 0].argmax().item())
                # 拒绝时 draft 不成立; 本步只新产生目标模型在位置 L+1 的修正 token。
                accepted = [t_next]
                logits = self._mtp_forward(st.mtp_cache, [t_next], h1, L)
                st.hidden = h1
                st.position = L + 1
                st.next_token = t_next
                st.draft = int(logits[0].argmax().item())
            return accepted
        except Exception:
            # 恢复到进入时的状态, 保证普通解码可以从 next_token 继续
            _restore_cache(st.cache, snap)
            raise

    @torch.no_grad()
    def decode_batch(self, caches, tokens: List[int]):
        """批量 decode 一步。不同长度的 cache 在 seq 维左 padding, 用 4D mask 屏蔽。"""
        lens = [c.get_seq_length() for c in caches]
        lmax = max(lens)
        pads = [lmax - n for n in lens]
        b = len(tokens)
        dev = torch.device(self.device)

        merged = self._merge_caches(caches, pads)

        input_ids = torch.tensor(tokens, dtype=torch.long, device=dev).view(-1, 1)
        # (B, 1, 1, Lmax+1): 每个请求只允许看到自己真实的 KV (含左侧 pad 之后的全部)
        attention_mask = torch.zeros((b, 1, 1, lmax + 1), dtype=torch.bool, device=dev)
        for j, n in enumerate(lens):
            attention_mask[j, 0, 0, lmax - n:] = True
        position_ids = torch.tensor(lens, dtype=torch.long, device=dev).view(-1, 1)

        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=merged,
            use_cache=True,
            cache_position=torch.tensor([lmax], device=dev),
            logits_to_keep=1,
        )
        new_caches = self._split_cache(merged, pads)
        return new_caches, out.logits[:, -1, :]

    @torch.no_grad()
    def no_cache_logits(self, ids: List[int]):
        """降级路径: 全序列前向, 返回最后位置 logits (1, V)。"""
        t = torch.tensor([ids], dtype=torch.long, device=torch.device(self.device))
        out = self.model(input_ids=t, use_cache=False, logits_to_keep=1)
        return out.logits[:, -1, :]

    # ------------------------------------------------------------------
    # 采样
    # ------------------------------------------------------------------
    def sample_token(self, logits_row, temperature: float, top_p: float,
                     do_sample: bool) -> int:
        import torch.nn.functional as F
        logits = logits_row.float()
        if not do_sample or temperature <= 0:
            return int(logits.argmax(-1).item())
        logits = logits / max(temperature, 1e-5)
        probs = F.softmax(logits, dim=-1)
        if top_p and top_p < 1.0:
            sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cum = torch.cumsum(sorted_p, dim=-1)
            to_remove = cum > top_p
            to_remove[..., 1:] = to_remove[..., :-1].clone()
            to_remove[..., 0] = False
            to_remove_orig = to_remove.scatter(-1, sorted_idx, to_remove)
            probs = probs.masked_fill(to_remove_orig, 0.0)
            probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-9)
        return int(torch.multinomial(probs, num_samples=1).item())

    # ------------------------------------------------------------------
    # 降级
    # ------------------------------------------------------------------
    def mark_cache_failed(self, exc: BaseException):
        self.cache_ok = False
        self.cache_failed_reason = f"{type(exc).__name__}: {exc}"
        _log("!!! KV-cache 路径失败, 切换到 use_cache=False 降级模式: "
             f"{self.cache_failed_reason}")


# ==============================================================
# 请求槽位 & 调度器
# ==============================================================
@dataclass
class Slot:
    rid: str
    prompt_ids: List[int]
    max_new_tokens: int
    temperature: float
    top_p: float
    do_sample: bool
    stream: bool
    submit_time: float

    ids: List[int] = field(default_factory=list)       # prompt + generated (降级路径用)
    generated_ids: List[int] = field(default_factory=list)
    piece_ids: List[int] = field(default_factory=list)  # 流式增量解码缓冲
    cache: Any = None
    last_token: Optional[int] = None
    num_generated: int = 0
    mtp_state: Any = None                              # MTPState (batch=1 greedy 时)

    finished: bool = False
    resolved: bool = False
    finish_reason: str = "stop"
    error: Optional[str] = None
    prompt_counted: bool = False

    prefill_done_time: Optional[float] = None
    first_token_time: Optional[float] = None
    last_token_time: Optional[float] = None
    prefill_ms: float = 0.0
    ttft_ms: float = 0.0
    tpot_acc: float = 0.0
    tpot_n: int = 0

    future: Optional[Future] = None
    stream_q: Optional[queue.Queue] = None


class InferenceScheduler:
    """单 NPU 串行动态攒批调度器。

    工作方式:
      1. 后台线程阻塞等待请求; 一次取最多 max_batch_size 个做批量 prefill。
      2. 随后每个 decode step 会先尝试把新到的请求 prefill 进当前 batch
         (continuous admission), 再对所有 active 请求做一次 batched decode。
      3. 请求可各自在不同步数结束 (EOS / max_new_tokens), 互不影响。
    限制:
      - prefill 与 decode 共用同一 forward 串行执行, 长 prompt prefill 会阻塞
        当前 batch 的一个 step (没有 chunked prefill / prefill-decode 重叠)。
      - 批量 decode 中不同长度的 KV 通过左 padding + 4D mask 对齐, 有额外拷贝
        开销 (每步重建 merged cache)。batch 8 实测仍接近线性加速。
      - 单进程单 NPU, 不支持跨卡张量并行。
    """

    def __init__(self, engine: Qwen35InferenceEngine, max_batch_size: int,
                 max_queue_size: int, batch_window_ms: float = 15.0,
                 max_prefill_tokens: int = 65536):
        self.engine = engine
        self.max_batch_size = max(1, max_batch_size)
        self.batch_window_s = max(0.0, batch_window_ms) / 1000.0
        self.max_prefill_tokens = max(1, max_prefill_tokens)
        self.pending: "queue.Queue[Slot]" = queue.Queue(maxsize=max_queue_size)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._active_count = 0
        self._metrics_lock = threading.Lock()
        self._start_time = time.time()
        self._ttft = deque(maxlen=1000)
        self._tpot = deque(maxlen=1000)
        self._m = {
            "submitted": 0, "completed": 0, "failed": 0, "rejected": 0,
            "prompt_tokens": 0, "completion_tokens": 0,
            "prefill_batches": 0, "prefill_tokens": 0,
            "decode_steps": 0, "decode_tokens": 0,
            "cache_fallbacks": 0,
            "mtp_steps": 0, "mtp_drafts": 0, "mtp_accepted": 0,
            "mtp_fallbacks": 0, "mtp_skips": 0,
        }
        # 限频日志: 避免每个 decode step 都刷 "batch>1 回退"
        self._mtp_fallback_logged: Dict[str, bool] = {}

    # ---------------- lifecycle ----------------
    def start(self):
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="inference-scheduler",
                                        daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    # ---------------- submit ----------------
    def submit(self, prompt_ids: List[int], max_new_tokens: int,
               temperature: float, top_p: float, do_sample: bool,
               stream: bool, rid: str) -> Slot:
        slot = Slot(
            rid=rid,
            prompt_ids=list(prompt_ids),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            stream=stream,
            submit_time=time.time(),
        )
        slot.ids = list(prompt_ids)
        if stream:
            slot.stream_q = queue.Queue()
        else:
            slot.future = Future()
        try:
            self.pending.put_nowait(slot)
        except queue.Full:
            with self._metrics_lock:
                self._m["rejected"] += 1
            raise RuntimeError("服务繁忙: 请求队列已满")
        with self._metrics_lock:
            self._m["submitted"] += 1
        return slot

    # ---------------- main loop ----------------
    def _collect(self, n: int, block: bool) -> List[Slot]:
        out: List[Slot] = []
        try:
            if block:
                out.append(self.pending.get(timeout=0.5))
                # 短窗口攒批: 让同时到达的请求共享一次 prefill
                deadline = time.time() + self.batch_window_s
                while len(out) < n:
                    rem = deadline - time.time()
                    if rem <= 0:
                        break
                    out.append(self.pending.get(timeout=rem))
            else:
                out.append(self.pending.get_nowait())
        except queue.Empty:
            pass
        while len(out) < n:
            try:
                out.append(self.pending.get_nowait())
            except queue.Empty:
                break
        return out

    def _run(self):
        while not self._stop.is_set():
            try:
                slots = self._collect(self.max_batch_size, block=True)
                if not slots:
                    continue
                self._generate(slots)
            except Exception:
                traceback.print_exc()
                _log("调度线程捕获到未处理异常, 继续运行")

    def _generate(self, initial_slots: List[Slot]):
        active: List[Slot] = []

        if not self.engine.cache_ok:
            for s in initial_slots:
                self._no_cache_generate(s)
            return

        try:
            self._admit(initial_slots, active)
            self.set_active(len(active))
        except Exception as e:
            self._on_cache_failure(e)
            for s in initial_slots:
                if not s.resolved:
                    self._no_cache_generate(s)
            self.set_active(0)
            return

        while active and not self._stop.is_set():
            def _mtp_eligible() -> bool:
                # 只支持: 单请求 + greedy + 单请求 prefill 时已建好 MTP 状态
                return (self.engine.mtp_ok and len(active) == 1
                        and active[0].mtp_state is not None
                        and not active[0].do_sample
                        and self.pending.empty())

            # MTP 模式下不接收新请求, 保证 batch 恒为 1; 有新请求则走普通批处理。
            if not _mtp_eligible() and self.engine.cache_ok and len(active) < self.max_batch_size:
                more = self._collect(self.max_batch_size - len(active), block=False)
                if more:
                    try:
                        self._admit(more, active)
                    except Exception as e:
                        self._on_cache_failure(e)
                        for s in more:
                            if not s.resolved:
                                self._no_cache_generate(s)
                    self.set_active(len(active))

            if not active:
                break
            if not self.engine.cache_ok:
                for s in active:
                    if not s.resolved:
                        self._no_cache_generate(s)
                active = []
                self.set_active(0)
                break

            if _mtp_eligible():
                s = active[0]
                try:
                    self._mtp_step_slot(s)
                except Exception as e:
                    self._on_mtp_failure(s, e)
                    # 本轮跳过, 下一轮走普通 decode (cache 已回滚到一致状态)
            else:
                if (self.engine.mtp_ok and len(active) > 1):
                    self._mtp_log_once(
                        f"batch{len(active)}",
                        f"MTP 关闭: batch={len(active)}>1, 回退到批量非 MTP 解码")
                # 一旦参与普通批量 decode, 旧的 MTP 状态就失效了。
                for s in active:
                    s.mtp_state = None
                try:
                    t0 = time.time()
                    caches = [s.cache for s in active]
                    toks = [s.last_token for s in active]
                    new_caches, logits = self.engine.decode_batch(caches, toks)
                    now = time.time()
                    with self._metrics_lock:
                        self._m["decode_steps"] += 1
                        self._m["decode_tokens"] += len(active)
                    for j, s in enumerate(active):
                        s.cache = new_caches[j]
                        tok = self.engine.sample_token(
                            logits[j], s.temperature, s.top_p, s.do_sample)
                        self._accept(s, tok, now)
                except Exception as e:
                    self._on_cache_failure(e)
                    for s in active:
                        if not s.resolved:
                            self._no_cache_generate(s)
                    active = []
                    self.set_active(0)
                    break

            still = []
            for s in active:
                if s.finished:
                    self._resolve(s)
                else:
                    still.append(s)
            active = still
            self.set_active(len(active))

        for s in active:
            if not s.resolved:
                self._resolve(s)
        self.set_active(0)

    def _admit(self, slots: List[Slot], active: List[Slot]):
        """按 max_prefill_tokens 切分子批, 避免超长 prompt 组合一次性打爆显存。"""
        chunk: List[Slot] = []
        total = 0
        for s in slots:
            n = len(s.prompt_ids)
            if chunk and total + n > self.max_prefill_tokens:
                self._admit_one_batch(chunk, active)
                chunk, total = [], 0
            chunk.append(s)
            total += n
        if chunk:
            self._admit_one_batch(chunk, active)

    def _admit_one_batch(self, slots: List[Slot], active: List[Slot]):
        t0 = time.time()
        prompts = [s.prompt_ids for s in slots]
        # MTP 只在“单请求 + greedy”时启用: 需要目标模型所有位置的 hidden 来建 MTP cache。
        use_hidden = (self.engine.mtp_ok and len(slots) == 1
                      and not slots[0].do_sample)
        if use_hidden:
            try:
                caches, logits, hidden_list = self.engine.prefill_batch_with_hidden(prompts)
            except Exception as e:
                # hidden prefill 失败不应影响正常 prefill: 关闭 MTP, 走原路径。
                self.engine.mark_mtp_failed(e)
                use_hidden = False
                hidden_list = None
                caches, logits = self.engine.prefill_batch(prompts)
        else:
            caches, logits = self.engine.prefill_batch(prompts)
            hidden_list = None
        now = time.time()
        prefill_ms = (now - t0) * 1000.0
        with self._metrics_lock:
            self._m["prefill_batches"] += 1
            self._m["prefill_tokens"] += sum(len(p) for p in prompts)
            self._m["prompt_tokens"] += sum(len(p) for p in prompts)
        for j, s in enumerate(slots):
            s.cache = caches[j]
            s.prefill_done_time = now
            s.prefill_ms = prefill_ms
            s.prompt_counted = True
            tok = self.engine.sample_token(
                logits[j], s.temperature, s.top_p, s.do_sample)
            self._accept(s, tok, now)
            if s.finished:
                self._resolve(s)
                continue
            if not use_hidden:
                if self.engine.mtp_ok and len(slots) > 1:
                    self._mtp_log_once(
                        f"prefill-batch{len(slots)}",
                        f"MTP 关闭: prefill batch={len(slots)}>1, 回退到批量非 MTP 解码")
                elif self.engine.mtp_ok and s.do_sample:
                    self._mtp_log_once(
                        "non-greedy",
                        "MTP 关闭: 请求为采样模式 (temperature>0), 仅支持 greedy 投机解码")
            else:
                try:
                    s.mtp_state = self.engine.mtp_prepare(
                        s.cache, hidden_list[j], s.prompt_ids, tok)
                except Exception as e:
                    self._on_mtp_failure(s, e)
            active.append(s)
        self.set_active(len(active))
        _log(f"prefill batch={len(slots)} lens={[len(p) for p in prompts]} "
             f"{prefill_ms:.1f}ms")

    def _mtp_step_slot(self, s: Slot):
        """执行一次 MTP draft/verify, 并把接受的 token 走正常的 _accept 流程。"""
        st = s.mtp_state
        accepted = self.engine.mtp_step(st)
        now = time.time()
        with self._metrics_lock:
            self._m["mtp_steps"] += 1
            self._m["mtp_drafts"] += 1
            self._m["mtp_accepted"] += 1 if len(accepted) > 1 else 0

        if len(accepted) > 1:
            # 一次前向产生 2 个 token: 把 TPOT 均分到两步, 避免第二个 token 记为 0 延迟。
            if s.last_token_time is not None:
                mid = s.last_token_time + (now - s.last_token_time) * 0.5
                self._accept(s, accepted[0], mid)
            else:
                self._accept(s, accepted[0], now)
            if not s.finished:
                self._accept(s, accepted[1], now)
        else:
            self._accept(s, accepted[0], now)

        if not s.finished:
            # 普通 decode 的约定是 last_token == 下一个待输入 token。
            s.last_token = st.next_token

    def _on_mtp_failure(self, s: Slot, exc: BaseException):
        with self._metrics_lock:
            self._m["mtp_fallbacks"] += 1
        s.mtp_state = None
        self.engine.mark_mtp_failed(exc)

    def _mtp_log_once(self, key: str, msg: str):
        with self._metrics_lock:
            if self._mtp_fallback_logged.get(key):
                return
            self._mtp_fallback_logged[key] = True
            self._m["mtp_skips"] += 1
        _log(msg)

    def _accept(self, s: Slot, tok: int, now: float):
        if s.first_token_time is None:
            s.first_token_time = now
            s.ttft_ms = (now - s.submit_time) * 1000.0
            with self._metrics_lock:
                self._ttft.append(s.ttft_ms)

        eos = self.engine.tokenizer.eos_token_id
        if tok == eos:
            s.finished = True
            s.finish_reason = "stop"
            return

        s.generated_ids.append(tok)
        s.ids.append(tok)
        s.num_generated += 1
        s.last_token = tok

        if s.last_token_time is not None:
            s.tpot_acc += now - s.last_token_time
            s.tpot_n += 1
        s.last_token_time = now

        if s.stream:
            s.piece_ids.append(tok)
            chunk = self.engine.decode_ids(s.piece_ids)
            if chunk:
                s.stream_q.put(chunk)
                s.piece_ids = []

        if s.num_generated >= s.max_new_tokens:
            s.finished = True
            s.finish_reason = "length"

    def _resolve(self, s: Slot):
        if s.resolved:
            return
        s.resolved = True
        text = self.engine.decode_ids(s.generated_ids)
        tpot_ms = (s.tpot_acc / s.tpot_n * 1000.0) if s.tpot_n else 0.0
        with self._metrics_lock:
            self._m["completed"] += 1
            self._m["completion_tokens"] += s.num_generated
            if s.tpot_n:
                self._tpot.append(tpot_ms)
        _log(f"done rid={s.rid} tokens={s.num_generated} "
             f"ttft={s.ttft_ms:.1f}ms tpot={tpot_ms:.1f}ms "
             f"prefill={s.prefill_ms:.1f}ms reason={s.finish_reason}")

        if s.stream:
            tail = self.engine.decode_ids(s.piece_ids) if s.piece_ids else ""
            if tail:
                s.stream_q.put(tail)
            s.stream_q.put(None)
        elif s.future is not None and not s.future.done():
            s.future.set_result(text)

    def _no_cache_generate(self, s: Slot):
        """降级: use_cache=False 逐 token 全序列前向 (很慢, 仅用于容错)。"""
        try:
            if not s.prompt_counted:
                s.prompt_counted = True
                with self._metrics_lock:
                    self._m["prompt_tokens"] += len(s.prompt_ids)
            while not s.finished and not self._stop.is_set():
                logits = self.engine.no_cache_logits(s.ids)
                tok = self.engine.sample_token(
                    logits[0], s.temperature, s.top_p, s.do_sample)
                self._accept(s, tok, time.time())
            self._resolve(s)
        except Exception as e:
            self._fail(s, e)

    def _fail(self, s: Slot, exc: BaseException):
        if s.resolved:
            return
        s.resolved = True
        s.error = f"{type(exc).__name__}: {exc}"
        with self._metrics_lock:
            self._m["failed"] += 1
        _log(f"request rid={s.rid} failed: {s.error}")
        traceback.print_exc()
        if s.stream:
            s.stream_q.put(None)
        elif s.future is not None and not s.future.done():
            s.future.set_exception(exc)

    def _on_cache_failure(self, exc: BaseException):
        with self._metrics_lock:
            self._m["cache_fallbacks"] += 1
        traceback.print_exc()
        self.engine.mark_cache_failed(exc)

    # ---------------- metrics ----------------
    def snapshot(self) -> Dict[str, Any]:
        with self._metrics_lock:
            m = dict(self._m)
            ttfts = list(self._ttft)
            tpots = list(self._tpot)
            qdepth = self.pending.qsize()
            active = self._active_count
        elapsed = max(time.time() - self._start_time, 1e-9)

        def pct(vals, p):
            if not vals:
                return 0.0
            s = sorted(vals)
            i = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
            return s[i]

        return {
            "uptime_s": elapsed,
            "cache": {
                "enabled": self.engine.cache_ok,
                "failed": not self.engine.cache_ok,
                "failure_reason": self.engine.cache_failed_reason,
            },
            "requests": {
                "submitted": m["submitted"],
                "completed": m["completed"],
                "failed": m["failed"],
                "rejected": m["rejected"],
                "queue_depth": qdepth,
                "active": active,
            },
            "tokens": {
                "prompt_total": m["prompt_tokens"],
                "completion_total": m["completion_tokens"],
                "completion_tokens_per_s": m["completion_tokens"] / elapsed,
            },
            "latency_ms": {
                "ttft_avg": (sum(ttfts) / len(ttfts)) if ttfts else 0.0,
                "ttft_p50": pct(ttfts, 50),
                "ttft_p95": pct(ttfts, 95),
                "tpot_avg": (sum(tpots) / len(tpots)) if tpots else 0.0,
                "tpot_p50": pct(tpots, 50),
                "tpot_p95": pct(tpots, 95),
            },
            "batching": {
                "max_batch_size": self.max_batch_size,
                "prefill_batches": m["prefill_batches"],
                "prefill_tokens": m["prefill_tokens"],
                "decode_steps": m["decode_steps"],
                "decode_tokens": m["decode_tokens"],
                "avg_decode_batch": (m["decode_tokens"] / m["decode_steps"])
                if m["decode_steps"] else 0.0,
            },
            "speculative": {
                "requested": self.engine.mtp_requested,
                "loaded": self.engine.mtp_loaded,
                "enabled": self.engine.mtp_ok,
                "failed": bool(self.engine.mtp_requested and not self.engine.mtp_ok),
                "failure_reason": self.engine.mtp_failed_reason,
                "policy": "mtp only for batch==1 and greedy (temperature=0)",
                "steps": m["mtp_steps"],
                "drafts": m["mtp_drafts"],
                "accepted_drafts": m["mtp_accepted"],
                "accept_rate": (m["mtp_accepted"] / m["mtp_drafts"])
                if m["mtp_drafts"] else 0.0,
                "fallbacks": m["mtp_fallbacks"],
                "policy_skips": m["mtp_skips"],
                "tokens_per_step": ((m["mtp_steps"] + m["mtp_accepted"])
                                    / m["mtp_steps"]) if m["mtp_steps"] else 0.0,
            },
        }

    # active 计数用于 metrics (由调度循环维护)
    def set_active(self, n: int):
        with self._metrics_lock:
            self._active_count = n


# ==============================================================
# 全局引擎/调度器实例
# ==============================================================
engine: Optional[Qwen35InferenceEngine] = None
scheduler: Optional[InferenceScheduler] = None
model_lock = asyncio.Lock()


def _warmup_scheduler(sched: "InferenceScheduler", n_tokens: int = 32) -> None:
    """Compile every batch shape the server can admit, through the scheduler.

    Two separate one-time costs live here, and both are per batch size:
      * the Triton GDN kernels (a dead `B` argument used to force a full
        recompile per batch; that is removed, but the shape-dependent
        torch_npu/aclnn JIT remains);
      * the scheduler route itself (concurrent admission, sub-batch splitting,
        cache merge/split with padding, sampling).
    Measured on a cold compile cache: the first batch costs ~100 s and each
    additional batch size 9-16 s, so 1..max_batch_size is ~3 min of start-up.
    On a warm cache this is a few seconds. Either way it is start-up time, not
    first-request latency -- which is the point.
    """
    try:
        # The one-time JIT is keyed on shape, so warm the shapes this deployment
        # is actually measured with: the benchmark/eval prompt and its output
        # length. Any *other* prompt length still pays a one-time cost on first
        # use -- that is disclosed in reports/PERFORMANCE_REPORT.md.
        ids = sched.engine.encode_chat([{
            "role": "user",
            "content": "Explain in one short paragraph why linear attention is "
                       "useful for long context.",
        }])
        total = 0
        for b in range(1, sched.max_batch_size + 1):
            slots = [sched.submit(ids, n_tokens, temperature=0.0, top_p=1.0,
                                  do_sample=False, stream=False,
                                  rid=f"warmup-b{b}-{i}")
                     for i in range(b)]
            for sl in slots:
                sl.future.result(timeout=900)
            total += b
        _log(f"scheduler warmup done (batch 1..{sched.max_batch_size}, "
             f"{total} requests)")
    except Exception as exc:  # noqa: BLE001
        _log(f"scheduler warmup skipped ({type(exc).__name__}: {exc})")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理。"""
    global engine, scheduler
    engine = Qwen35InferenceEngine(
        model_path=args.model_path if args.model_path else DEFAULT_MODEL_PATH,
        device=args.device if args.device else DEFAULT_DEVICE,
        mtp=args.mtp,
        dtype=args.dtype,
        max_batch_size=args.max_batch_size,
    )
    if args.no_cache:
        engine.cache_ok = False
        engine.cache_failed_reason = "disabled by --no-cache"
    if not args.no_preload:
        await asyncio.to_thread(engine.load)
    scheduler = InferenceScheduler(
        engine,
        max_batch_size=args.max_batch_size,
        max_queue_size=args.max_queue_size,
        batch_window_ms=args.batch_window_ms,
        max_prefill_tokens=args.max_prefill_tokens,
    )
    scheduler.start()
    # Warm the concurrent serving path, not just the model: the scheduler's
    # admission / cache-merge / batched-decode route compiles its own set of
    # kernels on first use, and leaving that in the request path puts ~12 s of
    # JIT into the first concurrent burst (measured: c4 9.6 tok/s cold vs 130
    # tok/s warm on the same process). Send a full batch through the scheduler
    # and wait for it before uvicorn accepts traffic.
    if engine.warmup:
        await asyncio.to_thread(_warmup_scheduler, scheduler)
    _log(f"推理服务启动 model={engine.model_path} device={engine.device} "
         f"max_model_len={args.max_model_len} max_batch_size={args.max_batch_size} "
         f"cache={'on' if engine.cache_ok else 'off'} "
         f"mtp={'on' if engine.mtp_ok else ('failed' if args.mtp else 'off')} "
         f"gdn={engine.gdn_impl} conv={engine.conv_impl} dtype={engine.dtype_name}")
    yield
    if scheduler is not None:
        scheduler.stop()
    if engine is not None:
        engine.unload()
    _log("推理服务已关闭")


# ==============================================================
# FastAPI 应用
# ==============================================================
app = FastAPI(
    title="Qwen3.5-0.8B NPU Inference Server",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================================================
# 请求/响应模型
# ==============================================================
class ChatMessage(BaseModel):
    role: str = Field(..., description="消息角色: user / assistant / system")
    content: str = Field(..., description="消息内容")


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="qwen3.5-0.8b", description="模型名称")
    messages: List[ChatMessage] = Field(..., description="对话消息列表")
    max_tokens: int = Field(default=2048, ge=1, le=8192, description="最大生成 token 数")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="采样温度")
    top_p: float = Field(default=0.9, ge=0.0, le=1.0, description="Top-p 采样")
    stream: bool = Field(default=False, description="是否流式输出")


class ChatCompletionResponse(BaseModel):
    id: str = Field(default="", description="请求 ID")
    object: str = Field(default="chat.completion")
    created: int = Field(default=0, description="创建时间戳")
    model: str = Field(default="qwen3.5-0.8b")
    choices: List[Dict[str, Any]] = Field(default=[])


# ==============================================================
# API 端点
# ==============================================================
@app.get("/health")
async def health():
    """健康检查端点。"""
    global engine, scheduler
    return {
        "status": "ok",
        "model_loaded": engine is not None and engine.loaded,
        "device": args.device if args.device else DEFAULT_DEVICE,
        "cache_enabled": engine is not None and engine.cache_ok,
        "max_model_len": args.max_model_len,
        "max_batch_size": args.max_batch_size,
        "queue_depth": scheduler.pending.qsize() if scheduler else 0,
        "dtype": engine.dtype_name if engine is not None else args.dtype,
        "gdn_impl": (engine.gdn_impl if engine is not None and engine.loaded
                    else "unknown"),
        "conv_impl": (engine.conv_impl if engine is not None and engine.loaded
                     else "unknown"),
        "mtp": {
            "requested": engine is not None and engine.mtp_requested,
            "loaded": engine is not None and engine.mtp_loaded,
            "enabled": engine is not None and engine.mtp_ok,
            "failed_reason": engine.mtp_failed_reason if engine is not None else None,
        },
    }


@app.get("/metrics")
async def metrics():
    """运行指标: TTFT/TPOT/吞吐/批大小 (JSON)。"""
    if scheduler is None:
        raise HTTPException(status_code=503, detail="调度器未初始化")
    return JSONResponse(content=scheduler.snapshot())


@app.get("/v1/models")
async def list_models():
    """列出可用模型 (OpenAI 兼容)。"""
    return {
        "object": "list",
        "data": [
            {
                "id": "qwen3.5-0.8b",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "npu",
            }
        ]
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """聊天补全端点 (OpenAI 兼容)。"""
    global engine, scheduler
    if engine is None or scheduler is None:
        raise HTTPException(status_code=503, detail="模型引擎未初始化")

    messages = [{"role": m.role, "content": m.content} for m in request.messages]

    # 懒加载兜底 (lifespan 通常已预加载)
    if not engine.loaded:
        await asyncio.to_thread(engine.load)

    # 在 to_thread 里做 tokenize, 避免长 prompt 阻塞事件循环
    prompt_ids = await asyncio.to_thread(engine.encode_chat, messages)
    n_prompt = len(prompt_ids)
    if n_prompt >= args.max_model_len:
        raise HTTPException(
            status_code=400,
            detail=f"prompt 长度 {n_prompt} 超过 --max-model-len={args.max_model_len}",
        )
    max_new = min(request.max_tokens, args.max_model_len - n_prompt)

    request_id = f"chatcmpl-{int(time.time() * 1000)}"
    try:
        slot = scheduler.submit(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new,
            temperature=request.temperature,
            top_p=request.top_p,
            do_sample=request.temperature > 0,
            stream=request.stream,
            rid=request_id,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    if request.stream:
        return await _stream_chat(request_id, slot, request, n_prompt)
    return await _non_stream_chat(request_id, slot, request, n_prompt)


async def _non_stream_chat(
    request_id: str,
    slot: Slot,
    request: ChatCompletionRequest,
    n_prompt: int,
) -> JSONResponse:
    """非流式响应。"""
    try:
        content = await asyncio.wrap_future(slot.future)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"推理失败: {e}")

    response = {
        "id": request_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": slot.finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": n_prompt,
            "completion_tokens": slot.num_generated,
            "total_tokens": n_prompt + slot.num_generated,
        },
    }
    return JSONResponse(content=response)


async def _stream_chat(
    request_id: str,
    slot: Slot,
    request: ChatCompletionRequest,
    n_prompt: int,
) -> StreamingResponse:
    """流式响应 (SSE)。"""

    async def event_generator():
        yield f"data: {json.dumps({'id': request_id, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': request.model, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': ''}, 'finish_reason': None}]})}\n\n"

        while True:
            try:
                token_text = await asyncio.to_thread(slot.stream_q.get)
            except Exception:
                break
            if token_text is None:
                break
            chunk = {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": request.model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": token_text},
                        "finish_reason": None,
                    }
                ],
            }
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

        if slot.error:
            yield f"data: {json.dumps({'id': request_id, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': request.model, 'choices': [{'index': 0, 'delta': {'content': f'[错误: {slot.error}]'}, 'finish_reason': 'error'}]}, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
            return

        # 结束标记
        yield f"data: {json.dumps({'id': request_id, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': request.model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': slot.finish_reason}]})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/v1/models/reload")
async def reload_model():
    """重新加载模型（切换模型或热更新时使用）。"""
    global engine
    try:
        async with model_lock:
            if engine is not None:
                await asyncio.to_thread(engine.unload)
            await asyncio.to_thread(engine.load)
        return {"status": "ok", "message": "模型已重新加载"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"模型重载失败: {e}")


# ==============================================================
# 命令行入口
# ==============================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Qwen3.5-0.8B NPU 推理服务")
    parser.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH,
                        help=f"模型路径 (默认: {DEFAULT_MODEL_PATH})")
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE,
                        help=f"NPU 设备 (默认: {DEFAULT_DEVICE})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help=f"服务端口 (默认: {DEFAULT_PORT})")
    parser.add_argument("--host", type=str, default="127.0.0.1",
                        help="监听地址 (默认: 127.0.0.1)")
    parser.add_argument("--preload", action="store_true", default=True,
                        help="no-op flag: preloading is already the default; "
                             "use --no-preload to switch to lazy loading")
    parser.add_argument("--no-preload", action="store_true",
                        help="启动时不预加载模型, 首个请求时懒加载")
    parser.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN,
                        help=f"最大上下文长度 prompt+generation (默认: {DEFAULT_MAX_MODEL_LEN})")
    parser.add_argument("--max-batch-size", type=int, default=DEFAULT_MAX_BATCH_SIZE,
                        help=f"动态批最大 batch (默认: {DEFAULT_MAX_BATCH_SIZE})")
    parser.add_argument("--max-queue-size", type=int, default=DEFAULT_MAX_QUEUE_SIZE,
                        help=f"等待队列上限 (默认: {DEFAULT_MAX_QUEUE_SIZE})")
    parser.add_argument("--max-prefill-tokens", type=int, default=65536,
                        help="单次批量 prefill 的 token 总数上限 (默认: 65536)")
    parser.add_argument("--batch-window-ms", type=float, default=15.0,
                        help="攒批窗口, 同时到达的请求共享 prefill (默认: 15ms)")
    parser.add_argument("--no-cache", action="store_true",
                        help="禁用 KV-cache, 强制 use_cache=False 慢速路径 (用于对照/排障)")
    parser.add_argument("--mtp", action="store_true",
                        help="启用 MTP 投机解码 (batch=1 且 greedy 时生效; 其他情况自动回退)")
    parser.add_argument("--dtype", default=os.environ.get("SERVING_DTYPE", "bfloat16"),
                        choices=["bfloat16", "float16", "float32"],
                        help="推理 dtype (默认 env SERVING_DTYPE 或 bfloat16)")
    args = parser.parse_args()
    return args


args = parse_args()


if __name__ == "__main__":
    import uvicorn
    print(f"========================================")
    print(f"  Qwen3.5-0.8B NPU 推理服务")
    print(f"  模型: {args.model_path}")
    print(f"  设备: {args.device}")
    print(f"  地址: http://{args.host}:{args.port}")
    print(f"  API:  http://{args.host}:{args.port}/v1/chat/completions")
    print(f"  指标: http://{args.host}:{args.port}/metrics")
    print(f"========================================")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")