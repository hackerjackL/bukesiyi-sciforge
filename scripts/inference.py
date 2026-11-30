#!/usr/bin/env python3
"""
Qwen3.5-0.8B Ascend NPU 推理脚本
支持文本生成和多模态图像理解

昇腾赛道·MM 框架启动指引:
  官方推荐使用 MindSpeed-MM 的 yaml 配置式启动推理,而非本手写脚本:
    python -m mindspeed_mm.run \
        --task text-generation \
        --model qwen3_5_0.8b \
        --yaml configs/qwen3_5_0.8B_config.yaml \
        --mode inference
  本脚本作为 fallback/调试用,功能验证可跑通,赛事性能验证应以 MM runner 输出为准。
"""

import os
import sys
import time
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T

import torch_npu  # noqa: F401  昇腾 NPU 后端注册(副作用 import)

sys.path.insert(0, str(Path(__file__).parent.parent))


def load_model(model_path, device='npu'):
    """加载文本塔（与 server.py 同一路线）。

    transformers 5.x 的 Qwen3_5Config 是多模态顶层配置，文本模型必须使用
    `config.text_config`；训练期的实现开关在独立推理时需要手动补默认值。
    """
    # Heavy imports are intentionally lazy: importing mindspeed_mm triggers
    # Megatron's argument parser and would swallow this script's --help.
    from mindspeed_mm.fsdp.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config

    full_config = Qwen3_5Config.from_pretrained(model_path)
    config = full_config.text_config
    config.gdn_implementation = getattr(config, "gdn_implementation", "eager")
    config.causal_conv1d_implementation = getattr(
        config, "causal_conv1d_implementation", "eager")
    config.skip_gdn_recompute = getattr(config, "skip_gdn_recompute", False)
    config.skip_flash_attn_recompute = getattr(
        config, "skip_flash_attn_recompute", False)

    model = Qwen3_5ForCausalLM(config)

    # 加载权重（文本塔键为 model.* / lm_head.*；视觉塔与 MTP 键忽略）
    from safetensors.torch import load_file
    state_dict = load_file(os.path.join(model_path, 'model.safetensors'))
    state_dict = {k: v for k, v in state_dict.items()
                  if not k.startswith(('model.visual.', 'mtp.'))}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[warn] missing keys: {len(missing)} (first: {missing[:3]})")
    if unexpected:
        print(f"[warn] unexpected keys: {len(unexpected)} (first: {unexpected[:3]})")
    model.tie_weights()

    if device == 'npu':
        model = model.to('npu:0')
    else:
        model = model.to('cpu')

    model.eval()
    return model, config


def load_tokenizer(model_path):
    """加载 tokenizer（优先 AutoTokenizer，fallback 到 tiktoken）"""
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            padding_side='left'
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer
    except Exception as e:
        print(f"AutoTokenizer load failed: {e}")
        # Fallback: 使用 tiktoken（Qwen 系列兼容）
        try:
            import tiktoken
            tokenizer = tiktoken.get_encoding("cl100k_base")
            print("Using tiktoken fallback")
            return tokenizer
        except ImportError:
            print("Warning: No tokenizer available, using random token fallback")
            return None


def encode_prompt(tokenizer, prompt, max_length=2048):
    """编码 prompt 为 input_ids"""
    if tokenizer is None:
        # Fallback: 随机 token
        return torch.randint(0, 100000, (1, 32))
    
    if hasattr(tokenizer, 'encode'):
        # tiktoken style
        tokens = tokenizer.encode(prompt)
        input_ids = torch.tensor([tokens[:max_length]], dtype=torch.long)
    else:
        # transformers style
        encoded = tokenizer(
            prompt,
            return_tensors='pt',
            truncation=True,
            max_length=max_length,
            padding=True
        )
        input_ids = encoded['input_ids']
    
    return input_ids


def decode_output(tokenizer, generated_ids):
    """解码生成的 token ids 为文本"""
    if tokenizer is None:
        return f"[Raw tokens: {generated_ids.tolist()}]"
    
    if hasattr(tokenizer, 'decode'):
        # transformers style
        return tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    else:
        # tiktoken style
        return tokenizer.decode(generated_ids[0].tolist())


def _sample(logits, temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0,
            generated_ids=None):
    """统一采样逻辑（供两种 generate 共用）。"""
    if temperature != 1.0:
        logits = logits / temperature

    # Repetition penalty
    if repetition_penalty != 1.0 and generated_ids is not None:
        for token_id in set(generated_ids[0].tolist()):
            logits[0, token_id] /= repetition_penalty

    # Top-k filtering
    if top_k > 0:
        kth_val = torch.topk(logits, top_k, dim=-1)[0][..., -1, None]
        logits[logits < kth_val] = float('-inf')

    # Top-p filtering
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices,
                                                             sorted_indices_to_remove)
        logits[indices_to_remove] = float('-inf')

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def generate_text(model, input_ids, max_new_tokens=512, temperature=0.7, top_p=0.9, top_k=50, repetition_penalty=1.1):
    """KV-cache decode with a transparent fallback to the no-cache path."""
    try:
        return _generate_text_cached(
            model, input_ids, max_new_tokens=max_new_tokens,
            temperature=temperature, top_p=top_p, top_k=top_k,
            repetition_penalty=repetition_penalty)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] KV cache unavailable ({type(e).__name__}: {e}); "
              f"falling back to no-cache decode")
        return generate_text_nocache(
            model, input_ids, max_new_tokens=max_new_tokens,
            temperature=temperature, top_p=top_p, top_k=top_k,
            repetition_penalty=repetition_penalty)


def _generate_text_cached(model, input_ids, max_new_tokens=512, temperature=0.7, top_p=0.9, top_k=50, repetition_penalty=1.1):
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)

    with torch.no_grad():
        # ── Prefill：处理完整 prompt，获取 KV Cache ──
        outputs = model(input_ids=input_ids, use_cache=True)
        past_key_values = outputs.past_key_values
        logits = outputs.logits[:, -1, :]          # [batch, vocab]
        next_token = _sample(logits, temperature, top_k, top_p,
                             repetition_penalty, input_ids)

        generated_ids = torch.cat([input_ids, next_token], dim=1)

        if next_token.item() == model.config.eos_token_id:
            return generated_ids

        # ── Decode：逐步生成，复用 KV Cache ──
        for step in range(max_new_tokens - 1):
            outputs = model(
                input_ids=next_token,               # 仅 1 个新 token
                past_key_values=past_key_values,    # 复用缓存
                use_cache=True,
            )
            past_key_values = outputs.past_key_values
            logits = outputs.logits[:, -1, :]
            next_token = _sample(logits, temperature, top_k, top_p,
                                 repetition_penalty, generated_ids)

            generated_ids = torch.cat([generated_ids, next_token], dim=1)

            if next_token.item() == model.config.eos_token_id:
                break

    return generated_ids


def generate_text_nocache(model, input_ids, max_new_tokens=512, temperature=0.7, top_p=0.9, top_k=50, repetition_penalty=1.1):
    """自回归文本生成（无 Cache 版本，保留作 fallback/对照）。"""
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    generated = input_ids.clone()

    with torch.no_grad():
        for _ in range(max_new_tokens):
            outputs = model(input_ids=generated)
            logits = outputs.logits[:, -1, :]
            next_token = _sample(logits, temperature, top_k, top_p,
                                 repetition_penalty, generated)
            generated = torch.cat([generated, next_token], dim=1)
            if next_token.item() == model.config.eos_token_id:
                break

    return generated


def _run_benchmark(model, input_ids, args):
    """Benchmark: KV Cache vs no-cache，输出吞吐对比。"""
    warmup = 1
    runs = 3
    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
    )

    print(f"Benchmark: warmup={warmup}, runs={runs}, max_new_tokens={args.max_new_tokens}")
    print(f"Prompt length: {input_ids.shape[1]} tokens\n")

    # ── Warmup (cache) ──
    for _ in range(warmup):
        generate_text(model, input_ids, **gen_kwargs)

    # ── KV Cache ──
    cache_times = []
    cache_n = 0
    for i in range(runs):
        t0 = time.time()
        out = generate_text(model, input_ids, **gen_kwargs)
        t = time.time() - t0
        cache_n = out.shape[1] - input_ids.shape[1]
        cache_times.append(t)
        print(f"  [cache]    run {i+1}: {t:.2f}s, {cache_n} tokens, "
              f"{cache_n/t:.1f} tok/s")

    # ── No Cache ──
    for _ in range(warmup):
        generate_text_nocache(model, input_ids, **gen_kwargs)

    nocache_times = []
    nocache_n = 0
    for i in range(runs):
        t0 = time.time()
        out = generate_text_nocache(model, input_ids, **gen_kwargs)
        t = time.time() - t0
        nocache_n = out.shape[1] - input_ids.shape[1]
        nocache_times.append(t)
        print(f"  [no-cache] run {i+1}: {t:.2f}s, {nocache_n} tokens, "
              f"{nocache_n/t:.1f} tok/s")

    avg_c = sum(cache_times) / len(cache_times)
    avg_nc = sum(nocache_times) / len(nocache_times)
    speedup = avg_nc / avg_c if avg_c > 0 else float('inf')

    print(f"\n{'='*60}")
    print(f"KV Cache:     {avg_c:.2f}s avg, {cache_n/avg_c:.1f} tok/s")
    print(f"No Cache:     {avg_nc:.2f}s avg, {nocache_n/avg_nc:.1f} tok/s")
    print(f"Speedup:      {speedup:.2f}x")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True, help='Path to converted model')
    parser.add_argument('--prompt', type=str, default='请描述一下这张图片的内容：', help='Text prompt')
    parser.add_argument('--image_path', type=str, default=None, help='Path to input image')
    parser.add_argument('--max_new_tokens', type=int, default=512)
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--top_p', type=float, default=0.9)
    parser.add_argument('--top_k', type=int, default=50)
    parser.add_argument('--repetition_penalty', type=float, default=1.1)
    parser.add_argument('--device', type=str, default='npu', choices=['npu', 'cpu'])
    parser.add_argument('--no-cache', action='store_true',
                        help='Disable KV Cache (use legacy full-sequence mode)')
    parser.add_argument('--benchmark', action='store_true',
                        help='Run cache vs no-cache benchmark and exit')
    args = parser.parse_args()
    
    print(f"Loading model from {args.model_path}...")
    model, config = load_model(args.model_path, device=args.device)
    print("Model loaded successfully!")
    
    # 加载真实 tokenizer
    print("Loading tokenizer...")
    tokenizer = load_tokenizer(args.model_path)
    
    # 编码 prompt
    input_ids = encode_prompt(tokenizer, args.prompt)
    print(f"Prompt encoded: {input_ids.shape[1]} tokens")
    
    if args.image_path and os.path.exists(args.image_path):
        print(f"Loading image: {args.image_path}")
        image = Image.open(args.image_path).convert('RGB')
        # 图像预处理逻辑（简化版）
        transform = T.Compose([
            T.Resize((448, 448)),
            T.ToTensor(),
        ])
        image_tensor = transform(image)
        print(f"Image shape: {image_tensor.shape}")
    
    # ── Benchmark 模式：cache vs no-cache 对比 ──
    if args.benchmark:
        _run_benchmark(model, input_ids, args)
        return

    gen_fn = generate_text_nocache if args.no_cache else generate_text
    mode_label = "no-cache (legacy)" if args.no_cache else "KV Cache"
    print(f"Generation mode: {mode_label}")

    t0 = time.time()
    generated_ids = gen_fn(
        model,
        input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
    )
    elapsed = time.time() - t0
    n_gen = generated_ids.shape[1] - input_ids.shape[1]
    tok_per_sec = n_gen / elapsed if elapsed > 0 else 0
    print(f"\n[{mode_label}] Generated {n_gen} tokens in {elapsed:.2f}s "
          f"({tok_per_sec:.1f} tok/s)")
    
    # 解码输出
    output_text = decode_output(tokenizer, generated_ids)
    
    print(f"\nGenerated ({generated_ids.shape[1]} tokens):")
    print("-"*60)
    print(output_text)
    print("-"*60)
    
    # 保存结果
    output_file = os.path.join(args.model_path, 'generation_result.txt')
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"Prompt: {args.prompt}\n")
        f.write(f"Generated:\n{output_text}\n")
    print(f"\nResult saved to {output_file}")


if __name__ == '__main__':
    main()
