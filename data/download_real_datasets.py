#!/usr/bin/env python3
"""
真实数据集下载脚本 — 使用国内镜像 + HuggingFace datasets
下载: C-Eval, CMMLU, GSM8K, MMLU, HumanEval, COCO-caption, TextVQA
"""

import os
import sys
import json
import urllib.request
from pathlib import Path

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

DATA_DIR = Path(__file__).parent
DATA_DIR.mkdir(exist_ok=True)


def download(url: str, output: Path, timeout: int = 120) -> bool:
    """下载文件"""
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.stat().st_size > 100:
        print(f"  ⏭️  已存在: {output.name}")
        return True
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            if len(data) < 50:
                print(f"  ⚠️ 太小 ({len(data)}B): {url}")
                return False
            output.write_bytes(data)
            print(f"  ✅ {output.name} ({len(data)} bytes)")
            return True
    except Exception as e:
        print(f"  ❌ {output.name}: {e}")
        return False


def download_with_datasets_lib():
    """使用 HuggingFace datasets 库下载"""
    try:
        from datasets import load_dataset
    except ImportError:
        print("  ⚠️ datasets 库未安装，跳过")
        return {}
    
    results = {}
    
    # GSM8K
    print("\n=== GSM8K (datasets) ===")
    try:
        d = DATA_DIR / "gsm8k"
        d.mkdir(exist_ok=True)
        out = d / "test.jsonl"
        if not out.exists() or out.stat().st_size < 100:
            ds = load_dataset("openai/gsm8k", "main", split="test", trust_remote_code=True)
            with open(out, 'w', encoding='utf-8') as f:
                for item in ds:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
            print(f"  ✅ GSM8K: {len(ds)} samples → {out}")
        else:
            print(f"  ⏭️  已存在: {out}")
        results['gsm8k'] = True
    except Exception as e:
        print(f"  ❌ GSM8K: {e}")
        results['gsm8k'] = False
    
    # MMLU
    print("\n=== MMLU (datasets) ===")
    try:
        d = DATA_DIR / "mmlu"
        d.mkdir(exist_ok=True)
        out = d / "test.jsonl"
        if not out.exists() or out.stat().st_size < 100:
            ds = load_dataset("cais/mmlu", "all", split="test", trust_remote_code=True)
            with open(out, 'w', encoding='utf-8') as f:
                for item in ds:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
            print(f"  ✅ MMLU: {len(ds)} samples → {out}")
        else:
            print(f"  ⏭️  已存在: {out}")
        results['mmlu'] = True
    except Exception as e:
        print(f"  ❌ MMLU: {e}")
        results['mmlu'] = False
    
    # C-Eval
    print("\n=== C-Eval (datasets) ===")
    try:
        d = DATA_DIR / "ceval"
        d.mkdir(exist_ok=True)
        out = d / "val.jsonl"
        if not out.exists() or out.stat().st_size < 100:
            ds = load_dataset("ceval/ceval-exam", "all", split="val", trust_remote_code=True)
            with open(out, 'w', encoding='utf-8') as f:
                for item in ds:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
            print(f"  ✅ C-Eval: {len(ds)} samples → {out}")
        else:
            print(f"  ⏭️  已存在: {out}")
        results['ceval'] = True
    except Exception as e:
        print(f"  ❌ C-Eval: {e}")
        results['ceval'] = False
    
    # CMMLU
    print("\n=== CMMLU (datasets) ===")
    try:
        d = DATA_DIR / "cmmlu"
        d.mkdir(exist_ok=True)
        out = d / "test.jsonl"
        if not out.exists() or out.stat().st_size < 100:
            ds = load_dataset("haonan-li/cmmlu", "all", split="test", trust_remote_code=True)
            with open(out, 'w', encoding='utf-8') as f:
                for item in ds:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
            print(f"  ✅ CMMLU: {len(ds)} samples → {out}")
        else:
            print(f"  ⏭️  已存在: {out}")
        results['cmmlu'] = True
    except Exception as e:
        print(f"  ❌ CMMLU: {e}")
        results['cmmlu'] = False
    
    # HumanEval
    print("\n=== HumanEval (datasets) ===")
    try:
        d = DATA_DIR / "humaneval"
        d.mkdir(exist_ok=True)
        out = d / "test.jsonl"
        if not out.exists() or out.stat().st_size < 100:
            ds = load_dataset("openai/openai_humaneval", split="test", trust_remote_code=True)
            with open(out, 'w', encoding='utf-8') as f:
                for item in ds:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
            print(f"  ✅ HumanEval: {len(ds)} samples → {out}")
        else:
            print(f"  ⏭️  已存在: {out}")
        results['humaneval'] = True
    except Exception as e:
        print(f"  ❌ HumanEval: {e}")
        results['humaneval'] = False
    
    return results


def download_with_url():
    """使用直接 URL 下载"""
    results = {}
    
    # GSM8K
    print("\n=== GSM8K (URL) ===")
    d = DATA_DIR / "gsm8k"
    d.mkdir(exist_ok=True)
    results['gsm8k'] = download(
        "https://hf-mirror.com/datasets/openai/gsm8k/resolve/main/main/test.jsonl",
        d / "test.jsonl"
    )
    
    # HumanEval
    print("\n=== HumanEval (URL) ===")
    d = DATA_DIR / "humaneval"
    d.mkdir(exist_ok=True)
    results['humaneval'] = download(
        "https://hf-mirror.com/datasets/openai/openai_humaneval/resolve/main/data/test.jsonl",
        d / "test.jsonl"
    )
    
    # COCO Caption
    print("\n=== COCO Caption (URL) ===")
    d = DATA_DIR / "coco"
    d.mkdir(exist_ok=True)
    results['coco'] = download(
        "https://hf-mirror.com/datasets/lmms-lab/COCO-Caption2017/resolve/main/val2017.jsonl",
        d / "val2017.jsonl"
    )
    
    # TextVQA
    print("\n=== TextVQA (URL) ===")
    d = DATA_DIR / "textvqa"
    d.mkdir(exist_ok=True)
    results['textvqa'] = download(
        "https://hf-mirror.com/datasets/lmms-lab/TextVQA/resolve/main/TextVQA_0.5_val.jsonl",
        d / "val.jsonl"
    )
    
    return results


def main():
    print("=" * 60)
    print("真实数据集下载 (国内镜像 hf-mirror.com)")
    print("=" * 60)
    
    # 尝试 datasets 库
    results = download_with_datasets_lib()
    
    # URL 下载补充
    url_results = download_with_url()
    results.update(url_results)
    
    print("\n" + "=" * 60)
    print("下载结果:")
    for name, ok in results.items():
        print(f"  {'✅' if ok else '❌'} {name}")
    
    ok_count = sum(1 for v in results.values() if v)
    print(f"\n总计: {ok_count}/{len(results)} 数据集就绪")
    print("=" * 60)
    
    return 0 if ok_count >= 3 else 1


if __name__ == '__main__':
    sys.exit(main())
