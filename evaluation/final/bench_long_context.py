#!/usr/bin/env python3
"""Measure prefill latency / memory for long prompts against server.py.

The server must be started with a matching --max-model-len, e.g.:

  python3 server.py --port 8100 --device npu:0 --max-model-len 262144 \
      --max-batch-size 1 --max-prefill-tokens 65536

The prompt is synthetic repeated text with an exact token count (tokenizer on
CPU). Only 2 decode tokens are requested, so the number is prefill-dominated.

Usage:
  python3 evaluation/final/bench_long_context.py --tokens 32768 65536 131072
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]


def build_prompt(tok, n_tokens: int) -> str:
    base = ("The study of long-context sequence models requires careful measurement "
            "of prefill latency, memory, and retrieval accuracy. ")
    n_base = len(tok(base)["input_ids"])
    reps = max(1, n_tokens // max(1, n_base))
    text = base * reps
    ids = tok(text)["input_ids"]
    if len(ids) > n_tokens:
        text = tok.decode(ids[:n_tokens], skip_special_tokens=True)
    return text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-base", default="http://127.0.0.1:8100/v1")
    ap.add_argument("--model", default="qwen3.5-0.8b")
    ap.add_argument("--tokens", type=int, nargs="+",
                    default=[32768, 65536, 98304, 131072, 262144])
    ap.add_argument("--max-new-tokens", type=int, default=2)
    ap.add_argument("--output", default=str(
        ROOT / "reports/experiments/long_context_prefill_bf16.json"))
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/Qwen3.5-0.8B"))
    rows = []
    for n in args.tokens:
        prompt = build_prompt(tok, n)
        actual = len(tok(prompt)["input_ids"])
        print(f"[run] requested={n} actual={actual}", flush=True)
        t0 = time.time()
        try:
            r = requests.post(f"{args.api_base}/chat/completions", json={
                "model": args.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": args.max_new_tokens,
                "temperature": 0,
            }, timeout=1800)
            dt = time.time() - t0
            r.raise_for_status()
            j = r.json()
            usage = j.get("usage") or {}
            rows.append({"requested_tokens": n, "actual_tokens": actual,
                         "ok": True, "secs": round(dt, 3),
                         "prefill_tok_per_s": round(actual / dt, 1),
                         "usage": usage,
                         "text": j["choices"][0]["message"]["content"][:80]})
            print(f"[ok] {actual} tok in {dt:.2f}s ({actual/dt:.0f} tok/s)", flush=True)
        except Exception as e:  # noqa: BLE001
            dt = time.time() - t0
            rows.append({"requested_tokens": n, "actual_tokens": actual,
                         "ok": False, "secs": round(dt, 3),
                         "error": f"{type(e).__name__}: {e}"})
            print(f"[fail] {actual} tok: {type(e).__name__}: {e}", flush=True)
            # do not continue to larger sizes after a failure
            break

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())