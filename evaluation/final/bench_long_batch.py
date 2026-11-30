#!/usr/bin/env python3
"""Test concurrent long prompts (batch > 1) against server.py.

Server must be started with a matching max-model-len and max-batch-size:
  python3 server.py --port 8100 --device npu:0 --max-batch-size 4 \
      --max-model-len 262144 --max-prefill-tokens 65536

Usage:
  python3 bench_long_batch.py --tokens 100000 --concurrency 2 4
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import requests
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]


def build(tok, n: int) -> str:
    base = ("The study of long-context sequence models requires careful measurement "
            "of prefill latency, memory, and retrieval accuracy. ")
    reps = max(1, n // len(tok(base)["input_ids"]))
    text = base * reps
    ids = tok(text)["input_ids"]
    return tok.decode(ids[:n], skip_special_tokens=True) if len(ids) > n else text


def one(api: str, model: str, prompt: str, max_new: int) -> dict:
    t0 = time.time()
    try:
        r = requests.post(f"{api}/chat/completions", json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_new, "temperature": 0,
        }, timeout=1800)
        dt = time.time() - t0
        r.raise_for_status()
        j = r.json()
        return {"ok": True, "secs": round(dt, 2),
                "usage": j.get("usage")}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "secs": round(time.time() - t0, 2),
                "error": f"{type(e).__name__}: {e}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-base", default="http://127.0.0.1:8100/v1")
    ap.add_argument("--model", default="qwen3.5-0.8b")
    ap.add_argument("--tokens", type=int, default=100000)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--max-new-tokens", type=int, default=4)
    ap.add_argument("--output", default=str(ROOT / "reports/final/long_batch.json"))
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/Qwen3.5-0.8B"))
    prompt = build(tok, args.tokens)
    actual = len(tok(prompt)["input_ids"])
    rows = []
    for c in args.concurrency:
        results = []
        barrier = threading.Barrier(c)

        def worker(i):
            barrier.wait()
            results.append(one(args.api_base, args.model, prompt,
                               args.max_new_tokens))

        ths = [threading.Thread(target=worker, args=(i,)) for i in range(c)]
        t0 = time.time()
        [t.start() for t in ths]
        [t.join() for t in ths]
        wall = round(time.time() - t0, 2)
        row = {"concurrency": c, "tokens": actual, "wall_s": wall,
               "ok": sum(1 for r in results if r["ok"]),
               "results": results}
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "results"},
                         ensure_ascii=False), flush=True)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())