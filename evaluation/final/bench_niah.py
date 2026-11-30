#!/usr/bin/env python3
"""Needle-in-a-haystack quality check for the long-context claim.

The performance table proves *capacity* (a 250k prompt can be prefilled).  This
script checks *quality*: a unique passcode is inserted once into a synthetic
haystack, and the model must return it.  A failure is a real limitation and is
reported as such; it does not affect the separate prefill-throughput number.

Usage (server already running):
    python3 evaluation/final/bench_niah.py \
        --api-base http://127.0.0.1:18130/v1 \
        --tokens 8192 32768 131072 262144 \
        --depth 0.5 --output reports/final/niah.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import requests

FILLER = (
    "The research group reviewed experimental results, compared hardware "
    "configurations, and recorded the measurement protocol in the lab notebook. "
)
NEEDLE_TMPL = "The secret passcode is {} . Remember it."
QUESTION = ("What is the secret passcode? Answer with the passcode only, "
            "without any explanation.")


def build_body(tokens: int, tok) -> str:
    """Build a filler body whose token count is within ~2% of `tokens`."""
    chars = max(1000, tokens * 7)
    body = ""
    for _ in range(6):
        body = FILLER * (chars // len(FILLER) + 1)
        n = len(tok(body).input_ids)
        if abs(n - tokens) <= max(64, int(tokens * 0.02)):
            break
        chars = max(1000, int(chars * tokens / max(1, n)))
    return body[:chars]


def build_prompt(tokens: int, depth: float, code: str, tok) -> str:
    # Build a haystack of approximately `tokens` tokens, then insert the needle
    # at a character position corresponding to `depth`.
    body = build_body(max(1, tokens - 64), tok)
    cut = int(len(body) * depth)
    return (body[:cut] + "\n" + NEEDLE_TMPL.format(code) + "\n" + body[cut:] +
            "\n\n" + QUESTION)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-base", default="http://127.0.0.1:18130/v1")
    ap.add_argument("--model", default="qwen3.5-0.8b")
    ap.add_argument("--tokens", type=int, nargs="+",
                    default=[8192, 32768, 131072, 262144])
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--output", default="reports/final/niah.json")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("models/Qwen3.5-0.8B")
    rng = random.Random(2026)
    rows = []
    for n in args.tokens:
        code = f"ZX-{rng.randrange(100000, 999999)}-QY"
        prompt = build_prompt(n, args.depth, code, tok)
        real = len(tok(prompt).input_ids)
        t0 = time.time()
        try:
            r = requests.post(f"{args.api_base.rstrip('/')}/chat/completions", json={
                "model": args.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 24, "temperature": 0,
            }, timeout=1800)
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"]
            ok = code in text
            rows.append({"requested_tokens": n, "actual_tokens": real,
                         "depth": args.depth, "code": code, "output": text,
                         "exact": bool(ok), "secs": round(time.time() - t0, 2)})
        except Exception as e:  # noqa: BLE001
            rows.append({"requested_tokens": n, "actual_tokens": real,
                         "depth": args.depth, "code": code,
                         "error": f"{type(e).__name__}: {e}",
                         "exact": False, "secs": round(time.time() - t0, 2)})
        print(json.dumps(rows[-1], ensure_ascii=False)[:300], flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "note": ("Capacity (prefill time) and quality (needle retrieval) are "
                 "separate claims. A miss here is reported as a limitation."),
        "depth": args.depth,
        "results": rows,
        "pass_rate": round(sum(1 for r in rows if r["exact"]) / max(1, len(rows)), 3),
    }
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"pass_rate={summary['pass_rate']} wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())