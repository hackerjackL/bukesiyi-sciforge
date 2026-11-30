#!/usr/bin/env python3
"""Cache-equivalence measurement that actually reports the bf16 divergence.

`tests/test_server_cache.py` asserts fp32/eager equivalence and hard-codes
`identical: True`; it never measures the shipped bf16 + Triton path, so the
bf16 row in `reports/final/cache_equivalence.json` had no generator in the
repo.  This script is that generator.

For each dtype it runs both greedy paths over the same prompt and compares
token by token:

  no-cache : full-sequence forward every step (`use_cache=False`) -> the GDN
             prefill path, i.e. the chunk kernel.
  cache    : prefill once, then one-step decode against the KV cache -> the
             GDN decode path, i.e. the fused-recurrent kernel.

The two kernels accumulate the delta rule in different orders, so on bf16 a
near-tie argmax can flip.  To show that a divergence really is a near tie and
not a logic error, the top1-top2 logit margin is recorded at every step and
reported for both paths at the divergence index.

Writes reports/final/cache_equivalence.json (merged with the fp32 fields that
test_server_cache.py already owns).

Usage:
    python3 -I tests/test_cache_equivalence_bf16.py [--tokens 32] [--device npu:0]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_ORIG_ARGV = sys.argv
sys.argv = [os.path.join(ROOT, "server.py"), "--no-preload"]
import server  # noqa: E402
sys.argv = _ORIG_ARGV

OUT = ROOT / "reports/final/cache_equivalence.json"

# Same prompt as tests/test_server_cache.py so the fp32 row stays comparable.
PROMPT = [{"role": "user", "content": "Name three differences between TCP and UDP."}]


def margin(row) -> float:
    """top1 - top2 logit gap; a small value means the argmax is a near tie."""
    top2 = row.float().topk(2).values
    return float((top2[0] - top2[1]).item())


def no_cache_greedy(engine, ids, n):
    ids = list(ids)
    toks, margins = [], []
    for _ in range(n):
        row = engine.no_cache_logits(ids)[0]
        margins.append(margin(row))
        t = int(row.float().argmax(-1).item())
        if t == engine.tokenizer.eos_token_id:
            break
        toks.append(t)
        ids.append(t)
    return toks, margins


def cache_greedy(engine, ids, n):
    caches, logits = engine.prefill_batch([ids])
    cache = caches[0]
    row = logits[0]
    margins = [margin(row)]
    t = int(row.float().argmax(-1).item())
    toks = []
    while len(toks) < n and t != engine.tokenizer.eos_token_id:
        toks.append(t)
        if len(toks) >= n:
            break
        caches, logits = engine.decode_batch([cache], [t])
        cache = caches[0]
        row = logits[0]
        margins.append(margin(row))
        t = int(row.float().argmax(-1).item())
    return toks, margins


def compare(a, ma, b, mb):
    """First index where the two greedy paths disagree, plus the tie evidence."""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return {
                "tokens_identical": i,
                "first_divergence_index": i,
                "identical": False,
                "no_cache_token": a[i], "cache_token": b[i],
                "no_cache_top1_top2_margin": round(ma[i], 4),
                "cache_top1_top2_margin": round(mb[i], 4),
            }
    return {"tokens_identical": n, "first_divergence_index": None,
            "identical": a[:n] == b[:n] and len(a) == len(b),
            "no_cache_len": len(a), "cache_len": len(b)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--dtypes", default="float32,bfloat16")
    args = ap.parse_args()

    artifact = {}
    if OUT.is_file():
        try:
            artifact = json.loads(OUT.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            artifact = {}

    for name in [d.strip() for d in args.dtypes.split(",") if d.strip()]:
        engine = server.Qwen35InferenceEngine(mtp=False, device=args.device,
                                              dtype=name)
        engine.load()
        ids = engine.encode_chat(PROMPT)
        a, ma = no_cache_greedy(engine, ids, args.tokens)
        b, mb = cache_greedy(engine, ids, args.tokens)
        res = compare(a, ma, b, mb)
        res.update({
            "tokens_requested": args.tokens,
            "prompt_tokens": len(ids),
            "gdn_impl": engine.gdn_impl, "conv_impl": engine.conv_impl,
            "method": ("no-cache = full forward per step (chunk GDN kernel); "
                       "cache = prefill once + 1-step decode "
                       "(fused-recurrent GDN kernel)"),
        })
        key = "no_cache_vs_cache" if name == "float32" else \
              f"{name}_triton_no_cache_vs_cache"
        artifact[key] = res
        print(f"[{name}] gdn={engine.gdn_impl} identical={res['identical']} "
              f"prefix={res['tokens_identical']}/{args.tokens} "
              f"first_divergence={res['first_divergence_index']}", flush=True)
        if not res["identical"] and res["first_divergence_index"] is not None:
            print(f"        at index {res['first_divergence_index']}: "
                  f"no-cache tok {res['no_cache_token']} (margin "
                  f"{res['no_cache_top1_top2_margin']}) vs cache tok "
                  f"{res['cache_token']} (margin "
                  f"{res['cache_top1_top2_margin']})")
        del engine

    artifact["device"] = args.device
    OUT.write_text(json.dumps(artifact, indent=1, ensure_ascii=False),
                   encoding="utf-8")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
