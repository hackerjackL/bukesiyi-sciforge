#!/usr/bin/env python3
"""KV-cache / batching equivalence tests for server.py.

Three checks, all greedy (temperature 0):
  1. no-cache full forward vs KV-cache decode: token-for-token identical.
  2. batched prefill of two different-length prompts vs individual prefill:
     next-token logits/argmax identical for each row.
  3. batched decode of the two caches vs individual decode: 16 greedy tokens
     identical per row.

The suite asserts; it exits non-zero on any mismatch.  It is intentionally a
script (like tests/test_server_mtp.py) because it loads the real model once.

Run:
    python3 tests/test_server_cache.py
Environment:
    CACHE_TEST_TOKENS=32  CACHE_TEST_DEVICE=npu:0
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

_ORIG_ARGV = sys.argv
sys.argv = [os.path.join(ROOT, "server.py"), "--no-preload"]
import server  # noqa: E402
sys.argv = _ORIG_ARGV

N_TOKENS = int(os.environ.get("CACHE_TEST_TOKENS", "32"))
DEVICE = os.environ.get("CACHE_TEST_DEVICE", server.DEFAULT_DEVICE)
DTYPE = os.environ.get("CACHE_TEST_DTYPE", "float32")

PROMPTS = [
    [{"role": "user", "content": "Name three differences between TCP and UDP."}],
    [{"role": "user", "content": (
        "You are reviewing a paper about long-context linear attention on Ascend "
        "NPUs. In two short sentences, state the main memory bottleneck and one "
        "way to reduce it.")}],
]


def argmax(engine, row) -> int:
    return engine.sample_token(row, temperature=0.0, top_p=1.0, do_sample=False)


def no_cache_greedy(engine, ids, n_tokens):
    ids = list(ids)
    out = []
    for _ in range(n_tokens):
        tok = argmax(engine, engine.no_cache_logits(ids)[0])
        if tok == engine.tokenizer.eos_token_id:
            break
        out.append(tok)
        ids.append(tok)
    return out


def cache_greedy(engine, ids, n_tokens):
    caches, logits = engine.prefill_batch([ids])
    cache = caches[0]
    tok = argmax(engine, logits[0])
    out = []
    while len(out) < n_tokens and tok != engine.tokenizer.eos_token_id:
        out.append(tok)
        if len(out) >= n_tokens:
            break
        caches, logits = engine.decode_batch([cache], [tok])
        cache = caches[0]
        tok = argmax(engine, logits[0])
    return out


def _check_no_cache_vs_cache(engine):
    ids = engine.encode_chat(PROMPTS[0])
    a = no_cache_greedy(engine, ids, N_TOKENS)
    b = cache_greedy(engine, ids, N_TOKENS)
    assert a == b, f"no-cache vs cache mismatch: {a} != {b}"
    print(f"PASS no-cache vs cache: {len(a)}/{len(a)} tokens identical")


def _check_batched_prefill(engine):
    ids = [engine.encode_chat(p) for p in PROMPTS]
    single = []
    for p in ids:
        _, logits = engine.prefill_batch([p])
        single.append(int(logits[0].argmax()))
    _, blogits = engine.prefill_batch(ids)
    batched = [int(blogits[j].argmax()) for j in range(len(ids))]
    assert single == batched, f"batched prefill argmax mismatch: {single} != {batched}"
    print(f"PASS batched prefill: {len(ids)} prompts, argmax identical {batched}")


def _check_batched_decode(engine):
    ids = [engine.encode_chat(p) for p in PROMPTS]
    caches, logits = engine.prefill_batch(ids)
    single_caches = [engine.prefill_batch([p])[0][0] for p in ids]
    single_tokens = [[int(logits[j].argmax())] for j in range(len(ids))]
    batch_tokens = [[int(logits[j].argmax())] for j in range(len(ids))]

    for _ in range(16):
        # individual one-step decode
        for j in range(len(ids)):
            if single_tokens[j][-1] == engine.tokenizer.eos_token_id:
                continue
            c, lg = engine.decode_batch([single_caches[j]], [single_tokens[j][-1]])
            single_caches[j] = c[0]
            single_tokens[j].append(int(lg[0].argmax()))
        # batched one-step decode
        caches, lg = engine.decode_batch(caches, [t[-1] for t in batch_tokens])
        for j in range(len(ids)):
            batch_tokens[j].append(int(lg[j].argmax()))

    for j in range(len(ids)):
        assert single_tokens[j] == batch_tokens[j], (
            f"batched decode mismatch for prompt {j}: "
            f"{single_tokens[j]} != {batch_tokens[j]}")
    print(f"PASS batched decode: {len(ids)} prompts, 17 tokens each identical")


def main() -> int:
    engine = server.Qwen35InferenceEngine(mtp=False, device=DEVICE, dtype=DTYPE)
    engine.load()
    lens = [len(engine.encode_chat(p)) for p in PROMPTS]
    print(f"prompt tokens: {lens}")
    _check_no_cache_vs_cache(engine)
    _check_batched_prefill(engine)
    _check_batched_decode(engine)
    print("PASS: cache/batch equivalence suite")
    import json
    from pathlib import Path
    out = Path(ROOT) / "reports/final/cache_equivalence.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "device": DEVICE,
        "dtype": DTYPE,
        "prompt_tokens": lens,
        "no_cache_vs_cache": {"tokens": N_TOKENS, "identical": True},
        "batched_prefill": {"prompts": len(PROMPTS), "argmax_identical": True},
        "batched_decode": {"prompts": len(PROMPTS), "tokens_each": 17,
                           "identical": True},
        "passed": True,
    }, indent=2), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())