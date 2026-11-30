#!/usr/bin/env python3
"""HTTP concurrency sweep at 1/2/4/8/16 against a running server.py.

The measurement method is copied from the deployment skill's bench()
(`.agents/skills/qwen35-ascend-migrate/scripts/deploy.py`): same prompt, 32
output tokens, temperature 0, one untimed warm-up request first so the Triton
JIT cost does not land inside the throughput window, then a timed batch of
`concurrency` simultaneous requests.  The only additions are the extra
concurrency points and `--repeats` passes whose median is reported, so the
curve is comparable with `reports/deployment/run-003/DEPLOYMENT.json`.

Writes JSON to stdout; the shell driver wraps it into the artifact.

Usage:
    python3 scripts/bench/conc_sweep.py --port 18131 --label cap8 \
        --points 1,2,4,8,16 [--repeats 3] [--max-tokens 32]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

# Identical to deploy.py bench(): same sentence, so c1/c8 reproduce
# reports/deployment/run-003/DEPLOYMENT.json within run-to-run noise.
PROMPT = ("Explain in one short paragraph why linear attention is useful "
          "for long context.")


def chat(base: str, model: str, prompt: str, max_tokens: int) -> dict:
    t0 = time.time()
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": 0, "stream": False,
    }).encode()
    req = urllib.request.Request(
        base + "/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer x"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            data = json.load(r)
    except urllib.error.HTTPError as exc:
        return {"error": f"HTTP {exc.code}: {exc.read()[:200]!r}"}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"[:200]}
    usage = data.get("usage") or {}
    return {"completion_tokens": usage.get("completion_tokens"),
            "latency_s": round(time.time() - t0, 3)}


def bench(base: str, model: str, concurrency: int, max_tokens: int) -> dict:
    cold = chat(base, model, PROMPT, max_tokens)
    if "error" in cold:
        return {"concurrency": concurrency, "error": cold["error"],
                "cold_first_request_s": None}
    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(chat, base, model, PROMPT, max_tokens)
                for _ in range(concurrency)]
        for fut in as_completed(futs):
            results.append(fut.result())
    wall = time.time() - t0
    ok = [r for r in results if "error" not in r]
    toks = sum(int(r.get("completion_tokens") or 0) for r in ok)
    return {"concurrency": concurrency, "wall_s": round(wall, 3),
            "ok": len(ok), "failed": len(results) - len(ok),
            "output_tokens": toks,
            "aggregate_tok_s": round(toks / wall, 2) if wall else 0.0,
            "per_request_tok_s": round(
                toks / concurrency / wall, 2) if wall else 0.0,
            "cold_first_request_s": cold.get("latency_s"),
            "errors": [r["error"] for r in results if "error" in r][:3]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--points", default="1,2,4,8,16")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--model", default="")
    args = ap.parse_args()

    base = f"http://127.0.0.1:{args.port}"
    if not args.model:
        with urllib.request.urlopen(base + "/v1/models", timeout=10) as r:
            args.model = json.load(r)["data"][0]["id"]

    health = {}
    try:
        with urllib.request.urlopen(base + "/health", timeout=10) as r:
            health = json.load(r)
    except Exception as exc:  # noqa: BLE001
        print(f"warning: /health failed: {exc}", file=sys.stderr)

    points = [int(x) for x in args.points.split(",") if x.strip()]
    rows = []
    for c in points:
        runs = [bench(base, args.model, c, args.max_tokens)
                for _ in range(args.repeats)]
        good = [r["aggregate_tok_s"] for r in runs if "error" not in r]
        rows.append({
            "concurrency": c,
            "runs": runs,
            "aggregate_tok_s_runs": [round(x, 2) for x in good],
            "aggregate_tok_s_median": round(statistics.median(good), 2)
            if good else None,
            "aggregate_tok_s_min": round(min(good), 2) if good else None,
            "aggregate_tok_s_max": round(max(good), 2) if good else None,
            "failed_total": sum(r.get("failed", 0) for r in runs),
        })
        print(f"  {args.label} c{c:<2d} median="
              f"{rows[-1]['aggregate_tok_s_median']} runs={rows[-1]['aggregate_tok_s_runs']}",
              file=sys.stderr, flush=True)

    print(json.dumps({
        "label": args.label,
        "port": args.port,
        "model": args.model,
        "prompt": PROMPT,
        "prompt_tokens": 27,
        "max_tokens": args.max_tokens,
        "repeats": args.repeats,
        "method": ("deploy.py bench(): untimed warm-up then timed batch; "
                   "median of --repeats passes added here"),
        "server_health": {
            "max_batch_size": health.get("max_batch_size"),
            "dtype": health.get("dtype"),
            "gdn_impl": health.get("gdn_impl"),
            "conv_impl": health.get("conv_impl"),
            "mtp": health.get("mtp"),
        },
        "rows": rows,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
