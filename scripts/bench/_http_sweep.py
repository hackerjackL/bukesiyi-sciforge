#!/usr/bin/env python3
"""HTTP concurrency sweep helper for scripts/bench/dtype_http.sh."""
import json, sys, time, urllib.request, statistics
from concurrent.futures import ThreadPoolExecutor

PROMPT = ("Write the numbers 1 through 40 in English words, one per line.")


def one(_):
    body = json.dumps({"model": "qwen3.5-0.8b",
                       "messages": [{"role": "user", "content": PROMPT}],
                       "max_tokens": 64, "temperature": 0}).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer x"})
    t0 = time.perf_counter()
    d = json.load(urllib.request.urlopen(req, timeout=600))
    return d["usage"]["completion_tokens"], time.perf_counter() - t0


PORT, LABEL, GDN = sys.argv[1], sys.argv[2], sys.argv[3]
rows = []
for c in (1, 4, 8):
    runs = []
    for _ in range(3):
        with ThreadPoolExecutor(c) as ex:
            rs = list(ex.map(one, range(c)))
        tok = sum(t for t, _ in rs)
        wall = max(w for _, w in rs)
        runs.append(tok / wall)
    rows.append({"concurrency": c,
                 "tok_s_runs": [round(x, 2) for x in runs],
                 "aggregate_tok_s_median": round(statistics.median(runs), 2)})
print(json.dumps({"label": LABEL, "gdn_impl_reported": GDN, "rows": rows}))
