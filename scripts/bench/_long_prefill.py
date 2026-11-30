#!/usr/bin/env python3
"""Long-context prefill helper for scripts/bench/dtype_long_context.sh."""
import json, re, subprocess, sys, time, urllib.request

PORT, LABEL, TK = sys.argv[1], sys.argv[2], int(sys.argv[3])
UNIT = ("ascend npu long context needle haystack retrieval anchor document "
        "passage sentence token model ").split()
# 每词约 1.15 token (由 131072 轮标定); 向上取整保证不低于目标
words = int(TK / 1.15)
prompt = " ".join(UNIT[i % len(UNIT)] for i in range(words))
body = json.dumps({"model": "qwen3.5-0.8b",
                   "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": 2, "temperature": 0}).encode()
req = urllib.request.Request(
    f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
    headers={"Content-Type": "application/json", "Authorization": "Bearer x"})
t0 = time.perf_counter()
d = json.load(urllib.request.urlopen(req, timeout=3000))
wall = time.perf_counter() - t0
pt = d["usage"]["prompt_tokens"]
hbm = None
try:
    out = subprocess.run(["npu-smi", "info"], capture_output=True,
                         text=True, timeout=30).stdout
    for ln in out.splitlines():
        m = re.search(r"(\d+)\s*/\s*65536", ln)
        if m:
            hbm = int(m.group(1))
            break
except Exception:
    pass
print(json.dumps({"label": LABEL, "requested": TK,
                  "actual_prompt_tokens": pt, "secs": round(wall, 2),
                  "tok_s": round(pt / wall, 1), "hbm_mb_after": hbm}))
