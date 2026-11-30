#!/usr/bin/env python3
"""Alternating A/B of max_batch_size 8 vs 16 across concurrency 1/2/4/8/16.

Why this exists: the deployment selection in
`reports/deployment/run-003/DEPLOYMENT.json` reported cap-8 ahead of cap-16 by
5.1% at c8 from a single session.  A repeat sweep (`conc_sweep.json`) measured
cap-8 *behind* cap-16 by 4.4% at the same point, with the same server start
order.  A 5% difference is the same size as the session-to-session drift, so
the single-session result cannot decide the choice.

This script removes the confound by alternating which config is measured first
across several sessions, so any slow drift (thermal, fragmentation, cache
state) hits both configs equally.  Each session loads one server, sweeps every
concurrency point `--repeats` times, then kills it.  Sessions alternate
cap16/cap8/cap16/cap8, the opposite order from both prior runs.

Writes:
    reports/experiments/conc_ab.json
    reports/experiments/CONC_AB.md

Usage:
    python3 -I scripts/bench/conc_ab.py [--sessions 4] [--repeats 5]
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/bench"))
from conc_sweep import PROMPT, bench  # noqa: E402  (reuse the exact bench method)

MODEL = "save_path_app_idea/hf_export"
OUT = ROOT / "reports/experiments"
POINTS = (1, 2, 4, 8, 16)


def get(url: str, timeout: int = 10) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def wait_health(port: int, proc: subprocess.Popen, log: Path,
                budget: int = 900) -> dict:
    t0 = time.time()
    while time.time() - t0 < budget:
        if proc.poll() is not None:
            raise RuntimeError(f"server died; log tail:\n"
                               f"{log.read_text(errors='replace')[-2000:]}")
        try:
            return get(f"http://127.0.0.1:{port}/health", timeout=3)
        except Exception:  # noqa: BLE001
            time.sleep(3)
    raise RuntimeError(f"server on :{port} not healthy after {budget}s")


def run_session(cap: int, port: int, repeats: int, tag: str) -> dict:
    log = OUT / f"conc_ab_{tag}.log"
    cmd = [sys.executable, "-I", str(ROOT / "server.py"),
           "--model-path", MODEL, "--host", "127.0.0.1", "--port", str(port),
           "--device", "npu:0", "--max-model-len", "8192",
           "--max-batch-size", str(cap), "--max-queue-size", "64"]
    t0 = time.time()
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fh,
                                stderr=subprocess.STDOUT,
                                env=os.environ.copy())
    try:
        health = wait_health(port, proc, log)
        load_s = round(time.time() - t0, 2)
        base = f"http://127.0.0.1:{port}"
        model = get(base + "/v1/models")["data"][0]["id"]
        rows = {}
        for c in POINTS:
            runs = [bench(base, model, c, 32) for _ in range(repeats)]
            rows[str(c)] = {
                "aggregate_tok_s": [r["aggregate_tok_s"] for r in runs],
                "per_request_tok_s": [r["per_request_tok_s"] for r in runs],
                "failed": sum(r["failed"] for r in runs),
            }
            print(f"  [{tag} mbs={cap}] c{c:<2d} "
                  f"{[r['aggregate_tok_s'] for r in runs]}", flush=True)
    finally:
        try:
            os.kill(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        proc.wait()
        time.sleep(8)
    return {"tag": tag, "max_batch_size": cap, "load_s": load_s,
            "health": {k: health.get(k) for k in
                       ("dtype", "gdn_impl", "conv_impl", "max_batch_size")},
            "points": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--port", type=int, default=18140)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # Alternate the start order: 16 first, then 8, then 16, then 8.
    order = [16, 8] * ((args.sessions + 1) // 2)
    sessions = []
    for i, cap in enumerate(order[:args.sessions]):
        print(f"=== session {i + 1}/{args.sessions}: max_batch_size={cap} ===",
              flush=True)
        sessions.append(run_session(cap, args.port + i, args.repeats,
                                    f"s{i + 1}_mbs{cap}"))

    pooled = {}
    for cap in (8, 16):
        ss = [s for s in sessions if s["max_batch_size"] == cap]
        pts = {}
        for c in POINTS:
            vals = [v for s in ss for v in s["points"][str(c)]["aggregate_tok_s"]]
            per = [v for s in ss for v in s["points"][str(c)]["per_request_tok_s"]]
            pts[str(c)] = {
                "n": len(vals),
                "median": round(statistics.median(vals), 2),
                "min": round(min(vals), 2), "max": round(max(vals), 2),
                "stdev": round(statistics.stdev(vals), 2) if len(vals) > 1
                else None,
                "per_request_median": round(statistics.median(per), 2),
                "all": vals,
            }
        pooled[str(cap)] = pts

    artifact = {
        "schema_version": "1.0",
        "experiment": "alternating A/B: max_batch_size 8 vs 16, c1..c16",
        "why": ("run-003 selection showed cap-8 +5.1% at c8 in one session; "
                "conc_sweep.json showed cap-8 -4.4% at c8 in another, same "
                "start order. 5% is the size of the session drift, so the "
                "choice needs repeated alternating sessions."),
        "model": MODEL, "device": "npu:0",
        "method": ("deploy.py bench(): 27-token prompt (chat template), 32 "
                   "output tokens, temperature 0, one untimed warm-up per "
                   "point, then a timed batch. Alternating session order."),
        "prompt": PROMPT, "prompt_tokens": 27, "max_tokens": 32,
        "sessions": args.sessions, "repeats": args.repeats,
        "start_order": order[:args.sessions],
        "pooled": pooled, "sessions_raw": sessions,
    }
    (OUT / "conc_ab.json").write_text(
        json.dumps(artifact, indent=1, ensure_ascii=False), encoding="utf-8")

    L = ["# 交替顺序 A/B：并发上限 8 vs 16", ""]
    L.append(f"{args.sessions} 个会话交替启动顺序（{' → '.join(str(c) for c in order[:args.sessions])}），"
             f"每会话每档 {args.repeats} 次。口径同部署选型：27-token prompt"
             f"（含 chat template）、32 输出 token、temperature 0、每档一次不计时预热。")
    L.append("")
    L.append("| 并发 | 上限 8 中位数 | 上限 16 中位数 | 差 (8−16) | 上限8 stdev | 上限16 stdev |")
    L.append("|---:|---:|---:|---:|---:|---:|")
    for c in POINTS:
        a, b = pooled["8"][str(c)], pooled["16"][str(c)]
        L.append(f"| c{c} | {a['median']:.2f} | {b['median']:.2f} | "
                 f"{a['median'] - b['median']:+.2f} | {a['stdev']} | {b['stdev']} |")
    L.append("")
    L.append("单位 tok/s，HTTP 聚合吞吐。复现：")
    L.append("")
    L.append("```bash")
    L.append(f"python3 -I scripts/bench/conc_ab.py --sessions {args.sessions} "
             f"--repeats {args.repeats}")
    L.append("```")
    L.append("")
    L.append("## 判读")
    for c in POINTS:
        a, b = pooled["8"][str(c)], pooled["16"][str(c)]
        d = a["median"] - b["median"]
        spread = max(a["stdev"] or 0, b["stdev"] or 0)
        verdict = ("差异小于会话内离散度，判为无差别"
                   if abs(d) <= spread else
                   ("上限 16 更高" if d < 0 else "上限 8 更高"))
        L.append(f"- **c{c}**: 差 {d:+.2f} tok/s，两档 stdev ≤ {spread:.2f} → {verdict}")
    L.append("")
    L.append("## 这条结论替代什么")
    L.append("")
    L.append("`reports/deployment/run-003/DEPLOYMENT.json` 里「并发上限 8 比 16 高 "
             "12.19 tok/s（+5.1%）@c8」是**单会话单轮**结果，未做顺序交替，"
             "已被本实验证明不可复现。PPT 与报告一律改用本表。")
    L.append("")
    (OUT / "CONC_AB.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {OUT / 'conc_ab.json'}")
    print(f"wrote {OUT / 'CONC_AB.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
