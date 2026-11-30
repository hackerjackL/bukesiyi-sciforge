#!/usr/bin/env python3
"""Run a unique bilingual query set through the real SciForge API.

No mock retrieval and no prefab ideas: each row calls /api/retrieve, then
/api/runs, and records the real critic/proposal/evidence result.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]


def get(url: str, payload=None, timeout=120):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(url, data=data, headers={"Content-Type": "application/json"},
                  method="GET" if payload is None else "POST")
    with urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:18121")
    ap.add_argument("--queries", default=str(ROOT / "tests/fixtures/random_queries_seed42.json"))
    ap.add_argument("--tag", default="random20")
    ap.add_argument("--output", default="")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--resume", action="store_true",
                    help="keep completed rows and retry failed/short rows")
    ap.add_argument("--redo", default="",
                    help="comma-separated row indices to rerun even if ok")
    ap.add_argument("--pause", type=float, default=0.5,
                    help="seconds between arXiv requests (be polite)")
    ap.add_argument("--retries", type=int, default=3,
                    help="retries for a transient retrieval 502/timeout")
    args = ap.parse_args()
    queries = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    out = Path(args.output) if args.output else ROOT / f"reports/experiments/{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    previous = {}
    if args.resume and out.exists():
        old = json.loads(out.read_text(encoding="utf-8"))
        previous = {r["i"]: r for r in old.get("rows", [])
                    if r.get("status") == "ok"}
    redo = {int(x) for x in args.redo.split(",") if x.strip()}
    for i in redo:
        previous.pop(i, None)
    rows = [previous[i] for i in sorted(previous)]
    for i, q in enumerate(queries, 1):
        if i in previous:
            continue
        if i > 1:
            time.sleep(args.pause)
        row = {"i": i, "query": q, "status": "started"}
        started = time.time()
        try:
            ret = None
            last = None
            for attempt in range(max(1, args.retries)):
                try:
                    ret = get(args.api + "/api/retrieve", {"query": q}, timeout=180)
                    break
                except Exception as exc:  # noqa: BLE001 - transient arXiv/UI 502
                    last = exc
                    time.sleep(5 * (attempt + 1))
            if ret is None:
                raise last  # type: ignore[misc]
            row["resolved_query"] = ret.get("resolved_query")
            row["papers"] = len(ret.get("papers", []))
            if row["papers"] < 2:
                row["status"] = "retrieval_short"
                row["wall_s"] = round(time.time() - started, 1)
                rows.append(row)
                rows.sort(key=lambda r: r["i"])
                out.write_text(json.dumps({"schema_version": "1.0", "tag": args.tag,
                                           "queries": len(queries), "rows": rows},
                                          ensure_ascii=False, indent=2), encoding="utf-8")
                continue
            run = get(args.api + "/api/runs", {
                "direction": q, "papers_path": ret["path"], "mode": "research"
            }, timeout=30)["run"]
            row["run_id"] = run["id"]
            deadline = time.time() + args.timeout
            while time.time() < deadline:
                job = get(f"{args.api}/api/runs/{run['id']}", timeout=30)["run"]
                if job["status"] in ("complete", "failed"):
                    break
                time.sleep(3)
            row["job_status"] = job.get("status")
            row["duration_ms"] = job.get("duration_ms")
            row["error"] = job.get("error")
            result = job.get("result") or {}
            row["stats"] = result.get("stats")
            row["critic"] = (result.get("critic") or {}).get("verdict")
            row["language"] = result.get("language")
            row["proposals"] = [
                {"id": p["id"], "title": p["title"], "text": p["proposal_text"],
                 "evidence": p.get("evidence_spans", []),
                 "localized": p.get("localized")}
                for p in result.get("proposals", [])
            ]
            row["status"] = "ok" if result else "no_result"
        except Exception as exc:  # noqa: BLE001
            row["status"] = "error"
            row["error"] = f"{type(exc).__name__}: {exc}"
        row["wall_s"] = round(time.time() - started, 1)
        rows.append(row)
        rows.sort(key=lambda r: r["i"])
        print(f"[{i}/{len(queries)}] {row['status']} papers={row.get('papers')} "
              f"proposals={len(row.get('proposals', []))} critic={row.get('critic')} "
              f"{row['wall_s']}s", flush=True)
        out.write_text(json.dumps({"schema_version": "1.0", "tag": args.tag,
                                   "queries": len(queries), "rows": rows},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
    ok = [r for r in rows if r["status"] == "ok"]
    print(json.dumps({"n": len(rows), "ok": len(ok),
                      "proposal_total": sum(len(r.get("proposals", [])) for r in ok),
                      "critic_pass": sum(1 for r in ok if r.get("critic") == "PASS"),
                      "unique_titles": len({p["title"] for r in ok for p in r["proposals"]}),
                      "out": str(out)}, ensure_ascii=False, indent=2))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
