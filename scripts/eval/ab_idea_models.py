#!/usr/bin/env python3
"""Fair A/B of two idea models on the same retrieved papers.

Retrieval happens once per question (base model rewrite + live arXiv).  The
deterministic evidence/gap/match stages are built once, copied, and only the
idea model differs.  Each side is scored by the mechanical critic; every quote
is re-checked against the run's abstracts.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / ".agents/skills/_sciforge_common/sciforge.py"
IDEAS = ROOT / "scripts/model_ideas.py"


def post(url: str, payload: dict, timeout: int = 180):
    req = Request(url, data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def run(cmd: list[str], timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)


def build_workspace(q: str, papers_path: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    steps = [
        [sys.executable, "-I", str(ENGINE), "lit-survey", "--papers", papers_path,
         "--out", str(out), "--direction", q, "--dry-run"],
        [sys.executable, "-I", str(ENGINE), "evidence", "--workspace", str(out)],
        [sys.executable, "-I", str(ENGINE), "gap", "--workspace", str(out), "--direction", q],
        [sys.executable, "-I", str(ENGINE), "matches", "--workspace", str(out)],
    ]
    for cmd in steps:
        p = run(cmd, timeout=300)
        if p.returncode != 0:
            raise RuntimeError(f"stage failed: {' '.join(cmd[-3:])}: {p.stderr[-400:]}")


def idea_run(workspace: Path, api_base: str, timeout: int = 900) -> dict:
    p = run([sys.executable, "-I", str(IDEAS), "--workspace", str(workspace),
             "--api-base", api_base, "--model", "qwen3.5-0.8b"], timeout=timeout)
    if p.returncode != 0:
        return {"ok": False, "error": (p.stderr or p.stdout)[-800:]}
    try:
        return {"ok": True, "summary": json.loads(p.stdout)}
    except json.JSONDecodeError:
        return {"ok": False, "error": p.stdout[-800:]}


def critic(workspace: Path) -> dict:
    p = run([sys.executable, "-I", str(ENGINE), "critic", "--workspace", str(workspace)], timeout=120)
    path = workspace / "refine-logs/CRITIC_AUDIT.json"
    if not path.exists():
        return {"verdict": "MISSING", "stderr": p.stderr[-300:]}
    return json.loads(path.read_text(encoding="utf-8"))


def load_nodes(workspace: Path) -> list[dict]:
    p = workspace / "refine-logs/IDEA_DAG.json"
    if not p.exists():
        return []
    dag = json.loads(p.read_text(encoding="utf-8"))
    nodes = dag.get("idea_dag", {}).get("nodes", [])
    papers = {x["id"]: x for x in json.loads(
        (workspace / "literature/verified_papers.json").read_text(encoding="utf-8"))["papers"]}
    out = []
    for n in nodes:
        spans = n.get("evidence_spans") or []
        bad_span = 0
        for s in spans:
            ab = re.sub(r"\s+", " ", papers.get(s.get("paper_id"), {}).get("abstract", ""))
            if re.sub(r"\s+", " ", s.get("text", "")) not in ab:
                bad_span += 1
        text = n.get("proposal_text", "")
        nums = set(re.findall(r"\d+(?:\.\d+)?", text))
        src = " ".join(papers.get(s.get("paper_id"), {}).get("abstract", "") for s in spans)
        unsourced = sorted(nums - set(re.findall(r"\d+(?:\.\d+)?", src)))
        out.append({
            "id": n.get("id"), "title": n.get("idea_title"),
            "text": text, "spans": len(spans), "bad_spans": bad_span,
            "unsourced_numbers": unsourced,
            "score": (n.get("pre_screen") or {}).get("_composite", {}).get("score"),
            "evidence": spans,
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default=str(ROOT / "tests/fixtures/random_queries_seed44.json"))
    ap.add_argument("--base-url", default="http://127.0.0.1:18120/v1")
    ap.add_argument("--new-url", default="http://127.0.0.1:18130/v1")
    ap.add_argument("--ui", default="http://127.0.0.1:18121")
    ap.add_argument("--out", default=str(ROOT / "reports/experiments/appidea_ab.json"))
    ap.add_argument("--work", default=str(ROOT / "reports/ab_idea_runs"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    queries = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    if args.limit:
        queries = queries[: args.limit]
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, q in enumerate(queries, 1):
        row = {"i": i, "query": q, "status": "started"}
        started = time.time()
        try:
            ret = None
            last = None
            for attempt in range(3):
                try:
                    ret = post(args.ui + "/api/retrieve", {"query": q}, timeout=200)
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
                rows.append(row)
                continue
            base_ws = work / f"q{i:02d}" / "workspace"
            if base_ws.exists():
                shutil.rmtree(base_ws)
            build_workspace(q, ret["path"], base_ws)
            base = base_ws.parent / "base"
            new = base_ws.parent / "new"
            for d in (base, new):
                if d.exists():
                    shutil.rmtree(d)
                shutil.copytree(base_ws, d)
            row["base"] = idea_run(base, args.base_url)
            row["new"] = idea_run(new, args.new_url)
            for key, d in (("base", base), ("new", new)):
                row[key]["critic"] = critic(d).get("verdict")
                row[key]["nodes"] = load_nodes(d)
            row["status"] = "ok"
        except Exception as exc:  # noqa: BLE001
            row["status"] = "error"
            row["error"] = f"{type(exc).__name__}: {exc}"
        row["wall_s"] = round(time.time() - started, 1)
        rows.append(row)
        Path(args.out).write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
        b = row.get("base", {})
        n = row.get("new", {})
        print(f"[{i}/{len(queries)}] {row['status']} papers={row.get('papers')} "
              f"base={len(b.get('nodes', []))}/{b.get('critic')} "
              f"new={len(n.get('nodes', []))}/{n.get('critic')} {row['wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())