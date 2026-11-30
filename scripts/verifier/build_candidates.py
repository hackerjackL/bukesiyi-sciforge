#!/usr/bin/env python3
"""Build candidate ideas for the decision/verifier model.

For each paper group (597 train + 25 held-out), run the deterministic SciForge
idea pipeline and collect its 12 candidates.  This is CPU-only; no model is
called here.  The output is later scored by the reference generator and encoded by SFT.

Usage:
    python3 scripts/verifier/build_candidates.py [--limit N] [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / ".agents/skills/_sciforge_common/sciforge.py"
OUT = ROOT / "data/verifier"
DIRECTION = ("Advance the research direction represented by these papers. "
             "State a problem, a gap, a falsifiable hypothesis, and a minimal test.")


def load_groups():
    groups = []
    for line in (ROOT / "data/agentic/raw/train_groups.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            groups.append({"split": "train", "group_id": f"train-{d['group_id']}",
                           "papers": d["papers"]})
    bench = json.loads((ROOT / "data/agentic/benchmark_groups.json").read_text(
        encoding="utf-8"))
    for i, d in enumerate(bench):
        groups.append({"split": "test", "group_id": f"test-{i}",
                       "papers": d["papers"]})
    return groups


def run_one(group):
    gid = group["group_id"]
    out = Path(tempfile.mkdtemp(prefix=f"sfv_{gid}_"))
    papers = []
    for i, p in enumerate(group["papers"]):
        papers.append({"id": f"P{i+1}", "title": p.get("title", ""),
                       "abstract": p.get("abstract", ""),
                       "year": p.get("year"), "url": p.get("url", "")})
    papers_path = out / "papers.json"
    papers_path.write_text(json.dumps({"papers": papers}, ensure_ascii=False),
                           encoding="utf-8")
    cmd = [sys.executable, "-I", str(ENGINE), "pipeline",
           "--papers", str(papers_path), "--out", str(out),
           "--direction", DIRECTION, "--dry-run"]
    try:
        subprocess.run(cmd, cwd=ROOT, check=True, timeout=180,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        dag = json.loads((out / "refine-logs/IDEA_DAG.json").read_text(encoding="utf-8"))
        gaps_doc = json.loads((out / "literature/gaps.json").read_text(encoding="utf-8"))
        gaps = {g["gap_id"]: g for g in gaps_doc.get("gaps", [])}
        nodes = dag["idea_dag"]["nodes"]
        recs = []
        for n in nodes:
            gap = gaps.get(n.get("gap_anchor"), {})
            text = (
                f"Problem: {dag.get('problem_anchor','')}\n"
                f"Gap {n.get('gap_anchor')}: {gap.get('statement','')}\n"
                f"Gap evidence: {gap.get('evidence',[])}; confidence: {gap.get('confidence','')}\n"
                f"Candidate: {n.get('idea_title','')}\n"
                f"Sketch: {n.get('idea_sketch','')}\n"
                f"Perspective: {n.get('perspective','')}\n"
                f"Pre-screen: {json.dumps(n.get('pre_screen',{}), ensure_ascii=False)}\n"
                f"Fidelity: {json.dumps(n.get('fidelity_scores',{}), ensure_ascii=False)}\n"
            )
            recs.append({
                "id": n["id"], "text": text,
                "title": n.get("idea_title", ""),
                "gap_anchor": n.get("gap_anchor"),
                "pre_screen": n.get("pre_screen", {}),
                "fidelity": n.get("fidelity_scores", {}),
                "engineering_grounding": n.get("engineering_grounding", {}),
            })
        return {"split": group["split"], "group_id": gid,
                "problem_anchor": dag.get("problem_anchor", ""),
                "papers": papers, "gaps": list(gaps.values()),
                "candidates": recs, "source": str(out)}
    except Exception as e:  # noqa: BLE001
        return {"split": group["split"], "group_id": gid, "error": str(e)[:500]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--output", default=str(OUT / "candidates.jsonl"))
    ap.add_argument("--max-train", type=int, default=0,
                    help="cap training groups; held-out groups are always included")
    args = ap.parse_args()
    groups = load_groups()
    if args.max_train:
        train = [g for g in groups if g["split"] == "train"][: args.max_train]
        test = [g for g in groups if g["split"] == "test"]
        groups = train + test
    if args.limit:
        groups = groups[: args.limit]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(run_one, groups), 1):
            rows.append(r)
            if i % 25 == 0 or i == len(groups):
                ok = sum(1 for x in rows if "error" not in x)
                print(f"[{i}/{len(groups)}] ok={ok} errors={i-ok}", flush=True)
    Path(args.output).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8")
    ok = sum(1 for x in rows if "error" not in x)
    print(f"wrote {args.output}: groups={len(rows)} ok={ok} errors={len(rows)-ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())