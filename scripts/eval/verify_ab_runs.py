#!/usr/bin/env python3
"""Score both sides of an idea A/B with the local learned verifier.

One process loads the frozen 0.8B base encoder + verifier head once, then scores
every proposal in every run.  This is the local decision-model comparison; no
external API is used.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.verifier.verifier_lib import Verifier  # noqa: E402


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def one(v: Verifier, run: Path) -> dict:
    dag = load(run / "refine-logs/IDEA_DAG.json")
    papers = load(run / "literature/verified_papers.json").get("papers", [])
    gaps = load(run / "literature/gaps.json").get("gaps", [])
    nodes = dag.get("idea_dag", {}).get("nodes", [])
    if not nodes:
        return {"n": 0, "top": None, "mean": None, "rows": []}
    rows = v.score(dag.get("problem_anchor", ""), papers, gaps, nodes)
    return {"n": len(rows), "top": rows[0]["overall"],
            "mean": round(sum(r["overall"] for r in rows) / len(rows), 3),
            "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(ROOT / "reports/ab_idea_runs"))
    ap.add_argument("--out", default=str(ROOT / "reports/experiments/appidea_ab_seed44_verifier.json"))
    ap.add_argument("--device", default="npu:0")
    args = ap.parse_args()
    v = Verifier(device=args.device)
    work = Path(args.work)
    out = []
    for q in sorted(work.glob("q*")):
        item = {"run": q.name}
        for side in ("base", "new"):
            d = q / side
            if not (d / "refine-logs/IDEA_DAG.json").exists():
                item[side] = {"n": 0, "top": None, "mean": None, "rows": []}
                continue
            item[side] = one(v, d)
        b, n = item["base"]["top"], item["new"]["top"]
        if b is None or n is None:
            item["winner"] = "not_comparable"
        elif n > b + 0.01:
            item["winner"] = "new"
        elif b > n + 0.01:
            item["winner"] = "base"
        else:
            item["winner"] = "tie"
        out.append(item)
        print(f"[{q.name}] base={b} new={n} -> {item['winner']}", flush=True)
    wins = sum(1 for x in out if x["winner"] == "new")
    losses = sum(1 for x in out if x["winner"] == "base")
    ties = sum(1 for x in out if x["winner"] == "tie")
    missing = sum(1 for x in out if x["winner"] == "not_comparable")
    Path(args.out).write_text(json.dumps({"rows": out, "new_wins": wins,
                                          "base_wins": losses, "ties": ties,
                                          "not_comparable": missing},
                                         ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"n": len(out), "new_wins": wins, "base_wins": losses,
                      "ties": ties, "not_comparable": missing, "out": args.out},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())