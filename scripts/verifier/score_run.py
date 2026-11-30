#!/usr/bin/env python3
"""Score a completed SciForge run and write refine-logs/DECISION.json.

This is the runtime path used by SciForge-OSS.  It loads the frozen base
Qwen3.5-0.8B encoder and the trained verifier head, scores every candidate, and records both the
verifier ranking and the deterministic mechanical baseline.  No scores are
invented: if the model/head cannot load, the command exits non-zero and the UI
shows "verifier unavailable".

Usage:
    python3 scripts/verifier/score_run.py --run-dir frontend/demo/out
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.verifier.verifier_lib import Verifier, mechanical_score  # noqa: E402


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--output", default="")
    args = ap.parse_args()
    run = Path(args.run_dir)
    dag = load(run / "refine-logs/IDEA_DAG.json")
    papers = load(run / "literature/verified_papers.json").get("papers", [])
    gaps = load(run / "literature/gaps.json").get("gaps", [])
    nodes = dag.get("idea_dag", {}).get("nodes", [])
    if not nodes:
        raise SystemExit("no candidates in IDEA_DAG.json")

    try:
        verifier = Verifier(device=args.device)
        ranked = verifier.score(dag.get("problem_anchor", ""), papers, gaps, nodes)
    except Exception as e:  # noqa: BLE001
        print(f"verifier unavailable: {type(e).__name__}: {e}", file=sys.stderr)
        return 2

    # Deterministic prior-art collision: nearest supplied paper by TF-IDF.
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        ptexts = [f"{p.get('title','')} {p.get('abstract','')}" for p in papers]
        ctexts = [f"{n.get('idea_title','')} {n.get('idea_sketch','')}" for n in nodes]
        vec = TfidfVectorizer(max_features=20000, stop_words='english')
        X = vec.fit_transform(ptexts + ctexts)
        sim = cosine_similarity(X[len(ptexts):], X[:len(ptexts)])
        for i, r in enumerate(ranked):
            j = int(sim[i].argmax())
            r["prior_art"] = {
                "paper_id": papers[j].get("id"),
                "title": papers[j].get("title", ""),
                "similarity": round(float(sim[i][j]), 3),
                "novelty_gap": round(1.0 - float(sim[i][j]), 3),
            }
    except Exception as e:  # noqa: BLE001
        print(f"prior-art check unavailable: {type(e).__name__}: {e}", file=sys.stderr)

    mech = sorted(nodes, key=mechanical_score, reverse=True)
    mech_top = {n["id"]: i + 1 for i, n in enumerate(mech)}
    by_id = {n["id"]: n for n in nodes}
    for r in ranked:
        r["mechanical_rank"] = mech_top.get(r["id"])
        r["mechanical_score"] = round(mechanical_score(by_id[r["id"]]), 3)
    metrics_path = ROOT / "reports/experiments/verifier_heldout_metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else None
    out = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "encoder": "models/Qwen3.5-0.8B (frozen base encoder)",
        "head": "data/verifier/verifier.pt",
        "fields": ["grounded", "novelty", "feasibility", "testability", "overall"],
        "candidates": ranked,
        "selected": [r["id"] for r in ranked[:3]],
        "mechanical_selected": [n["id"] for n in mech[:3]],
        "heldout_metrics": metrics,
        "note": ("Verifier scores are produced by a learned head on frozen base-encoder hidden "
                 "states. The mechanical baseline is the deterministic 6-axis + "
                 "fidelity score. Both are shown; neither is human gold."),
    }
    path = Path(args.output) if args.output else run / "refine-logs/DECISION.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # A single recommended proposal, in the direction's language. The learned
    # verifier ranks the existing pool; it does not generate new ideas.
    language = dag.get("language") or "en"
    top = ranked[0]
    node = by_id[top["id"]]
    loc = node.get("localized") or {}

    def field(name):
        return loc.get(name) or node.get(name) or ""

    zh = language == "zh"
    lines = [
        ("# 推荐方案" if zh else "# Recommended proposal"),
        "",
        f"**{'研究命题' if zh else 'Problem anchor'}:** {dag.get('problem_anchor', '')}",
        "",
        f"**{('候选' if zh else 'Candidate')}:** {top['id']} · {field('idea_title')}",
        "",
        f"**{'验证器综合分' if zh else 'Verifier overall'}:** {top['overall']:.3f} "
        f"({('第' if zh else 'rank ')}{top['rank']}{('名' if zh else '')}) · "
        f"{('机械排名' if zh else 'mechanical rank')} {top.get('mechanical_rank')}",
        "",
        *([f"- {('模型提案' if zh else 'Model proposal')}: {field('proposal_text')}"]
          if field('proposal_text') else [
            f"- {('洞察' if zh else 'Insight')}: {field('insight')}",
            f"- {('可证伪断言' if zh else 'Falsifiable claim')}: {field('falsifiable_claim')}",
            f"- {('机制' if zh else 'Mechanism')}: {field('mechanism')}",
            f"- {('最小实验' if zh else 'Minimal experiment')}: {field('minimal_experiment')}",
            f"- {('预期信号' if zh else 'Expected signal')}: {field('expected_signal')}",
            f"- {('边界' if zh else 'Boundary')}: {field('boundary')}",
          ]),
        "",
        f"**{'证据原文' if zh else 'Verbatim evidence'}:**",
        "",
    ]
    for span in node.get("evidence_spans", []):
        doi = f" — DOI {span['doi']}" if span.get("doi") else ""
        lines.append(f"- {span.get('role')} [{span.get('paper_id')}] "
                     f"“{span.get('text')}”{doi}")
    if top.get("prior_art"):
        pa = top["prior_art"]
        lines += ["", f"**{'最近先例' if zh else 'Nearest prior art'}:** "
                      f"{pa.get('paper_id')} · {pa.get('title')} · "
                      f"{('相似度' if zh else 'similarity')} {pa.get('similarity')}"]
    lines += [
        "",
        ("> 该推荐由学习到的验证器在已有候选池内排序产生，不是人工 gold，也不是新颖性证明。"
         if zh else
         "> This recommendation is a learned-verifier ranking over the existing pool; "
         "it is not human gold and not a novelty proof."),
        "",
    ]
    rec_path = path.parent / "RECOMMENDATION.md"
    rec_path.write_text("\n".join(lines), encoding="utf-8")
    try:
        out["recommendation"] = str(rec_path.relative_to(run))
    except ValueError:
        out["recommendation"] = str(rec_path)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"selected": out["selected"],
                      "mechanical_selected": out["mechanical_selected"],
                      "top": ranked[0]}, ensure_ascii=False))
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())