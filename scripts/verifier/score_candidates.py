#!/usr/bin/env python3
"""Score SciForge candidates with the reference generator.

The reference generator sees the same papers/gap and 4 candidates at a time, and returns
1-5 scores for groundedness, novelty, feasibility, testability and overall.
These are real reference scores, not a synthetic label; raw responses are kept.

Usage:
    python3 scripts/verifier/score_candidates.py --workers 4 [--limit N]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scenario/agentic"))
from gen_agentic_data import ReferenceGenerator  # noqa: E402

IN = ROOT / "data/verifier/candidates.jsonl"
OUT = ROOT / "data/verifier/reference_scores_parsed.jsonl"
RAW = ROOT / "data/verifier/reference_scores.jsonl.gz"

SYSTEM = (
    "You are a strict scientific reviewer. Score candidate research ideas only "
    "against the supplied paper abstracts. Do not reward buzzwords. A grounded "
    "idea must be supported by the abstracts; a novel idea must differ from them; "
    "a feasible idea must be runnable by a small team; a testable idea must state "
    "a falsifiable prediction. Output strict JSON only."
)

SCHEMA = """{"scores":[{"id":"IDEA-001","grounded":1-5,"novelty":1-5,"feasibility":1-5,"testability":1-5,"overall":1-5,"reason":"one short sentence"}]}"""


def prompt_for(group, batch):
    papers = "\n".join(
        f"[P{i+1}] {p.get('title','')}\n{str(p.get('abstract',''))[:700]}"
        for i, p in enumerate(group["papers"]))
    gaps = "\n".join(
        f"{g.get('gap_id')}: {g.get('statement','')}" for g in group["gaps"][:6])
    cands = "\n\n".join(
        f"### {c['id']}\n{c['text'][:1800]}" for c in batch)
    return (
        f"Problem anchor: {group.get('problem_anchor','')}\n\n"
        f"Papers:\n{papers}\n\nGaps:\n{gaps}\n\n"
        f"Candidates to score:\n{cands}\n\n"
        f"Score every candidate 1-5 on grounded, novelty, feasibility, testability, "
        f"overall. Be conservative: 5 means a strong, evidence-backed, runnable, "
        f"falsifiable idea; 1 means unsupported or untestable. Return exactly:\n{SCHEMA}"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--model", default=os.environ.get("AGENTIC_GENERATOR_MODEL", ""),
                    help="generator model id (default: $AGENTIC_GENERATOR_MODEL)")
    ap.add_argument("--provider", default=os.environ.get("AGENTIC_GENERATOR_PROVIDER", ""),
                    help="provider account in the generator config "
                         "(default: $AGENTIC_GENERATOR_PROVIDER)")
    ap.add_argument("--config", default=os.environ.get("AGENTIC_GENERATOR_CONFIG", ""),
                    help="path to the provider-account config "
                         "(default: $AGENTIC_GENERATOR_CONFIG)")
    ap.add_argument("--input", default=str(IN))
    ap.add_argument("--output", default=str(OUT))
    ap.add_argument("--raw", default=str(RAW))
    args = ap.parse_args()
    out_path = Path(args.output)
    raw_path = Path(args.raw)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    groups = [json.loads(x) for x in Path(args.input).read_text(encoding="utf-8").splitlines() if x.strip()]
    groups = [g for g in groups if g.get("candidates")]
    if args.limit:
        groups = groups[: args.limit]
    gen = ReferenceGenerator(args.model, provider=args.provider,
                            config_path=args.config, timeout=240)
    lock = threading.Lock()
    raw_rows, score_rows = [], []

    def work(group):
        batch = []
        local_raw, local_scores = [], []
        for i in range(0, len(group["candidates"]), args.batch):
            batch = group["candidates"][i:i + args.batch]
            p = prompt_for(group, batch)
            try:
                resp = gen.chat_json(p, max_tokens=1200, retries=2)
                local_raw.append({"group_id": group["group_id"], "prompt": p,
                                  "response": resp})
                by_id = {str(x.get("id")): x for x in resp.get("scores", [])
                         if isinstance(x, dict)}
                for c in batch:
                    s = by_id.get(c["id"], {})
                    local_scores.append({
                        "split": group["split"], "group_id": group["group_id"],
                        "id": c["id"],
                        "grounded": s.get("grounded"),
                        "novelty": s.get("novelty"),
                        "feasibility": s.get("feasibility"),
                        "testability": s.get("testability"),
                        "overall": s.get("overall"),
                        "reason": s.get("reason", ""),
                    })
            except Exception as e:  # noqa: BLE001
                for c in batch:
                    local_scores.append({
                        "split": group["split"], "group_id": group["group_id"],
                        "id": c["id"], "error": str(e)[:300],
                    })
        return local_raw, local_scores

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (r, s) in enumerate(ex.map(work, groups), 1):
            raw_rows.extend(r)
            score_rows.extend(s)
            if i % 50 == 0 or i == len(groups):
                ok = sum(1 for x in score_rows if "error" not in x)
                print(f"[{i}/{len(groups)}] scored={ok}/{len(score_rows)}", flush=True)
    out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in score_rows) + "\n",
                   encoding="utf-8")
    raw_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in raw_rows) + "\n",
                   encoding="utf-8")
    ok = sum(1 for x in score_rows if "error" not in x)
    print(f"wrote {args.output}: {ok}/{len(score_rows)} scored; raw={args.raw}; "
          f"generator_calls={gen.calls}")
    return 0 if ok >= len(score_rows) * 0.95 else 1


if __name__ == "__main__":
    raise SystemExit(main())