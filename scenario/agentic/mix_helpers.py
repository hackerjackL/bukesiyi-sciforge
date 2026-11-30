#!/usr/bin/env python3
"""Mix the synthetic agentic SFT set with public scientific datasets.

Sources (downloaded by the data agent under /workspace/agentic_data):
  - SciTLDR Abstract/train (abstract -> one-sentence TLDR)
  - OpenReview papers+reviews (abstract -> structured critical review)
  - arXiv research proposals (5 refs -> proposal)

All samples are token-length filtered to <= --max-len.  The output is a
multi-task SFT set; the synthetic tasks keep their strict JSON contract.
"""
from __future__ import annotations

import argparse
import ast
import json
import random
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/agentic"
PUB = Path("/workspace/agentic_data")


def msg(system: str, user: str, assistant: str) -> dict:
    return {"messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user},
                         {"role": "assistant", "content": assistant}]}


def scitldr(n: int) -> list[dict]:
    p = PUB / "scitldr/Abstract/train/0000.parquet"
    if not p.exists():
        return []
    df = pd.read_parquet(p).sample(n=min(n, 1992), random_state=42)
    out = []
    for _, r in df.iterrows():
        src = " ".join(str(x) for x in r["source"])
        tgt = " ".join(str(x) for x in r["target"])
        if not src or not tgt:
            continue
        user = ("Write a one-sentence TLDR summary of the following paper abstract. "
                "Be specific and do not add facts not present in the abstract.\n\n"
                f"Abstract:\n{src[:3000]}")
        out.append(msg("You are a precise scientific summarizer. Output one sentence.",
                       user, tgt[:600]))
    return out


def openreview(n: int) -> list[dict]:
    files = sorted((PUB / "openreview_papers_reviews/data").glob("train-*.parquet"))
    if not files:
        return []
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.sample(n=min(n, len(df)), random_state=42)
    out = []
    for _, r in df.iterrows():
        title, abstract = str(r.get("paper_title", "")), str(r.get("paper_abstract", ""))
        if len(title) < 10 or len(abstract) < 200:
            continue
        try:
            sr = ast.literal_eval(str(r.get("structured_review", "{}")))
        except Exception:
            sr = {}
        if not isinstance(sr, dict):
            sr = {}
        summary = str(sr.get("idea_summary") or sr.get("review_body") or "")
        body = str(sr.get("idea_only_review_body") or sr.get("review_body") or "")
        rating = sr.get("idea_max_rating_guess") or sr.get("idea_only_review_rating_guess")
        if len(summary) < 100:
            continue
        obj = {"summary": summary[:800],
               "critical_review": body[:1200] if body else summary[:1200],
               "rating": rating}
        user = ("Read the paper title and abstract, then write a structured critical review. "
                "Output strict JSON with keys summary, critical_review, rating. "
                "Do not invent results not present in the abstract.\n\n"
                f"Title: {title}\nAbstract: {abstract[:3000]}")
        out.append(msg("You are a rigorous but constructive peer reviewer. Output strict JSON.",
                       user, json.dumps(obj, ensure_ascii=False)))
    return out


def proposals(n: int) -> list[dict]:
    p = PUB / "arxiv_research_proposals/train_cot.jsonl"
    if not p.exists():
        return []
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if len(out) >= n:
                break
            try:
                d = json.loads(line)
            except Exception:
                continue
            refs = d.get("refs") or []
            target = d.get("target_proposal") or ""
            if len(refs) < 3 or len(target) < 300:
                continue
            refs = refs[:5]
            items = "\n\n".join(
                f"[{i}] {x.get('title','')} ({str(x.get('published',''))[:4]})\n"
                f"Abstract: {str(x.get('abstract',''))[:450]}"
                for i, x in enumerate(refs, 1))
            user = ("Based only on the following reference papers, propose a novel research "
                    "direction. State the problem, the gap, the proposed method, and a minimal "
                    "validation plan. Do not claim results that are not in the references.\n\n"
                    + items)
            out.append(msg("You are a scientific idea generator grounded in the provided references.",
                           user, target[:1600]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--scitldr", type=int, default=1200)
    ap.add_argument("--openreview", type=int, default=1000)
    ap.add_argument("--proposals", type=int, default=800)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/Qwen3.5-0.8B"),
                                        trust_remote_code=True)
    synthetic = json.loads((OUT / "train_clean.json").read_text(encoding="utf-8"))
    parts = {
        "synthetic": synthetic,
        "scitldr": scitldr(args.scitldr),
        "openreview": openreview(args.openreview),
        "proposals": proposals(args.proposals),
    }
    stats = {}
    mixed = []
    for name, items in parts.items():
        kept = 0
        for s in items:
            text = tok.apply_chat_template(s["messages"], tokenize=False,
                                           add_generation_prompt=False)
            if len(tok(text)["input_ids"]) <= args.max_len:
                mixed.append(s)
                kept += 1
        stats[name] = {"raw": len(items), "kept": kept}

    rng = random.Random(args.seed)
    rng.shuffle(mixed)
    n_val = max(50, int(len(mixed) * 0.05))
    val, train = mixed[:n_val], mixed[n_val:]
    (OUT / "train_mix.json").write_text(json.dumps(train, ensure_ascii=False, indent=1))
    (OUT / "val_mix.json").write_text(json.dumps(val, ensure_ascii=False, indent=1))
    stats.update({"total": len(mixed), "train": len(train), "val": len(val),
                  "max_len": args.max_len})
    (OUT / "mix_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())