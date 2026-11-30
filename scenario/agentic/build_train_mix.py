#!/usr/bin/env python3
"""SFT mix: more public data (SciTLDR all-train, QASPER train, 1200 proposals)."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from mix_helpers import msg, openreview, proposals, scitldr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/agentic"
PUB = Path("/workspace/agentic_data")


def qasper_train(n: int) -> list[dict]:
    df = pd.read_parquet(PUB / "qasper/qasper/train/0000.parquet")
    out = []
    for _, row in df.iterrows():
        title, abstract = str(row.get("title", "")), str(row.get("abstract", ""))
        qas = row.get("qas") or {}
        questions = qas.get("question") if isinstance(qas, dict) else None
        answers = qas.get("answers") if isinstance(qas, dict) else None
        if questions is None or answers is None:
            continue
        for q, ans_list in zip(questions, answers):
            if ans_list is None or len(ans_list) == 0:
                continue
            a0 = ans_list if isinstance(ans_list, dict) else ans_list[0]
            ans_dict = a0.get("answer") if isinstance(a0, dict) else None
            if isinstance(ans_dict, dict):
                d0 = ans_dict
            elif ans_dict is not None and len(ans_dict) > 0:
                d0 = ans_dict[0]
            else:
                continue
            if not isinstance(d0, dict):
                continue
            free = d0.get("free_form_answer") or ""
            spans = d0.get("extractive_spans")
            if isinstance(free, str) and free.strip():
                ans = free.strip()
            elif spans is not None and len(spans) > 0:
                ans = " ".join(str(x) for x in spans)
            else:
                continue
            if len(ans) < 10 or "BIBREF" in ans:
                continue
            user = (f"Answer the question using only the provided title and abstract. "
                    f"If the abstract does not contain the answer, say 'not answerable'.\n\n"
                    f"Title: {title}\nAbstract: {abstract}\nQuestion: {q}")
            out.append(msg("You are a careful scientific reading assistant.", user, ans))
            if len(out) >= n:
                return out
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--scitldr", type=int, default=1992)
    ap.add_argument("--openreview", type=int, default=924)
    ap.add_argument("--proposals", type=int, default=1200)
    ap.add_argument("--qasper", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=43)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/Qwen3.5-0.8B"))
    synthetic = json.loads((OUT / "train_clean.json").read_text(encoding="utf-8"))
    parts = {
        "synthetic": synthetic,
        "scitldr": scitldr(args.scitldr),
        "openreview": openreview(args.openreview),
        "proposals": proposals(args.proposals),
        "qasper": qasper_train(args.qasper),
    }
    stats, mixed = {}, []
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