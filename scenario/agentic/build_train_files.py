#!/usr/bin/env python3
"""Turn raw paper-group records into length-checked SFT/validation files."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/agentic"
SYSTEM = (
    "你是运行在昇腾 NPU 上的离线科研信息助手。只依据用户给出的论文摘要作答，"
    "禁止编造摘要中没有的数字、机构、结论或引用。摘要未提及的内容写“材料未提及”。"
    "你不负责判断研究是否真正新颖，只做有依据的结构化整理、缺口归纳和候选假设。"
    "输出严格 JSON，不要 markdown，不要解释。"
)


def to_msg(prompt: str, obj: dict) -> dict:
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)},
    ]}


def build(rec: dict) -> list[dict]:
    p = rec.get("prompts") or {}
    return [to_msg(p["survey"], rec["survey"]),
            to_msg(p["gaps"], rec["gaps"]),
            to_msg(p["ideas"], rec["ideas"]),
            to_msg(p["critic"], rec["critic"])]


def multi(rec: dict) -> dict:
    p = rec["prompts"]
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": p["survey"]},
        {"role": "assistant", "content": json.dumps(rec["survey"], ensure_ascii=False)},
        {"role": "user", "content": p["gaps"]},
        {"role": "assistant", "content": json.dumps(rec["gaps"], ensure_ascii=False)},
        {"role": "user", "content": p["ideas"]},
        {"role": "assistant", "content": json.dumps(rec["ideas"], ensure_ascii=False)},
        {"role": "user", "content": p["critic"]},
        {"role": "assistant", "content": json.dumps(rec["critic"], ensure_ascii=False)},
    ]}


def length(tok, sample: dict) -> int:
    text = tok.apply_chat_template(sample["messages"], tokenize=False,
                                   add_generation_prompt=False)
    return len(tok(text)["input_ids"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(OUT / "raw/train_groups.jsonl"))
    ap.add_argument("--max-len", type=int, default=2560)
    ap.add_argument("--val-groups", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/Qwen3.5-0.8B"),
                                        trust_remote_code=True)
    recs = [json.loads(line) for line in Path(args.raw).read_text().splitlines()
            if line.strip()]
    recs.sort(key=lambda r: r["group_id"])
    ids = [r["group_id"] for r in recs]
    rng = random.Random(args.seed)
    val_ids = set(rng.sample(ids, min(args.val_groups, max(1, len(ids) // 10))))

    train, val, multi_train, multi_val = [], [], [], []
    dropped = {"train": 0, "val": 0, "multi": 0}
    lengths = {"train": [], "val": [], "multi": []}
    for r in recs:
        split = "val" if r["group_id"] in val_ids else "train"
        for s in build(r):
            n = length(tok, s)
            if n > args.max_len:
                dropped[split] += 1
                continue
            lengths[split].append(n)
            (val if split == "val" else train).append(s)
        m = multi(r)
        mn = length(tok, m)
        if mn <= 8192:
            lengths["multi"].append(mn)
            (multi_val if split == "val" else multi_train).append(m)
        else:
            dropped["multi"] += 1

    (OUT / "train_clean.json").write_text(json.dumps(train, ensure_ascii=False, indent=1))
    (OUT / "val_clean.json").write_text(json.dumps(val, ensure_ascii=False, indent=1))
    (OUT / "train_multi_clean.json").write_text(json.dumps(multi_train, ensure_ascii=False, indent=1))
    (OUT / "val_multi_clean.json").write_text(json.dumps(multi_val, ensure_ascii=False, indent=1))

    stats = {"records": len(recs), "train_groups": len(ids) - len(val_ids),
             "val_groups": len(val_ids), "train_samples": len(train),
             "val_samples": len(val), "multi_train": len(multi_train),
             "multi_val": len(multi_val), "dropped": dropped,
             "lengths": {k: {"min": min(v), "median": sorted(v)[len(v)//2],
                             "max": max(v)} if v else None
                         for k, v in lengths.items()}}
    (OUT / "train_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())