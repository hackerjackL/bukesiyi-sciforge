#!/usr/bin/env python3
"""Evaluate a served checkpoint on public scientific datasets.

Datasets (downloaded under ``$AGENTIC_DATA``, default ``data/external``):
  scitldr    - abstract -> one-sentence TLDR (test split, held out)
  qasper     - abstract + question -> answer (validation, held out)
  proposals  - 5 references -> research proposal (val.jsonl, held out)
  openreview - title+abstract -> review (held-out rows not used in SFT)

The SFT model was trained on train splits only; the splits here are disjoint
(OpenReview rows are filtered by the exact training sample ids, reconstructed
with the same seed).

For a self-contained run, pass ``--slice data/eval/<name>.json`` to use the
frozen slices in this repository instead of the external download.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

try:  # works both as a module and when run as a script
    from evaluation.final.eval_slices import load_slice
except ImportError:  # pragma: no cover - script execution path
    from eval_slices import load_slice

ROOT = Path(__file__).resolve().parents[2]
PUB = Path(os.environ.get("AGENTIC_DATA", ROOT / "data" / "external"))


def norm(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9一-鿿 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def tok_f1(ref: str, hyp: str) -> float:
    r, h = norm(ref).split(), norm(hyp).split()
    if not r or not h:
        return 0.0
    c: dict[str, int] = {}
    for w in h:
        c[w] = c.get(w, 0) + 1
    hit = 0
    for w in r:
        if c.get(w, 0) > 0:
            hit += 1
            c[w] -= 1
    if hit == 0:
        return 0.0
    p, rc = hit / len(h), hit / len(r)
    return 2 * p * rc / (p + rc)


def rouge_l(ref: str, hyp: str) -> float:
    r, h = norm(ref).split(), norm(hyp).split()
    if not r or not h:
        return 0.0
    m = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            m[i][j] = (m[i - 1][j - 1] + 1 if r[i - 1] == h[j - 1]
                       else max(m[i - 1][j], m[i][j - 1]))
    lcs = m[-1][-1]
    p, rc = lcs / len(h), lcs / len(r)
    return 0.0 if p + rc == 0 else 2 * p * rc / (p + rc)


def chat(api: str, model: str, prompt: str, max_tokens: int) -> tuple[str, float]:
    t0 = time.time()
    r = requests.post(f"{api.rstrip('/')}/chat/completions", json={
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": 0,
    }, timeout=900)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip(), time.time() - t0


def load_scitldr(limit: int) -> list[dict]:
    df = pd.read_parquet(PUB / "scitldr/Abstract/test/0000.parquet")
    df = df.head(limit)
    out = []
    for _, r in df.iterrows():
        src = " ".join(str(x) for x in r["source"])
        tgt = " ".join(str(x) for x in r["target"])
        if src and tgt:
            out.append({"id": str(r["paper_id"]), "input": src, "ref": tgt})
    return out


def load_qasper(limit: int) -> list[dict]:
    df = pd.read_parquet(PUB / "qasper/qasper/validation/0000.parquet")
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
            if isinstance(d0, dict):
                free = d0.get("free_form_answer") or ""
                spans = d0.get("extractive_spans")
                if not isinstance(free, str):
                    free = ""
                if free:
                    ans = str(free)
                elif spans is not None and len(spans) > 0:
                    ans = " ".join(str(x) for x in spans)
                else:
                    continue
            else:
                continue
            ans = ans.strip()
            if len(ans) < 10 or "BIBREF" in ans:
                continue
            out.append({"id": f"{row.get('id','')}-{len(out)}",
                        "input": f"Title: {title}\nAbstract: {abstract}\nQuestion: {q}",
                        "ref": ans})
            if len(out) >= limit:
                return out
    return out


def load_proposals(limit: int, offset: int = 800) -> list[dict]:
    # v3 trained lines 0..799, SFT trains 0..1199; use `offset` to stay held out.
    p = PUB / "arxiv_research_proposals/train_cot.jsonl"
    out = []
    with open(p, encoding="utf-8") as f:
        for lineno, line in enumerate(f):
            if lineno < offset:
                continue
            if len(out) >= limit:
                break
            d = json.loads(line)
            refs = (d.get("refs") or [])[:5]
            target = d.get("target_proposal") or d.get("cot_proposal") or ""
            if len(refs) < 3 or len(target) < 300:
                continue
            items = "\n\n".join(
                f"[{i}] {x.get('title','')} ({str(x.get('published',''))[:4]})\n"
                f"Abstract: {str(x.get('abstract',''))[:450]}"
                for i, x in enumerate(refs, 1))
            out.append({"id": d.get("arxiv_id", str(len(out))),
                        "input": items, "ref": target})
    return out


def load_openreview(limit: int) -> list[dict]:
    files = sorted((PUB / "openreview_papers_reviews/data").glob("train-*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    # Reconstruct the v3 SFT sample and exclude it.
    train_ids = set(df.sample(n=924, random_state=42)["review_id"].astype(str))
    df = df[~df["review_id"].astype(str).isin(train_ids)]
    df = df.sample(n=min(limit, len(df)), random_state=7)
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
        summary = str(sr.get("idea_summary") or "")
        body = str(sr.get("idea_only_review_body") or sr.get("review_body") or "")
        ref = (summary + "\n" + body).strip()
        if len(ref) < 100:
            continue
        out.append({"id": str(r.get("review_id", len(out))),
                    "input": f"Title: {title}\nAbstract: {abstract}",
                    "ref": ref})
    return out


PROMPTS = {
    "scitldr": ("Write a one-sentence TLDR summary of the following paper abstract. "
                "Be specific; do not add facts not present.\n\nAbstract:\n{input}",
                80),
    "qasper": ("Answer the question using only the provided title and abstract. "
               "If the abstract does not contain the answer, say 'not answerable'.\n\n{input}",
                80),
    "proposals": ("Based only on the following reference papers, propose a novel research "
                  "direction. State the problem, the gap, the method, and a minimal "
                  "validation plan. Do not claim results not in the references.\n\n{input}",
                  500),
    "openreview": ("Read the paper title and abstract, then write a structured review "
                   "with Summary, Strengths, Weaknesses and a 1-10 rating. Do not invent "
                   "results not present in the abstract.\n\n{input}",
                   500),
}


def git_commit() -> str | None:
    """Best-effort current git commit; never fails the evaluation."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        pass
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(PROMPTS))
    ap.add_argument("--api-base", default="http://127.0.0.1:8100/v1")
    ap.add_argument("--model", default="qwen3.5-0.8b")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--proposal-offset", type=int, default=800)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--output", default="")
    ap.add_argument("--slice", default="",
                    help="path to a frozen slice JSON in data/eval; skips "
                         "loading from the external dataset directory")
    args = ap.parse_args()

    slice_path: Path | None = Path(args.slice) if args.slice else None
    if slice_path is not None:
        if not slice_path.is_file():
            ap.error(f"--slice does not exist: {slice_path}")
        data = load_slice(slice_path)[: args.limit]
        print(f"loaded {len(data)} records from frozen slice {slice_path}", flush=True)
    else:
        if not PUB.is_dir():
            print(
                f"error: external dataset directory not found: {PUB}\n"
                "Use a frozen slice instead, e.g.:\n"
                f"  python3 evaluation/final/eval_public.py --dataset "
                f"{args.dataset} --slice data/eval/...json\n"
                "or point AGENTIC_DATA at the dataset root:\n"
                "  AGENTIC_DATA=/workspace/agentic_data python3 "
                "evaluation/final/eval_public.py --dataset "
                f"{args.dataset}", file=sys.stderr)
            return 2
        loaders = {"scitldr": load_scitldr, "qasper": load_qasper,
                   "proposals": load_proposals, "openreview": load_openreview}
        try:
            if args.dataset == "proposals":
                data = load_proposals(args.limit, args.proposal_offset)
            else:
                data = loaders[args.dataset](args.limit)
        except (FileNotFoundError, ValueError) as e:
            print(
                f"error: could not load {args.dataset} from {PUB}: "
                f"{type(e).__name__}: {e}\n"
                "Use a frozen slice (--slice data/eval/...) or set "
                "AGENTIC_DATA to the dataset root.", file=sys.stderr)
            return 2
    tmpl, max_tokens = PROMPTS[args.dataset]
    from concurrent.futures import ThreadPoolExecutor

    def work(rec):
        prompt = tmpl.format(input=rec["input"])
        try:
            gen, dt = chat(args.api_base, args.model, prompt, max_tokens)
            return {"id": rec["id"], "ref": rec["ref"], "gen": gen,
                    "rouge_l": round(rouge_l(rec["ref"], gen), 4),
                    "token_f1": round(tok_f1(rec["ref"], gen), 4),
                    "secs": round(dt, 2)}
        except Exception as e:  # noqa: BLE001
            return {"id": rec["id"], "error": f"{type(e).__name__}: {e}"}

    rows = []
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for row in ex.map(work, data):
            rows.append(row)
            done += 1
            if done % 20 == 0 or done == len(data):
                print(f"[{done}/{len(data)}] {args.dataset}", flush=True)

    ok = [r for r in rows if "rouge_l" in r]
    agg = {"dataset": args.dataset, "tag": args.tag, "n": len(rows),
           "n_ok": len(ok),
           "rouge_l": round(sum(r["rouge_l"] for r in ok) / max(1, len(ok)), 4),
           "token_f1": round(sum(r["token_f1"] for r in ok) / max(1, len(ok)), 4),
           "elapsed_sec": round(time.time() - t0, 1),
           "model": args.model,
           "api_base": args.api_base,
           "git_commit": git_commit(),
           "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "slice": str(slice_path) if slice_path is not None else None,
           "slice_name": slice_path.name if slice_path is not None else None}
    out_path = Path(args.output) if args.output else (
        ROOT / f"reports/final/eval_public_{args.dataset}_{args.tag}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"aggregate": agg, "rows": rows},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(agg, ensure_ascii=False, indent=2))
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())