#!/usr/bin/env python3
"""Build app-format bilingual idea SFT data from the paper-group corpus.

The SciForge idea stage uses two prompts:
  A. full abstracts -> 1-3 `IDEA / PROPOSAL / CITE` blocks (fallback path)
  B. two verbatim spans -> a 3-sentence proposal (match path)

This script regenerates both tasks with the reference generator, in English and
Chinese, using the exact prompts from `scripts/model_ideas.py`.  The output is a
messages-format JSON that MindSpeed-MM can train on, plus a JSONL audit trail.

No response is trusted blindly: citations must point at two distinct supplied
papers, the proposal must be long enough, and numbers are rejected unless they
occur in the abstracts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scenario/agentic"))
from gen_agentic_data import load_reference_cfg  # noqa: E402

RAW = ROOT / "data/agentic/raw/train_groups.jsonl"
OUT = ROOT / "data/agentic/app_ideas"
GENERATOR_MODEL = os.environ.get("AGENTIC_GENERATOR_MODEL", "")

SYS_EN = ("You are a careful scientist. Use only the supplied evidence spans. "
          "Never invent numbers or citations. Answer concisely.")
SYS_ZH = SYS_EN + " 用中文回答。"

OVERCLAIM = re.compile(
    r"(?i)\b(state[- ]of[- ]the[- ]art|sota|breakthrough|revolutionary|"
    r"significantly outperform|first ever|novel paradigm)\b")

CITE_RE = re.compile(r"(?is)CITE\s*(\d+)\s*:\s*(.+?)(?=\n\s*IDEA\s*\d+\s*:|\Z)")
IDEA_RE = re.compile(r"(?is)IDEA\s*(\d+)\s*:\s*(.*?)(?=\n\s*PROPOSAL\s*\d+\s*:|\Z)")
PROP_RE = re.compile(r"(?is)PROPOSAL\s*(\d+)\s*:\s*(.*?)(?=\n\s*CITE\s*\d+\s*:|\Z)")


def abstract_prompt(papers, language: str) -> str:
    items = list(papers)
    n_ideas = 1 if len(items) <= 2 else (2 if len(items) == 3 else 3)
    instruction = "Answer in Chinese." if language == "zh" else "Answer in English."
    ask = (
        f"Write {n_ideas} research idea(s). For each idea write:\n"
        "IDEA N: short title\n"
        "PROPOSAL N: 2-3 sentences with an idea, a falsifiable prediction, "
        "and a minimal experiment.\n"
        "CITE N: [P#], [P#] (cite two different papers)\n"
    )
    ctx = "\n\n".join(f"[P{p['_id']}] {p['title']}\n{p['abstract'][:1200]}" for p in items)
    return (
        "You are a scientist. Read the abstracts. " + ask +
        "Do not summarize or describe the papers. Write a new falsifiable hypothesis "
        "and a minimal experiment, not a dataset/method summary. "
        "Use only the abstracts. Do not invent numbers. No other text. " + instruction +
        "\n\n" + ctx
    )


def parse_abstract(raw: str, n_papers: int, source_text: str) -> list[dict]:
    ideas = {}
    for m in IDEA_RE.finditer(raw):
        idx = int(m.group(1))
        ideas.setdefault(idx, {})["title"] = " ".join(m.group(2).split())
    for m in PROP_RE.finditer(raw):
        idx = int(m.group(1))
        ideas.setdefault(idx, {})["proposal"] = " ".join(m.group(2).split())
    for m in CITE_RE.finditer(raw):
        idx = int(m.group(1))
        ideas.setdefault(idx, {})["cite"] = m.group(2).strip()
    out = []
    for idx in sorted(ideas):
        item = ideas[idx]
        text = item.get("proposal", "")
        cites = [int(x) for x in re.findall(r"\[P?(\d+)\]", item.get("cite", ""))]
        cites = [c for c in dict.fromkeys(cites) if 1 <= c <= n_papers]
        if len(cites) < 2 or len(text) < 80 or OVERCLAIM.search(text):
            continue
        if unsourced_numbers(text, source_text):
            continue
        out.append({"title": item.get("title") or text.split(".")[0][:100],
                    "proposal": text, "cites": cites[:2]})
    return out[:3]


def unsourced_numbers(text: str, source: str) -> bool:
    nums = set(re.findall(r"\d+(?:\.\d+)?", text))
    src = set(re.findall(r"\d+(?:\.\d+)?", source))
    return bool(nums - src - {"1", "2", "3"})


def render_abstract(ideas: list[dict]) -> str:
    lines = []
    for i, idea in enumerate(ideas, 1):
        lines += [f"IDEA {i}: {idea['title']}", f"PROPOSAL {i}: {idea['proposal']}",
                  f"CITE {i}: " + ", ".join(f"[P{c}]" for c in idea["cites"]), ""]
    return "\n".join(lines).strip()


def is_limitation(s: str) -> bool:
    low = s.lower()
    return any(c in low for c in ("limitation", "however", "fail", "suffer", "lack",
                                  "cannot", "challenge", "remains", "bottleneck",
                                  "expensive", "prohibitive"))


def is_mechanism(s: str) -> bool:
    low = s.lower()
    return any(c in low for c in ("we propose", "we introduce", "we present",
                                  "this paper", "our method", "framework", "approach"))


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    parts = re.split(r"(?<=[.!?。！？])\s*(?=[A-Z0-9(\[㐀-鿿])", text)
    return [p.strip() for p in parts if 40 <= len(p.strip()) <= 400]


def span_prompt(papers, language: str) -> str | None:
    lim = mech = None
    for p in papers:
        for s in split_sentences(p["abstract"]):
            if lim is None and is_limitation(s):
                lim = {"paper_id": f"P{p['_id']}", "text": s}
            if mech is None and is_mechanism(s):
                mech = {"paper_id": f"P{p['_id']}", "text": s}
    if not lim or not mech or lim["paper_id"].split("P")[1] == mech["paper_id"].split("P")[1]:
        return None
    instruction = "Answer in Chinese. " if language == "zh" else "Answer in English. "
    return (
        "Use only the two quoted spans. Write one experiment that connects them. "
        "Answer in exactly 3 sentences: idea, falsifiable prediction, minimal experiment. "
        "Do not introduce terms absent from the spans. Do not copy the spans verbatim. "
        "Your first word must not be 'Propose'. Do not start with 'The idea is' or 'To validate'. "
        "Do not invent numbers or citations. Do not use phrases like state-of-the-art. "
        + instruction + "\n\n"
        f"[{mech['paper_id']} mechanism] \"{mech['text']}\"\n"
        f"[{lim['paper_id']} limitation] \"{lim['text']}\"\n"
    ), str(lim), str(mech)


class ReferenceGenerator:
    """Thin client over the reference generator configured for this workspace."""

    def __init__(self, model: str | None = None, provider: str | None = None,
                 config_path: str | None = None, timeout: int = 180):
        self.base, self.key = load_reference_cfg(provider, config_path)
        self.model = model or GENERATOR_MODEL
        self.timeout = timeout
        self.lock = threading.Lock()
        self.calls = 0

    def text(self, system: str, prompt: str, max_tokens: int = 700,
             temperature: float = 0.7) -> str:
        body = {"model": self.model,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "temperature": temperature,
                "enable_thinking": False}
        last = None
        for attempt in range(3):
            try:
                r = requests.post(self.base + "/chat/completions",
                                  headers={"Authorization": f"Bearer {self.key}",
                                           "Content-Type": "application/json"},
                                  json=body, timeout=180)
                r.raise_for_status()
                content = r.json()["choices"][0]["message"].get("content") or ""
                with self.lock:
                    self.calls += 1
                return content.strip()
            except Exception as exc:  # noqa: BLE001
                last = exc
        raise RuntimeError(f"generator failed: {last}")


def messages(user: str, assistant: str, language: str) -> dict:
    return {"messages": [
        {"role": "system", "content": SYS_ZH if language == "zh" else SYS_EN},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]}


def one_group(gen: ReferenceGenerator, rec: dict, idx: int) -> list[dict]:
    papers = []
    for i, p in enumerate(rec.get("papers", [])[:4], 1):
        if not p.get("abstract"):
            continue
        papers.append({"_id": i, "title": p.get("title", ""), "abstract": p["abstract"]})
    if len(papers) < 2:
        return []
    source = " ".join(p["abstract"] for p in papers)
    out = []
    for lang in ("en", "zh"):
        try:
            raw = gen.text(SYS_ZH if lang == "zh" else SYS_EN,
                           abstract_prompt(papers, lang), max_tokens=900,
                           temperature=0.7)
            ideas = parse_abstract(raw, len(papers), source)
            if ideas:
                out.append(messages(abstract_prompt(papers, lang), render_abstract(ideas), lang))
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] group {idx} abstract {lang}: {exc}", file=sys.stderr)
        sp = span_prompt(papers, lang)
        if sp:
            prompt, _, _ = sp
            try:
                raw = gen.text(SYS_ZH if lang == "zh" else SYS_EN, prompt,
                               max_tokens=400, temperature=0.5)
                if 2 <= len(re.findall(r"[.!?。！？]", raw)) and not unsourced_numbers(raw, source):
                    out.append(messages(prompt, raw.strip(), lang))
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] group {idx} span {lang}: {exc}", file=sys.stderr)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--provider", default=os.environ.get("AGENTIC_GENERATOR_PROVIDER", ""),
                    help="provider account in the generator config "
                         "(default: $AGENTIC_GENERATOR_PROVIDER)")
    ap.add_argument("--config", default=os.environ.get("AGENTIC_GENERATOR_CONFIG", ""),
                    help="path to the provider-account config "
                         "(default: $AGENTIC_GENERATOR_CONFIG)")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate inputs and print the plan without calling the generator")
    ap.add_argument("--model", default=GENERATOR_MODEL,
                    help="generator model id (default: $AGENTIC_GENERATOR_MODEL)")
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = [json.loads(line) for line in RAW.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.dry_run:
        n_val = sum(1 for i in range(len(recs))
                    if int(hashlib.sha1(f"app-idea-{i}".encode()).hexdigest(), 16) % 10 == 0)
        print(json.dumps({"dry_run": True, "groups": len(recs),
                          "expected_val_groups": n_val,
                          "expected_train_groups": len(recs) - n_val,
                          "model": args.model or "$AGENTIC_GENERATOR_MODEL",
                          "out_dir": str(out_dir)}, ensure_ascii=False))
        return 0
    if args.limit:
        recs = recs[: args.limit]
    # Deterministic 10% group holdout; training uses the rest.
    def held(gid: int) -> bool:
        return int(hashlib.sha1(f"app-idea-{gid}".encode()).hexdigest(), 16) % 10 == 0
    train, val, audit = [], [], []
    gen = ReferenceGenerator(model=args.model, provider=args.provider,
                            config_path=args.config)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(one_group, gen, rec, i): i for i, rec in enumerate(recs)}
        done = 0
        for fut in as_completed(futs):
            i = futs[fut]
            done += 1
            try:
                samples = fut.result()
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] group {i}: {exc}", file=sys.stderr)
                continue
            (val if held(i) else train).extend(samples)
            audit.append({"group_id": i, "n": len(samples)})
            if done % 25 == 0:
                print(f"[{done}/{len(recs)}] train={len(train)} val={len(val)}", flush=True)
    # Never overwrite the tracked corpus with an empty result: a generator that
    # is unreachable (bad key, wrong model id, 400s) yields zero samples, and
    # writing that would silently destroy the dataset. Fail loudly instead.
    if not train or not val:
        print(f"ERROR: generated {len(train)} train / {len(val)} val samples from "
              f"{len(recs)} groups; artifacts in {out_dir} left untouched. "
              f"Check --model/--provider/--config and the generator endpoint.",
              file=sys.stderr)
        return 1
    (out_dir / "train.json").write_text(json.dumps(train, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "val.json").write_text(json.dumps(val, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"groups": len(recs), "train": len(train), "val": len(val),
                      "generator_calls": gen.calls}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())