#!/usr/bin/env python3
"""Generate grounded scientific-agent SFT data with a reference generator.

Pipeline per paper group:
  lit_survey -> gap_finder -> idea_gen -> critic

The generator is called through an OpenAI-compatible endpoint (provider and
model are CLI arguments, resolved from the local config).  Only the provided
abstracts are used; the generator is asked for verbatim evidence quotes so the
trained model can be checked for faithfulness later.

Outputs (under data/agentic/):
  raw/<split>_groups.jsonl    one JSON record per group, including raw replies
  train.json                  MindSpeed-MM messages format
  benchmark_groups.json       held-out groups + references for evaluation
  manifest.json               counts / config / failures

Usage:
  python3 scenario/agentic/gen_agentic_data.py --split train --limit 5 --workers 4
  python3 scenario/agentic/gen_agentic_data.py --split train --workers 8
  python3 scenario/agentic/gen_agentic_data.py --split holdout --workers 8
  python3 scenario/agentic/gen_agentic_data.py --dry-run --limit 2
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

try:
    import tomllib
except ModuleNotFoundError:  # py<3.11
    import tomli as tomllib  # type: ignore

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# External corpus of paper groups (not part of this repository). The shipped
# snapshot is data/agentic/raw/<split>_groups.jsonl; this script regenerates it
# from the original summarization corpus, so it needs that corpus on disk.
SUMM = ROOT / "scenario/finetune/summarization/data/summ_notes"
OUT = ROOT / "data/agentic"
RAW = OUT / "raw"

SYSTEM = (
    "你是运行在昇腾 NPU 上的离线科研信息助手。只依据用户给出的论文摘要作答，"
    "禁止编造摘要中没有的数字、机构、结论或引用。摘要未提及的内容写“材料未提及”。"
    "你不负责判断研究是否真正新颖，只做有依据的结构化整理、缺口归纳和候选假设。"
    "输出严格 JSON，不要 markdown，不要解释。"
)

SURVEY_SCHEMA = """{"papers":[{"id":1,"title":"...","problem":"...","method":"...","finding":"...","limitation":"...","evidence_quote":"..."}],"observations":["..."]}"""
GAP_SCHEMA = """{"gaps":[{"id":"G1","statement":"...","why_open":"...","evidence":[1,2],"confidence":"high|medium|low","testable":"..."}]}"""
IDEA_SCHEMA = """{"ideas":[{"id":"I1","title":"...","hypothesis":"...","method":"...","risk":"...","evidence":[1,2],"minimal_experiment":"...","expected_signal":"..."}]}"""
CRITIC_SCHEMA = """{"idea_id":"I1","verdict":"promising|weak|unsupported","grounded_claims":["..."],"unsupported_claims":["..."],"missing_evidence":["..."],"suggested_fix":"..."}"""


# The generator is reached through an OpenAI-compatible endpoint whose base URL
# and key live in a local provider-account config. Nothing about the provider is
# hardcoded below: both the config file and the account name come from the
# environment (or CLI), so the pipeline is not tied to one vendor's tooling.
CONFIG_ENV = "AGENTIC_GENERATOR_CONFIG"
PROVIDER_ENV = "AGENTIC_GENERATOR_PROVIDER"
DEFAULT_CONFIG = str(Path.home() / ".atomcode" / "config.toml")
DEFAULT_PROVIDER = "qwen"


def load_reference_cfg(provider: str | None = None,
                       config_path: str | None = None) -> tuple[str, str]:
    """Resolve (base_url, api_key) for the reference generator.

    ``config_path`` defaults to ``$AGENTIC_GENERATOR_CONFIG`` and ``provider`` to
    ``$AGENTIC_GENERATOR_PROVIDER``; the built-in defaults only exist so the
    documented commands keep working in the workspace this was developed in.
    """
    cfg_file = Path(config_path or os.environ.get(CONFIG_ENV) or DEFAULT_CONFIG)
    account = provider or os.environ.get(PROVIDER_ENV) or DEFAULT_PROVIDER
    with open(cfg_file, "rb") as f:
        cfg = tomllib.load(f)
    acct = cfg["provider_accounts"][account]
    return acct["base_url"].rstrip("/"), acct["api_key"]


class ReferenceGenerator:
    def __init__(self, model: str, provider: str | None = None, timeout: int = 180,
                 config_path: str | None = None):
        self.base, self.key = load_reference_cfg(provider, config_path)
        self.model = model
        self.timeout = timeout
        self.lock = threading.Lock()
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def chat_json(self, prompt: str, max_tokens: int = 1600, retries: int = 3) -> dict:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            # qwen3.8 honours this and skips long reasoning traces
            "enable_thinking": False,
        }
        last = None
        for attempt in range(retries + 1):
            try:
                r = requests.post(
                    f"{self.base}/chat/completions",
                    headers={"Authorization": f"Bearer {self.key}",
                             "Content-Type": "application/json"},
                    json=body, timeout=self.timeout)
                r.raise_for_status()
                j = r.json()
                content = j["choices"][0]["message"].get("content") or ""
                usage = j.get("usage") or {}
                with self.lock:
                    self.calls += 1
                    self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                    self.completion_tokens += int(usage.get("completion_tokens") or 0)
                return parse_json_loose(content)
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"gen failed after {retries + 1} tries: {last}")


def parse_json_loose(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # find the outermost {...}
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise


def paper_block(papers: list[dict], max_abstract: int = 900) -> str:
    return "\n\n".join(
        f"【{i}】{p['title']} ({p.get('year', '?')})\n摘要: {p['abstract'][:max_abstract]}"
        for i, p in enumerate(papers, 1))


def valid_ids(obj: Any, n: int) -> bool:
    """Every evidence id must be an int in 1..n."""
    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("evidence", "evidence_ids") and isinstance(v, list):
                    if not all(isinstance(i, int) and 1 <= i <= n for i in v):
                        return False
                if not walk(v):
                    return False
        elif isinstance(x, list):
            for v in x:
                if not walk(v):
                    return False
        return True
    return walk(obj)


def quote_in_abstract(quote: str, abstract: str) -> bool:
    q = re.sub(r"\s+", " ", (quote or "").lower()).strip()
    a = re.sub(r"\s+", " ", abstract.lower())
    if len(q) < 20:
        return False
    return q in a


def make_survey(gen: ReferenceGenerator, papers: list[dict]) -> tuple[dict, str]:
    prompt = (
        "任务：为下列每篇论文输出一条结构化笔记。\n"
        "要求：problem/method/finding/limitation 用简体中文，各 1-2 句；"
        "evidence_quote 必须是从该篇摘要逐字复制的一句英文（>=20 字符），不要改写；"
        "limitation 只能写摘要明确暴露的局限，否则写“材料未提及”。\n"
        f"严格输出 JSON，schema：{SURVEY_SCHEMA}\n\n{paper_block(papers)}"
    )
    obj = gen.chat_json(prompt)
    if not isinstance(obj.get("papers"), list) or len(obj["papers"]) != len(papers):
        raise ValueError("survey: wrong paper count")
    for i, p in enumerate(papers, 1):
        rec = next((x for x in obj["papers"] if x.get("id") == i), None)
        if rec is None:
            raise ValueError(f"survey: missing id {i}")
        if not quote_in_abstract(rec.get("evidence_quote", ""), p["abstract"]):
            # keep the record but mark it; the critic/faithfulness eval can use it
            rec["evidence_quote_verified"] = False
        else:
            rec["evidence_quote_verified"] = True
    return obj, prompt


def make_gaps(gen: ReferenceGenerator, papers: list[dict], survey: dict) -> tuple[dict, str]:
    prompt = (
        "任务：基于下方论文笔记，找出 2-3 个仍然开放、可被实验检验的研究缺口。\n"
        "要求：每个 gap 必须引用笔记编号（evidence 数组），不得引入笔记之外的论文或术语；"
        "statement 说明缺口，why_open 说明为什么现有工作没有解决，testable 给一个可执行判据。\n"
        f"严格输出 JSON，schema：{GAP_SCHEMA}\n\n论文笔记：\n{json.dumps(survey, ensure_ascii=False)}\n\n"
        f"论文摘要（用于核对，不要引入新事实）：\n{paper_block(papers, 500)}"
    )
    obj = gen.chat_json(prompt)
    if not obj.get("gaps") or not valid_ids(obj, len(papers)):
        raise ValueError("gaps: empty or invalid evidence id")
    return obj, prompt


def make_ideas(gen: ReferenceGenerator, papers: list[dict], survey: dict, gaps: dict) -> tuple[dict, str]:
    prompt = (
        "任务：基于下方缺口和论文笔记，提出 3 条候选研究创意。\n"
        "要求：每条含 hypothesis（可检验假设）、method（2-3 句技术路线）、risk（最大不确定性）、"
        "evidence（引用笔记编号）、minimal_experiment（最小验证实验）、expected_signal（预期观察）。"
        "只能使用笔记中出现过的技术词汇；不得声称已实现或已有结果。\n"
        f"严格输出 JSON，schema：{IDEA_SCHEMA}\n\n缺口：\n{json.dumps(gaps, ensure_ascii=False)}\n\n"
        f"论文笔记：\n{json.dumps(survey, ensure_ascii=False)}"
    )
    obj = gen.chat_json(prompt)
    if not isinstance(obj.get("ideas"), list) or not obj["ideas"] or not valid_ids(obj, len(papers)):
        raise ValueError("ideas: empty or invalid evidence id")
    return obj, prompt


def make_critic(gen: ReferenceGenerator, papers: list[dict], survey: dict,
                ideas: dict) -> tuple[dict, str]:
    idea = ideas["ideas"][0]
    prompt = (
        "任务：以严格审稿人的身份评审下面这条候选创意。\n"
        "要求：grounded_claims 只能列有笔记依据的主张；unsupported_claims 列无依据或越权的主张；"
        "missing_evidence 列需要补充什么证据；suggested_fix 给最小修改建议；"
        "verdict 取 promising/weak/unsupported。不要因为“听起来新”就给高分。\n"
        f"严格输出 JSON，schema：{CRITIC_SCHEMA}\n\n候选创意：\n{json.dumps(idea, ensure_ascii=False)}\n\n"
        f"论文笔记：\n{json.dumps(survey, ensure_ascii=False)}"
    )
    obj = gen.chat_json(prompt)
    if not obj.get("verdict"):
        raise ValueError("critic: missing verdict")
    return obj, prompt


def to_messages(system: str, user: str, assistant: dict) -> dict:
    return {"messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": json.dumps(assistant, ensure_ascii=False)},
    ]}


def group_papers(papers: list[dict], n_groups: int, seed: int = 42) -> list[list[dict]]:
    """Topical groups via TF-IDF + KMeans; fill small clusters from neighbours."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import KMeans
    import numpy as np

    texts = [f"{p['title']} {p['abstract']}" for p in papers]
    X = TfidfVectorizer(max_features=20000, stop_words="english").fit_transform(texts)
    k = min(n_groups, len(papers) // 3)
    km = KMeans(n_clusters=k, random_state=seed, n_init=4)
    labels = km.fit_predict(X)
    clusters: dict[int, list[int]] = {}
    for idx, lab in enumerate(labels):
        clusters.setdefault(int(lab), []).append(idx)
    groups = []
    used: set[int] = set()
    for lab in sorted(clusters, key=lambda z: -len(clusters[z])):
        idxs = [i for i in clusters[lab] if i not in used]
        if len(idxs) < 3:
            continue
        groups.append([papers[i] for i in idxs[:4]])
        used.update(idxs[:4])
        if len(groups) >= n_groups:
            break
    # fill remaining groups with random unused papers of size 4
    rest = [i for i in range(len(papers)) if i not in used]
    random.Random(seed).shuffle(rest)
    while len(groups) < n_groups and len(rest) >= 4:
        take, rest = rest[:4], rest[4:]
        groups.append([papers[i] for i in take])
    return groups


def build_group(gen: ReferenceGenerator, papers: list[dict]) -> dict:
    survey, survey_prompt = make_survey(gen, papers)
    gaps, gaps_prompt = make_gaps(gen, papers, survey)
    ideas, ideas_prompt = make_ideas(gen, papers, survey, gaps)
    critic, critic_prompt = make_critic(gen, papers, survey, ideas)
    return {
        "papers": [{"title": p["title"], "abstract": p["abstract"],
                    "year": p.get("year"), "url": p.get("url")} for p in papers],
        "survey": survey, "gaps": gaps, "ideas": ideas, "critic": critic,
        "prompts": {"survey": survey_prompt, "gaps": gaps_prompt,
                    "ideas": ideas_prompt, "critic": critic_prompt},
    }


def mock_group(papers: list[dict]) -> dict:
    """Deterministic mock for pipeline tests; not used for training."""
    survey = {"papers": [
        {"id": i, "title": p["title"], "problem": "材料未提及",
         "method": "材料未提及", "finding": "材料未提及",
         "limitation": "材料未提及", "evidence_quote": p["abstract"][:80],
         "evidence_quote_verified": True}
        for i, p in enumerate(papers, 1)], "observations": ["mock"]}
    gaps = {"gaps": [{"id": "G1", "statement": "mock", "why_open": "mock",
                      "evidence": [1], "confidence": "low", "testable": "mock"}]}
    ideas = {"ideas": [{"id": "I1", "title": "mock", "hypothesis": "mock",
                        "method": "mock", "risk": "mock", "evidence": [1],
                        "minimal_experiment": "mock", "expected_signal": "mock"}]}
    critic = {"idea_id": "I1", "verdict": "weak", "grounded_claims": [],
              "unsupported_claims": ["mock"], "missing_evidence": ["mock"],
              "suggested_fix": "mock"}
    return {"papers": papers, "survey": survey, "gaps": gaps, "ideas": ideas,
            "critic": critic, "prompts": {}}


def _need_corpus(name: str) -> None:
    """Fail clearly when the external summarization corpus is absent."""
    if not (SUMM / name).exists():
        raise SystemExit(
            f"missing {SUMM / name}: this script regenerates the paper-group corpus "
            f"from the original summarization dataset, which is not part of this "
            f"repository. The shipped snapshot is data/agentic/raw/<split>_groups.jsonl; "
            f"use scenario/agentic/build_app_idea_data.py to regenerate the app-format "
            f"samples from it.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "holdout"], default="train")
    ap.add_argument("--limit", type=int, default=0, help="0 = all groups")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default=os.environ.get("AGENTIC_GENERATOR_MODEL", ""))
    ap.add_argument("--provider", default=os.environ.get("AGENTIC_GENERATOR_PROVIDER", ""),
                    help="provider account name in the generator config "
                         "(default: $AGENTIC_GENERATOR_PROVIDER)")
    ap.add_argument("--config", default=os.environ.get("AGENTIC_GENERATOR_CONFIG", ""),
                    help="path to the provider-account config "
                         "(default: $AGENTIC_GENERATOR_CONFIG)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.split == "train":
        _need_corpus("train_raw.json")
        papers = json.loads((SUMM / "train_raw.json").read_text(encoding="utf-8"))
        n_groups = 600
    else:
        _need_corpus("holdout.json")
        papers = json.loads((SUMM / "holdout.json").read_text(encoding="utf-8"))
        n_groups = 25
    groups = group_papers(papers, n_groups)
    if args.limit:
        groups = groups[: args.limit]
    print(f"[info] split={args.split} papers={len(papers)} groups={len(groups)}")

    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    raw_path = RAW / f"{args.split}_groups.jsonl"
    records: list[dict] = []
    done_ids: set[int] = set()
    if raw_path.exists() and not args.dry_run:
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                records.append(r)
                done_ids.add(int(r["group_id"]))
        print(f"[info] resume: {len(done_ids)} groups already in {raw_path}")

    gen = None if args.dry_run else ReferenceGenerator(args.model, args.provider)
    failures: list[dict] = []
    t0 = time.time()
    write_lock = threading.Lock()
    raw_f = open(raw_path, "a", encoding="utf-8")

    def work(i_group):
        i, g = i_group
        if i in done_ids:
            return i, None, "skip"
        try:
            rec = mock_group(g) if args.dry_run else build_group(gen, g)
            rec["group_id"] = i
            return i, rec, None
        except Exception as e:  # noqa: BLE001
            return i, None, f"{type(e).__name__}: {e}"

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(work, item) for item in enumerate(groups)]
        done = 0
        for fut in as_completed(futs):
            i, rec, err = fut.result()
            done += 1
            if err == "skip":
                continue
            if rec:
                with write_lock:
                    records.append(rec)
                    raw_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    raw_f.flush()
            else:
                failures.append({"group_id": i, "error": err})
                print(f"[warn] group {i} failed: {err}", flush=True)
            if done % 10 == 0 or done == len(groups):
                print(f"[info] {done}/{len(groups)} groups, ok={len(records)}, "
                      f"fail={len(failures)}, {time.time()-t0:.0f}s", flush=True)
    raw_f.close()

    records.sort(key=lambda r: r["group_id"])

    # Build SFT samples: 4 single-task + 1 multi-turn pipeline per group.
    single: list[dict] = []
    multi: list[dict] = []
    for r in records:
        s, g, ideas, c, prompts = (r["survey"], r["gaps"], r["ideas"],
                                   r["critic"], r.get("prompts", {}))
        single.append(to_messages(SYSTEM, prompts.get("survey", ""), s))
        single.append(to_messages(SYSTEM, prompts.get("gaps", ""), g))
        single.append(to_messages(SYSTEM, prompts.get("ideas", ""), ideas))
        single.append(to_messages(SYSTEM, prompts.get("critic", ""), c))
        if prompts:
            multi.append({"messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompts["survey"]},
                {"role": "assistant", "content": json.dumps(s, ensure_ascii=False)},
                {"role": "user", "content": prompts["gaps"]},
                {"role": "assistant", "content": json.dumps(g, ensure_ascii=False)},
                {"role": "user", "content": prompts["ideas"]},
                {"role": "assistant", "content": json.dumps(ideas, ensure_ascii=False)},
                {"role": "user", "content": prompts["critic"]},
                {"role": "assistant", "content": json.dumps(c, ensure_ascii=False)},
            ]})
    sft = single  # default train.json = single-task, the most robust for 0.8B

    if args.split == "train":
        out_path = OUT / "train.json"
        out_path.write_text(json.dumps(sft, ensure_ascii=False, indent=1), encoding="utf-8")
        (OUT / "train_single.json").write_text(
            json.dumps(single, ensure_ascii=False, indent=1), encoding="utf-8")
        (OUT / "train_multi.json").write_text(
            json.dumps(multi, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        out_path = OUT / "benchmark_groups.json"
        out_path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")

    manifest = {
        "split": args.split, "model": args.model, "dry_run": args.dry_run,
        "papers": len(papers), "groups": len(groups), "records": len(records),
        "sft_samples": len(sft), "multi_samples": len(multi), "failures": failures,
        "elapsed_sec": round(time.time() - t0, 1),
        "generator_calls": getattr(gen, "calls", 0),
        "generator_prompt_tokens": getattr(gen, "prompt_tokens", 0),
        "generator_completion_tokens": getattr(gen, "completion_tokens", 0),
        "raw": str(raw_path), "output": str(out_path),
    }
    (OUT / f"manifest_{args.split}.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())