#!/usr/bin/env python3
"""Evaluate the grounded scientific-agent tasks against a running server.

Benchmark: data/agentic/benchmark_groups.json (held-out paper groups + reference
references).  The script sends the same task prompts as training, parses the
JSON answer, and reports schema / citation / faithfulness / copy-rate metrics.
It is deliberately rule-based: the reference labels are a proxy, not gold.

Usage:
  python3 evaluation/final/eval_agentic.py --api-base http://127.0.0.1:8100/v1 \
      --limit 5 --tag base --output reports/final/agentic25_base.json
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data/agentic/benchmark_groups.json"

TASKS = ("survey", "gaps", "ideas", "critic")
REQUIRED = {
    "survey": ("papers",),
    "gaps": ("gaps",),
    "ideas": ("ideas",),
    "critic": ("verdict",),
}


def parse_json_loose(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        s, e = text.find("{"), text.rfind("}")
        if s >= 0 and e > s:
            return json.loads(text[s:e + 1])
        raise


def chat(api: str, model: str, system: str, user: str, max_tokens: int) -> tuple[str, float]:
    t0 = time.time()
    r = requests.post(f"{api.rstrip('/')}/chat/completions", json={
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "max_tokens": max_tokens, "temperature": 0,
    }, timeout=600)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"], time.time() - t0


def ids_ok(obj: Any, n: int) -> bool:
    ok = True

    def walk(x):
        nonlocal ok
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "evidence" and isinstance(v, list):
                    if not all(isinstance(i, int) and 1 <= i <= n for i in v):
                        ok = False
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(obj)
    return ok


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def token_f1(ref: str, hyp: str) -> float:
    r, h = norm(ref).split(), norm(hyp).split()
    if not r or not h:
        return 0.0
    common = {}
    for w in h:
        common[w] = common.get(w, 0) + 1
    hit = 0
    for w in r:
        if common.get(w, 0) > 0:
            hit += 1
            common[w] -= 1
    if hit == 0:
        return 0.0
    p, rc = hit / len(h), hit / len(r)
    return 2 * p * rc / (p + rc)


def copy_rate(survey: dict, papers: list[dict]) -> float:
    """Fraction of survey field sentences that occur verbatim in the abstract."""
    n = hit = 0
    for rec in survey.get("papers", []):
        idx = int(rec.get("id", 0)) - 1
        if not (0 <= idx < len(papers)):
            continue
        ab = norm(papers[idx].get("abstract", ""))
        for f in ("problem", "method", "finding", "limitation"):
            v = norm(rec.get(f, ""))
            if len(v) < 20 or v == "材料未提及":
                continue
            n += 1
            if v in ab:
                hit += 1
    return hit / n if n else 0.0


def quote_ok(survey: dict, papers: list[dict]) -> float:
    n = hit = 0
    for rec in survey.get("papers", []):
        idx = int(rec.get("id", 0)) - 1
        if not (0 <= idx < len(papers)):
            continue
        n += 1
        q = norm(rec.get("evidence_quote", ""))
        if len(q) >= 20 and q in norm(papers[idx].get("abstract", "")):
            hit += 1
    return hit / n if n else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-base", default="http://127.0.0.1:8100/v1")
    ap.add_argument("--model", default="qwen3.5-0.8b")
    ap.add_argument("--benchmark", default=str(BENCH))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--group-workers", type=int, default=1)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--evidence-max", type=int, default=0,
                    help="only ids 1..N are valid evidence (8k workflow: 4)")
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    groups = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    if args.limit:
        groups = groups[: args.limit]
    from concurrent.futures import ThreadPoolExecutor

    def run_task(task: str, prompt: str, papers: list[dict], rec: dict,
                 evidence_max: int = 0) -> tuple[str, dict]:
        max_tokens = {"survey": 1800, "gaps": 1200, "ideas": 1800, "critic": 800}[task]
        try:
            text, dt = chat(args.api_base, args.model,
                            "只输出严格 JSON，不要 markdown。", prompt, max_tokens)
            obj = parse_json_loose(text)
            schema_ok = isinstance(obj, dict) and all(k in obj for k in REQUIRED[task])
            emax = evidence_max or len(papers)
            m = {"secs": round(dt, 2), "json_valid": True,
                 "schema_ok": schema_ok,
                 "citation_ok": ids_ok(obj, emax) if schema_ok else False}
            if not schema_ok:
                return task, m
            if task == "survey":
                if evidence_max:
                    obj = dict(obj)
                    obj["papers"] = [p for p in obj.get("papers", [])
                                    if int(p.get("id", 0)) <= evidence_max]
                m["quote_ok"] = round(quote_ok(obj, papers), 3)
                m["copy_rate"] = round(copy_rate(obj, papers), 3)
                ref = rec.get("survey", {})
                gen_fields = " ".join(str(v) for p in obj.get("papers", [])
                                      for k, v in p.items() if k not in ("id", "title"))
                ref_fields = " ".join(str(v) for p in ref.get("papers", [])
                                      for k, v in p.items() if k not in ("id", "title"))
                m["ref_token_f1"] = round(token_f1(ref_fields, gen_fields), 3)
            elif task == "gaps":
                m["n_gaps"] = len(obj.get("gaps", []))
            elif task == "ideas":
                m["n_ideas"] = len(obj.get("ideas", []))
            elif task == "critic":
                ref_verdict = (rec.get("critic") or {}).get("verdict")
                m["verdict"] = obj.get("verdict")
                m["verdict_match_ref"] = obj.get("verdict") == ref_verdict
            return task, m
        except Exception as e:  # noqa: BLE001
            return task, {"json_valid": False, "schema_ok": False,
                          "citation_ok": False,
                          "error": f"{type(e).__name__}: {e}"}

    def run_group(item):
        gi, rec = item
        papers = rec["papers"]
        prompts = rec.get("prompts") or {}
        row = {"group_id": rec.get("group_id", gi), "n_papers": len(papers),
               "tasks": {}}
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(run_task, task, prompts[task], papers, rec, args.evidence_max)
                    for task in TASKS if prompts.get(task)]
            for fut in futs:
                task, m = fut.result()
                row["tasks"][task] = m
        return row

    rows = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.group_workers)) as gex:
        for row in gex.map(run_group, list(enumerate(groups))):
            rows.append(row)
            print(f"[{len(rows)}/{len(groups)}] group {row['group_id']} done", flush=True)

    # aggregate
    agg: dict[str, Any] = {"tag": args.tag, "n_groups": len(rows),
                           "elapsed_sec": round(time.time() - t0, 1), "tasks": {}}
    for task in TASKS:
        ms = [r["tasks"][task] for r in rows if task in r["tasks"]]
        if not ms:
            continue
        valid_n = sum(bool(m.get("json_valid", False)) for m in ms)
        a = {"n": len(ms), "valid_n": valid_n,
             "json_valid": valid_n / len(ms) if ms else 0.0}
        for key in ("schema_ok", "citation_ok", "quote_ok", "copy_rate",
                    "ref_token_f1", "verdict_match_ref"):
            vals = [m[key] for m in ms if isinstance(m.get(key), (int, float, bool))]
            if vals:
                a[key] = round(sum(float(v) for v in vals) / len(vals), 3)
        agg["tasks"][task] = a

    out = {"aggregate": agg, "rows": rows}
    out_path = Path(args.output) if args.output else ROOT / f"reports/final/agentic25_{args.tag}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(agg, ensure_ascii=False, indent=2))
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())