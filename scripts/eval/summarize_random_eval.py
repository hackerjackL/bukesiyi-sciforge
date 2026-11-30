#!/usr/bin/env python3
"""Summarize a random bilingual evaluation run and verify every quote.

The input is the JSON written by ``random_bilingual_eval.py``.  For every
proposal evidence span we reload the run's ``verified_papers.json`` and check
that the quoted text is a verbatim substring of the arXiv abstract (whitespace
normalized).  No metric here is estimated: retrieval counts, proposal counts,
critic verdicts and quote hits come from the recorded run artifacts.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def sentences(text: str) -> list[str]:
    text = norm(text)
    parts = re.split(r"(?<=[.!?。！？])\s*(?=[A-Z0-9(\[㐀-鿿])", text)
    return [p.strip() for p in parts if len(p.strip()) > 12]


def norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("result", type=Path)
    ap.add_argument("--runs-dir", type=Path,
                    default=ROOT / "frontend/bukesiyi-sciforge/.runs")
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--md-out", type=Path, default=None)
    args = ap.parse_args()

    doc = json.loads(args.result.read_text(encoding="utf-8"))
    rows = doc.get("rows", [])

    totals = Counter()
    titles: list[str] = []
    all_sents: list[str] = []
    resolved: list[str] = []
    durations: list[float] = []
    per_row = []
    bad_quotes: list[dict] = []
    missing_doi = 0

    for row in rows:
        status = row.get("status")
        totals[f"status:{status}"] += 1
        if status == "ok":
            totals["ok"] += 1
        if row.get("resolved_query"):
            resolved.append(row["resolved_query"])
        if row.get("wall_s"):
            durations.append(float(row["wall_s"]))
        proposals = row.get("proposals") or []
        totals["proposals"] += len(proposals)
        critic = row.get("critic")
        if critic == "PASS":
            totals["critic_pass"] += 1
        elif critic == "FAIL":
            totals["critic_fail"] += 1
        papers = {}
        if row.get("run_id"):
            pfile = args.runs_dir / row["run_id"] / "literature/verified_papers.json"
            if pfile.exists():
                pdoc = json.loads(pfile.read_text(encoding="utf-8"))
                papers = {p["id"]: p for p in pdoc.get("papers", [])}
        row_spans = row_bad = row_trans = 0
        for prop in proposals:
            titles.append(prop.get("title") or "")
            all_sents.extend(sentences(prop.get("text") or ""))
            loc = prop.get("localized") or {}
            if loc.get("translation"):
                row_trans += 1
                totals["translations"] += 1
                src = prop.get("text") or ""
                dst = loc.get("proposal_text") or ""
                if re.search(r"[㐀-鿿]", dst):
                    totals["translations_zh"] += 1
                if set(re.findall(r"\d+(?:\.\d+)?", dst)) <= set(re.findall(r"\d+(?:\.\d+)?", src)):
                    totals["translations_numbers_ok"] += 1
                if set(re.findall(r"\[P\d+\]", dst)) == set(re.findall(r"\[P\d+\]", src)):
                    totals["translations_cites_ok"] += 1
            for span in prop.get("evidence") or []:
                row_spans += 1
                totals["spans"] += 1
                if not span.get("doi"):
                    missing_doi += 1
                abstract = papers.get(span.get("paper_id"), {}).get("abstract", "")
                if norm(span.get("text", "")) and norm(span.get("text", "")) in norm(abstract):
                    totals["spans_verbatim"] += 1
                else:
                    row_bad += 1
                    bad_quotes.append({"row": row.get("i"), "paper_id": span.get("paper_id"),
                                       "text": (span.get("text") or "")[:160]})
        per_row.append({
            "i": row.get("i"), "query": row.get("query"),
            "resolved_query": row.get("resolved_query"),
            "papers": row.get("papers"), "proposals": len(proposals),
            "translations": row_trans,
            "critic": critic, "spans": row_spans, "bad_spans": row_bad,
            "wall_s": row.get("wall_s"), "language": row.get("language"),
            "status": status,
        })

    title_keys = [norm_title(t) for t in titles if norm_title(t)]
    title_counts = Counter(title_keys)
    dup_groups = {k: v for k, v in title_counts.items() if v > 1}
    sent_counts = Counter(all_sents)
    repeated = Counter({k: v for k, v in sent_counts.items() if v > 1})

    summary = {
        "result": str(args.result),
        "rows": len(rows),
        "ok": totals["ok"],
        "proposals": totals["proposals"],
        "proposals_mean": round(totals["proposals"] / totals["ok"], 2) if totals["ok"] else 0,
        "critic_pass": totals["critic_pass"],
        "critic_fail": totals["critic_fail"],
        "titles": len(titles),
        "unique_titles": len(title_counts),
        "duplicate_title_groups": dup_groups,
        "repeated_sentences": len(repeated),
        "repeated_sentence_examples": [s[:120] for s, _ in repeated.most_common(5)],
        "spans": totals["spans"],
        "spans_verbatim": totals["spans_verbatim"],
        "span_quote_rate": round(totals["spans_verbatim"] / totals["spans"], 4) if totals["spans"] else 0,
        "spans_missing_doi": missing_doi,
        "translations": totals["translations"],
        "translations_zh": totals["translations_zh"],
        "translations_numbers_ok": totals["translations_numbers_ok"],
        "translations_cites_ok": totals["translations_cites_ok"],
        "bad_quotes": bad_quotes,
        "resolved_queries": len(resolved),
        "unique_resolved_queries": len(set(resolved)),
        "duration_mean_s": round(statistics.mean(durations), 1) if durations else 0,
        "duration_median_s": round(statistics.median(durations), 1) if durations else 0,
        "status_counts": {k.split(":", 1)[1]: v for k, v in totals.items() if k.startswith("status:")},
        "rows_detail": per_row,
    }
    if args.json_out:
        args.json_out.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
                                 encoding="utf-8")

    lines = [
        f"# Random evaluation summary — {doc.get('tag', args.result.stem)}",
        "",
        f"- rows: **{summary['rows']}**, ok: **{summary['ok']}**, statuses: `{summary['status_counts']}`",
        f"- proposals: **{summary['proposals']}** (mean {summary['proposals_mean']}/run); critic PASS **{summary['critic_pass']}**, FAIL **{summary['critic_fail']}**",
        f"- unique titles: **{summary['unique_titles']}/{summary['titles']}**; duplicate title groups: {len(dup_groups)}; repeated sentences across proposals: {len(repeated)}",
        f"- evidence spans: **{summary['spans']}**, verbatim in the retrieved abstract: **{summary['spans_verbatim']}** ({summary['span_quote_rate']:.1%}); missing DOI: {missing_doi}",
        f"- Chinese display translations: **{summary['translations']}** (zh {summary['translations_zh']}, numbers preserved {summary['translations_numbers_ok']}, citations preserved {summary['translations_cites_ok']})",
        f"- resolved queries: {summary['resolved_queries']} ({summary['unique_resolved_queries']} unique); wall time mean/median: {summary['duration_mean_s']}s / {summary['duration_median_s']}s",
        "",
        "| # | query | resolved | papers | proposals | zh | critic | spans | bad | s |",
        "|---:|---|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for r in per_row:
        lines.append(
            f"| {r['i']} | {str(r['query'])[:46]} | {str(r['resolved_query'])[:40]} | "
            f"{r['papers']} | {r['proposals']} | {r['translations']} | {r['critic']} | {r['spans']} | "
            f"{r['bad_spans']} | {r['wall_s']} |")
    md = "\n".join(lines) + "\n"
    if args.md_out:
        args.md_out.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())