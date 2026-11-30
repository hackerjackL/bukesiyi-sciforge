#!/usr/bin/env python3
"""Reduced SciForge idea-stage pipeline for Qwen3.5-0.8B (Ascend NPU).

This is a deliberately small, deterministic implementation of four SciForge
meta-skills:

  sciforge-lit-survey  -> literature/verified_papers.json, landscape_report.md,
                          GAP_REPORT.md (GAP-xx ids, type, evidence)
  sciforge-gap         -> literature/GAP_ANCHORS.json + refined GAP_REPORT.md
  sciforge-idea        -> refine-logs/IDEA_DAG.json, SEARCH_LOG.md,
                          FINAL_PROPOSAL.md, GAP_ANCHOR_LOG.md
  sciforge-critic      -> refine-logs/CRITIC_AUDIT.json, CRITIC_REPORT.md

Honest capability boundary: Qwen3.5-0.8B is a grounded formatter/extractor,
not an autonomous scientist. Every stage is deterministic or extractive by
default (--dry-run). Live mode lets the model rewrite supplied text only; it
never adds facts, runs experiments, plots, or writes a paper. Human review is
mandatory before any artifact is treated as a research claim.

Standard library only. The optional `retrieve` subcommand needs pandas and a
local Open arXiv parquet corpus, and is never imported by the dry-run path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "1.0"
DAG_SCHEMA_VERSION = "1.1"
UNKNOWN = "not stated in supplied abstract"
DEFAULT_API_BASE = "http://127.0.0.1:18120/v1"  # base model from start.sh
DEFAULT_MODEL = "qwen3.5-0.8b"
DEFAULT_DIRECTION = "Efficient long-context sequence modelling on Ascend NPU"
PERSPECTIVES = ["theoretical", "computational", "qualitative", "empirical"]
GAP_TYPES = [
    "contradiction",
    "unsolved_node",
    "method_blank",
    "data_blank",
    "generalization_blank",
]
AXES = [
    "novelty",
    "feasibility",
    "relevance",
    "tractability",
    "data_readiness",
    "engineering_grounding",
]
AXIS_WEIGHTS = {
    "novelty": 0.25,
    "feasibility": 0.15,
    "relevance": 0.25,
    "tractability": 0.15,
    "data_readiness": 0.10,
    "engineering_grounding": 0.10,
}
PROMOTE_SCORE = 0.60
EXPLORATORY_CAP = 2
MAX_ROUNDS = 2
MAX_ROOTS = 12
MIN_ROOTS = 3
MAX_FINAL = 3

STOPWORDS = {
    "about", "above", "across", "after", "again", "against", "allow", "allows",
    "also", "among", "and", "another", "approach", "approaches", "based",
    "because", "been", "before", "being", "benchmark", "benchmarks", "between",
    "both", "cannot", "could", "data", "demonstrate", "demonstrates", "does",
    "during", "each", "enable", "enables", "from", "have", "into", "introduce",
    "introduces", "large", "long", "method", "methods", "model", "models",
    "more", "most", "much", "only", "other", "outperform", "outperforms",
    "paper", "performance", "present", "presents", "propose", "proposes",
    "provide", "provides", "result", "results", "show", "shows", "similar",
    "such", "than", "that", "their", "there", "these", "they", "this", "through",
    "training", "under", "using", "used", "very", "what", "when", "where",
    "which", "while", "with", "within", "without", "work", "would", "achieve",
    "achieves", "improve", "improves", "improving", "strong", "however", "also",
    "still", "remain", "remains", "limited", "limitation", "limitations",
    "reported", "reports", "supplied", "abstract", "corpus", "verified", "remove",
    "end", "measurement", "form", "incomplete", "behaviour", "behavior", "untested",
    "proof", "means", "case", "cases", "setting", "settings",
    "the", "are", "was", "were", "been", "being", "for", "with", "without", "but",
    "not", "nor", "then", "than", "those", "its", "our", "their", "they", "from",
    "into", "over", "under", "such", "can", "could", "may", "might", "must",
    "should", "will", "would", "does", "did", "has", "have", "had", "less",
    "least", "very", "also", "only", "both", "each", "other", "some", "any",
    "all", "own", "same", "too", "via", "per", "use", "based", "toward",
    "towards", "between", "during", "after", "before", "above", "below",
    "again", "further", "once", "here", "there", "when", "where", "why", "how",
    "gap", "gaps", "gains", "shown", "whether", "versus", "discusses", "discuss",
    "analysis", "budget", "evaluated", "coverage", "end-to-end",
    "evaluate", "evaluation", "unverified", "validated", "performance", "target",
}


LIMITATION_CUES = [
    "however", "limitation", "limited", "remains", "remain", "trade-off",
    "tradeoff", "future work", "not evaluated", "not tested", "cannot",
    "does not", "do not", "only", "restricted", "constrain", "bottleneck",
    "expensive", "open problem", "unclear", "suffer", "fail",
]

OVERCLAIM_RE = re.compile(
    r"(?i)\b(state[- ]of[- ]the[- ]art|sota|breakthrough|for the first time|"
    r"proves?|guarantees?|revolutionary|world[- ]class)\b|首次|首创|突破性|完全解决"
)

CITE_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\[(P\d+)\]|@(P\d+))")


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def eprint(*args: Any) -> None:
    print(*args, file=sys.stderr, flush=True)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    tmp.replace(path)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        if not text.endswith("\n"):
            fh.write("\n")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def md_cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def split_sentences(text: str) -> List[str]:
    clean = re.sub(r"\s+", " ", text or "").strip()
    if not clean:
        return []
    # Protect common abbreviations so "e.g." does not end a sentence.
    protected = clean.replace("e.g.", "e\u0001g\u0001").replace("i.e.", "i\u0001e\u0001")
    protected = protected.replace("et al.", "et\u0001al\u0001")
    parts = re.split(r"(?<=[.!?。！？])\s*(?=[A-Z0-9(\[\u3400-\u9fff])", protected)
    return [p.replace("\u0001", ".").strip() for p in parts if p.strip()]


def short(text: str, limit: int = 320) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut + "..."


def first_sentence(text: str) -> str:
    ss = split_sentences(text)
    return ss[0] if ss else short(text)


def tokenize(text: str) -> List[str]:
    words = re.findall(r"[A-Za-z][A-Za-z0-9\-]+", (text or "").lower())
    return [w.strip("-") for w in words if len(w) > 2 and w not in STOPWORDS]


def key_terms(text: str, limit: int = 8) -> List[str]:
    words = [w for w in tokenize(text) if not re.match(r"^p\d+$", w)]
    if not words:
        return []
    counts = Counter(words)
    return [w for w, _ in counts.most_common(limit)]


def contains_any(text: str, cues: Sequence[str]) -> bool:
    low = (text or "").lower()
    return any(c in low for c in cues)


def classify_gap_type(text: str) -> str:
    low = (text or "").lower()
    if contains_any(low, ["contradict", "conflict", "inconsisten", "disagree", "opposite"]):
        return "contradiction"
    method_score = sum(low.count(t) for t in [
        "method", "approach", "algorithm", "architecture", "compute", "memory",
        "efficien", "optimiz", "training", "latency", "throughput", "hardware-efficient",
        "parallelism", "communication",
    ])
    data_score = sum(low.count(t) for t in [
        "dataset", "data ", "benchmark", "corpus", "annotation", "label", "coverage",
        "failure analysis",
    ])
    general_score = sum(low.count(t) for t in [
        "scale", "longer", "generaliz", "domain", "distribution", "out-of-distribution",
        "extrapolat", "setting", "regime", "npu", "hardware distribution", "accelerator",
    ])
    best = max(method_score, data_score, general_score)
    if best == 0:
        return "unsolved_node"
    # Ties prefer method_blank, then data_blank, then generalization_blank.
    if method_score == best:
        return "method_blank"
    if data_score == best:
        return "data_blank"
    return "generalization_blank"


def suggested_perspectives(gap_type: str) -> List[str]:
    mapping = {
        "contradiction": ["theoretical", "qualitative", "empirical"],
        "unsolved_node": ["theoretical", "computational", "qualitative", "empirical"],
        "method_blank": ["theoretical", "computational", "empirical"],
        "data_blank": ["empirical", "qualitative", "computational"],
        "generalization_blank": ["computational", "empirical", "qualitative"],
    }
    return list(mapping.get(gap_type, PERSPECTIVES))


def anchor_question(gap: Dict[str, Any]) -> str:
    ev = ", ".join(gap.get("evidence", [])) or "the supplied evidence"
    gtype = gap.get("gap_type")
    if gtype == "contradiction":
        return f"Which of the conflicting findings in {ev} holds under a common protocol?"
    if gtype == "data_blank":
        return f"What data or benchmark would make the limitation in {ev} measurable?"
    if gtype == "method_blank":
        return f"Can the method family evidenced by {ev} be extended to cover the stated setting?"
    if gtype == "generalization_blank":
        return f"Does the result in {ev} generalize beyond its reported setting?"
    return f"What mechanism or method can resolve the open problem evidenced by {ev}?"


# ---------------------------------------------------------------------------
# Paper loading
# ---------------------------------------------------------------------------
def load_papers(path: Path) -> List[Dict[str, Any]]:
    raw = read_json(path)
    if isinstance(raw, dict):
        raw = raw.get("papers")
    if not isinstance(raw, list) or not raw:
        raise SystemExit(f"papers file must contain a non-empty list: {path}")
    papers: List[Dict[str, Any]] = []
    for i, item in enumerate(raw, 1):
        if not isinstance(item, dict):
            eprint(f"[warn] skip non-object paper at index {i}")
            continue
        title = str(item.get("title") or "").strip()
        abstract = str(item.get("abstract") or item.get("summary") or "").strip()
        if not title or not abstract:
            eprint(f"[warn] skip paper {i}: title/abstract required")
            continue
        pid = str(item.get("id") or f"P{len(papers) + 1}").strip()
        if not re.match(r"^P\d+$", pid):
            pid = f"P{len(papers) + 1}"
        if any(p["id"] == pid for p in papers):
            pid = f"P{len(papers) + 1}"
        authors = item.get("authors") or []
        if isinstance(authors, str):
            authors = [authors]
        categories = item.get("categories") or []
        if isinstance(categories, str):
            categories = [categories]
        year = item.get("year")
        try:
            year = int(year) if year is not None else None
        except (TypeError, ValueError):
            year = None
        limitation_hint = str(
            item.get("limitations") or item.get("limitations_note")
            or item.get("limitation") or ""
        ).strip()
        papers.append({
            "id": pid,
            "cite_key": f"@{pid}",
            "title": title,
            "authors": [str(a) for a in authors],
            "year": year,
            "venue": str(item.get("venue") or "arXiv"),
            "url": str(item.get("url") or ""),
            "arxiv_id": str(item.get("arxiv_id") or ""),
            "doi": str(item.get("doi") or ""),
            "categories": [str(c) for c in categories],
            "abstract": abstract,
            "limitation_hint": limitation_hint or None,
            "source": str(item.get("source") or "user-supplied"),
        })
    if len(papers) < 2:
        raise SystemExit("at least two valid papers are required")
    return papers


def paper_verification(paper: Dict[str, Any], source_mode: str) -> Dict[str, Any]:
    if source_mode == "local-arxiv":
        return {
            "status": "local-arxiv-metadata",
            "layers_passed": ["local-open-arxiv-metadata"],
            "layers_failed": [],
            "note": "Matched local Open arXiv metadata. No live arXiv/CrossRef/S2 API verification was performed.",
        }
    return {
        "status": "provided",
        "layers_passed": ["user-supplied"],
        "layers_failed": [],
        "note": "Supplied by the user. Not independently verified by this reduced idea-stage skill; verify before citing.",
    }


def recency_ratio(papers: Sequence[Dict[str, Any]]) -> float:
    current = datetime.now().year
    recent = [p for p in papers if p.get("year") and int(p["year"]) >= current - 2]
    return round(len(recent) / len(papers), 3) if papers else 0.0


# ---------------------------------------------------------------------------
# Note extraction (dry-run: extractive; live: model rewrite with fallback)
# ---------------------------------------------------------------------------
NEGATIVE_LIMITATION_RE = re.compile(
    r"(?i)\b(underperform|fail(?:s|ed|ure)?|suffer(?:s|ed)?|limited|limitation|"
    r"bottle-?necked|bottleneck|expensive|costly|overhead|cannot|do not|does not|not evaluated|"
    r"not tested|lack of|trade-?off|struggle(?:s|d)?|degrad(?:e|es|ed)|"
    r"remains?\s+(?:unclear|challenging|open|limited|unaddressed|difficult|unknown)|"
    r"open problem|constrain(?:s|ed)?|restricted)\b"
)


def is_limitation_sentence(text: str) -> bool:
    s = (text or "").strip()
    if re.match(r"(?i)^(to address|building on|by applying|by varying|we propose|"
                r"we introduce|we present|we design|we develop|we show|we find|"
                r"we observe|this work describes|motivation\s*[:：]|background\s*[:：])", s):
        return False
    if (re.search(r"(?i)\blimited\s+(?:finite-state|memory|resources?|budget|data|compute|context)\b", s)
            and not re.search(r"(?i)(cannot|does not|do not|fail|suffer|however|but|only|"
                             r"restricted|constrain)", s)):
        return False
    return bool(NEGATIVE_LIMITATION_RE.search(s))


def extract_note_fields(paper: Dict[str, Any]) -> Dict[str, Any]:
    abstract = paper["abstract"]
    ss = split_sentences(abstract)
    if not ss:
        ss = [abstract]
    method_cues = ["we propose", "we introduce", "we present", "we develop",
                   "we design", "we use", "we employ", "we build", "this work",
                   "we derive", "we combine", "we study"]
    finding_cues = ["outperform", "achieve", "show", "demonstrate", "results",
                    "improve", "enable", "reduce", "speedup", "competitive"]
    problem = first_sentence(abstract)
    for s in ss:
        if contains_any(s, ["we study", "we address", "we aim", "problem", "question",
                            "challenge", "bottleneck"]):
            problem = s
            break
    method = ""
    for s in ss:
        if contains_any(s, method_cues):
            method = s
            break
    if not method:
        method = ss[1] if len(ss) > 1 else problem
    finding = ""
    for s in ss:
        if contains_any(s, finding_cues):
            finding = s
            break
    if not finding:
        finding = ss[-1]
    limitation = ""
    limitation_source = "not-stated"
    hint = (paper.get("limitation_hint") or "").strip()
    if hint:
        limitation = hint
        limitation_source = "user-supplied-note"
    else:
        strong_cues = ["however", "limitation", "limited", "future work", "not evaluated",
                       "not tested", "cannot", "does not", "do not", "trade-off", "tradeoff",
                       "open problem", "remains", "restricted", "bottleneck",
                       "underperform", "struggle", "fail", "suffer", "expensive",
                       "memory consumption", "overhead"]
        for s in ss:
            if is_limitation_sentence(s):
                limitation = s
                limitation_source = "extractive"
                break
    if not limitation:
        limitation = UNKNOWN
    return {
        "problem": short(problem, 300),
        "method": short(method, 300),
        "finding": short(finding, 300),
        "limitation": short(limitation, 300),
        "field_sources": {
            "problem": "extractive",
            "method": "extractive",
            "finding": "extractive",
            "limitation": limitation_source,
        },
        "notes_origin": "extractive",
    }


def api_chat(api_base: str, model: str, messages: List[Dict[str, str]],
             max_tokens: int = 320, temperature: float = 0.2,
             timeout: int = 600) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer local-placeholder",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"]


def parse_labelled(text: str) -> Dict[str, str]:
    """Parse a small model's labelled or 'The X is ...' formatter output.

    Only labels are parsed; grounding is checked separately by is_grounded().
    """
    labels = {
        "problem": ["problem", "问题"],
        "method": ["method", "方法"],
        "finding": ["finding", "result", "结论", "发现"],
        "limitation": ["limitation", "局限", "限制"],
    }
    out: Dict[str, str] = {}
    raw = text or ""
    # 1) "PROBLEM: ..." / "**PROBLEM:** ..." lines.
    label_re = re.compile(
        r"(?im)^\s*\**\s*(problem|method|finding|result|limitation)\s*\**\s*[:：]\s*(.+?)\s*$"
    )
    for m in label_re.finditer(raw):
        key = m.group(1).lower()
        value = m.group(2).strip().strip("*").strip()
        if not value:
            continue
        for field, aliases in labels.items():
            if key in aliases or any(alias in key for alias in aliases):
                out.setdefault(field, short(value, 300))
                break
    # 2) "The problem is that ..." formatter sentences.
    inline = {
        "problem": r"(?is)\bthe problem is(?: that)?\s+(.+?)(?:\n|$)",
        "method": r"(?is)\bthe method is(?: to)?\s+(.+?)(?:\n|$)",
        "finding": r"(?is)\bthe finding is(?: that)?\s+(.+?)(?:\n|$)",
        "limitation": r"(?is)\bthe limitation is(?: that)?\s+(.+?)(?:\n|$)",
    }
    for field, pattern in inline.items():
        m = re.search(pattern, raw)
        if m and field not in out:
            out[field] = short(m.group(1).strip().strip("*"), 300)
    return out


def _cjk_grounded(value: str, source_low: str, min_ratio: float) -> bool:
    """Character-bigram overlap for Chinese, where whitespace tokenization fails."""
    pairs: List[str] = []
    for run in re.findall(r"[\u3400-\u9fff]{2,}", value or ""):
        pairs.extend(run[i:i + 2] for i in range(len(run) - 1))
    if len(pairs) < 5:
        return False
    hits = sum(1 for pair in pairs if pair in source_low)
    return hits >= 3 and hits / len(pairs) >= min_ratio


def is_grounded(value: str, source: str, min_ratio: float = 0.5) -> bool:
    """Reject a live field whose content words do not come from the source text."""
    source_low = (source or "").lower()
    terms = [t for t in tokenize(value) if len(t) > 3]
    latin_ok = False
    if terms:
        hits = sum(1 for t in terms if t in source_low)
        latin_ok = hits >= 2 and hits / len(terms) >= min_ratio
    return latin_ok or _cjk_grounded(value, source_low, min_ratio)


LIVE_SYSTEM = (
    "You are a grounded literature formatter. Use only the supplied title and "
    "abstract. Do not add facts, numbers, venues, or related work. If a field is "
    "absent, write exactly: not stated in supplied abstract. Answer in English, "
    "one short line per field."
)


def live_note(paper: Dict[str, Any], api_base: str, model: str) -> Dict[str, Any]:
    base = extract_note_fields(paper)
    prompt = (
        "Title: {title}\nAbstract: {abstract}\n\n"
        "Fill this exact template, one short line each, using only the abstract:\n"
        "PROBLEM: \nMETHOD: \nFINDING: \nLIMITATION: \n"
    ).format(title=paper["title"], abstract=paper["abstract"])
    try:
        content = api_chat(api_base, model, [
            {"role": "system", "content": LIVE_SYSTEM},
            {"role": "user", "content": prompt},
        ])
        parsed = parse_labelled(content)
    except Exception as exc:  # noqa: BLE001 - fall back is intentional
        eprint(f"[warn] live note fallback for {paper['id']}: {exc}")
        base["notes_origin"] = "live-fallback"
        base["live_error"] = str(exc)[:240]
        return base
    source = paper["abstract"] + " " + (paper.get("limitation_hint") or "")
    accepted = 0
    rejected: List[str] = []
    for field in ("problem", "method", "finding", "limitation"):
        if field == "limitation" and base["field_sources"].get("limitation") == "user-supplied-note":
            continue
        value = parsed.get(field)
        if not value:
            continue
        if not is_grounded(value, source):
            rejected.append(field)
            continue
        base[field] = value
        base["field_sources"][field] = "live-model"
        accepted += 1
    base["notes_origin"] = "live-model" if accepted else "live-fallback"
    if rejected:
        base["live_rejected_fields"] = rejected
        eprint(f"[warn] {paper['id']}: rejected ungrounded live fields: {', '.join(rejected)}")
    if not accepted:
        eprint(f"[warn] {paper['id']}: no grounded live fields; using extractive baseline")
    return base


def build_notes(papers: Sequence[Dict[str, Any]], mode: str,
                api_base: str, model: str, limit: int = 0) -> List[Dict[str, Any]]:
    notes: List[Dict[str, Any]] = []
    for i, paper in enumerate(papers):
        if mode == "live" and (limit <= 0 or i < limit):
            note = live_note(paper, api_base, model)
        else:
            note = extract_note_fields(paper)
        note.update({
            "id": paper["id"],
            "citation": f"[{paper['id']}]",
            "evidence_ids": [paper["id"]],
            "title": paper["title"],
            "year": paper.get("year"),
            "venue": paper.get("venue"),
        })
        notes.append(note)
    return notes


# ---------------------------------------------------------------------------
# Stage 1: literature survey
# ---------------------------------------------------------------------------
def paper_record(paper: Dict[str, Any], source_mode: str) -> Dict[str, Any]:
    rec = dict(paper)
    rec["verification"] = paper_verification(paper, source_mode)
    return rec


def build_gaps(notes: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    gaps: List[Dict[str, Any]] = []
    unstated: List[str] = []
    by_id = {n["id"]: n for n in notes}
    for note in notes:
        pid = note["id"]
        lim = note.get("limitation") or UNKNOWN
        if lim and lim != UNKNOWN:
            gtype = classify_gap_type(lim)
            statement = (
                f"{pid} reports the limitation: {lim} No verified method in the "
                "supplied corpus is shown to remove this limitation."
            )
            priority = "high" if contains_any(lim, ["efficien", "scale", "memory",
                                                    "compute", "long", "data"]) else "medium"
            gaps.append({
                "gap_id": "",
                "gap_type": gtype,
                "statement": statement,
                "evidence": [f"@{pid}"],
                "source_paper_ids": [pid],
                "priority": priority,
                "confidence": "stated",
                "origin": "stated_limitation",
                "status": "open",
            })
        else:
            unstated.append(pid)

    if unstated:
        gaps.append({
            "gap_id": "",
            "gap_type": "generalization_blank",
            "statement": (
                f"{' and '.join('@' + i for i in unstated)} do not state a limitation "
                "in the supplied abstracts; their claims remain untested outside the "
                "reported settings. This is one aggregate evidence gap, not proof that "
                "no limitation exists."
            ),
            "evidence": [f"@{i}" for i in unstated],
            "source_paper_ids": unstated,
            "priority": "low",
            "confidence": "evidence-gap",
            "origin": "unstated_limitation",
            "status": "open",
        })

    # Candidate cross-paper connections: method terms of A vs limitation terms of B.
    cross: List[Dict[str, Any]] = []
    for a in notes:
        a_terms = set(key_terms(f"{a.get('method','')} {a.get('finding','')}", 12))
        for b in notes:
            if a["id"] == b["id"]:
                continue
            lim = b.get("limitation") or ""
            if not lim or lim == UNKNOWN:
                continue
            b_terms = set(key_terms(lim, 12))
            overlap = sorted(a_terms & b_terms)
            if len(overlap) >= 2:
                cross.append({
                    "gap_id": "",
                    "gap_type": "method_blank",
                    "statement": (
                        f"The method family of @{a['id']} ({', '.join(overlap[:4])}) has "
                        f"not been evaluated under the limitation reported by @{b['id']}: "
                        f"{lim} This is a candidate connection, not a validated gap."
                    ),
                    "evidence": [f"@{a['id']}", f"@{b['id']}"],
                    "source_paper_ids": [a["id"], b["id"]],
                    "priority": "low",
                    "confidence": "low",
                    "origin": "cross_paper_connection",
                    "status": "open",
                })
    # At most two cross-paper connections keep the report readable.
    gaps.extend(cross[:2])

    # Domain-level cross-paper gap: a shared missing evaluation target.
    npu_ids = [
        n["id"] for n in notes
        if "npu" in (n.get("limitation") or "").lower()
        or "ascend" in (n.get("limitation") or "").lower()
    ]
    if len(npu_ids) >= 2:
        gaps.append({
            "gap_id": "",
            "gap_type": "generalization_blank",
            "statement": (
                f"{' and '.join('@' + i for i in npu_ids)} do not evaluate on Ascend NPU; "
                "cross-hardware generalization of their reported results is unverified. "
                "This is a shared missing evaluation target, not a validated performance gap."
            ),
            "evidence": [f"@{i}" for i in npu_ids],
            "source_paper_ids": npu_ids,
            "priority": "high",
            "confidence": "stated",
            "origin": "cross_paper_connection",
            "status": "open",
        })

    # Deduplicate by normalized statement, assign GAP-xx ids.
    seen: set = set()
    unique: List[Dict[str, Any]] = []
    for gap in gaps:
        norm = re.sub(r"\W+", " ", gap["statement"].lower()).strip()
        if norm in seen:
            continue
        seen.add(norm)
        unique.append(gap)
    for idx, gap in enumerate(unique, 1):
        gap["gap_id"] = f"GAP-{idx:02d}"
        text = gap["statement"] + " " + " ".join(gap["evidence"])
        gap["anchor_terms"] = key_terms(text, 8)
        gap["anchor_question"] = anchor_question(gap)
        gap["suggested_perspectives"] = suggested_perspectives(gap["gap_type"])
    return unique


def landscape_markdown(direction: str, papers: Sequence[Dict[str, Any]],
                       notes: Sequence[Dict[str, Any]],
                       gaps: Sequence[Dict[str, Any]], source_mode: str) -> str:
    years = [p["year"] for p in papers if p.get("year")]
    ratio = recency_ratio(papers)
    lines: List[str] = []
    lines.append(f"# Landscape Report — {direction}")
    lines.append("")
    lines.append("> Broad-wave survey produced by the reduced SciForge idea-stage skill. "
                 "The 0.8B model is a grounded formatter/extractor; human review is required. "
                 "No novelty judgment is made here.")
    lines.append("")
    lines.append("## Corpus and verification")
    lines.append("")
    lines.append(f"- Papers: {len(papers)}")
    lines.append(f"- Source mode: `{source_mode}`")
    lines.append(f"- Years: {min(years) if years else 'unknown'}–{max(years) if years else 'unknown'}")
    lines.append(f"- Recency ratio (last 2 years): {ratio:.0%}")
    lines.append("- Verification: provided or local-metadata only; the 3-layer live "
                 "arXiv/CrossRef/Semantic Scholar protocol is out of scope for this reduced skill.")
    lines.append("")
    lines.append("## Sub-direction clusters")
    lines.append("")
    buckets = {
        "Efficiency and systems": ["efficien", "memory", "compute", "parallel", "system",
                                   "throughput", "scaling", "speed"],
        "Modelling and architecture": ["attention", "architecture", "model", "network",
                                       "state", "representation", "training"],
        "Evaluation and data": ["benchmark", "dataset", "evaluation", "metric", "data"],
        "Applications and grounding": ["vision", "language", "video", "document",
                                       "grounding", "agent"],
    }
    assigned: Dict[str, List[str]] = {k: [] for k in buckets}
    for paper in papers:
        text = (paper["title"] + " " + paper["abstract"]).lower()
        best = max(buckets, key=lambda k: sum(text.count(t) for t in buckets[k]))
        assigned[best].append(f"{paper['id']} — {paper['title']}")
    for bucket, items in assigned.items():
        lines.append(f"### {bucket}")
        lines.append("")
        if items:
            for item in items:
                lines.append(f"- {item}")
        else:
            lines.append("- (none in the supplied set)")
        lines.append("")
    lines.append("## Methodology families")
    lines.append("")
    lines.append("| Paper | Family (rule-based) | Basis |")
    lines.append("|-------|---------------------|-------|")
    for paper in papers:
        text = (paper["abstract"] + " " + paper["title"]).lower()
        if contains_any(text, ["derive", "theorem", "proof", "bound"]):
            family, basis = "theoretical", "derivation/proof cues"
        elif contains_any(text, ["benchmark", "dataset", "experiment", "evaluate"]):
            family, basis = "empirical", "benchmark/experiment cues"
        elif contains_any(text, ["system", "implementation", "parallel", "kernel"]):
            family, basis = "systems", "implementation cues"
        else:
            family, basis = "computational", "model/computation cues"
        lines.append(f"| {paper['id']} | {family} | {basis} |")
    lines.append("")
    lines.append("## Timeline")
    lines.append("")
    lines.append("| Year | Papers |")
    lines.append("|------|--------|")
    for year in sorted({p.get("year") for p in papers if p.get("year")}):
        ids = [p["id"] for p in papers if p.get("year") == year]
        lines.append(f"| {year} | {', '.join(ids)} |")
    lines.append("")
    lines.append("## Per-paper notes")
    lines.append("")
    lines.append("| ID | Title | Problem | Method | Finding | Limitation |")
    lines.append("|----|-------|---------|--------|---------|------------|")
    for note in notes:
        lines.append("| {id} | {title} | {problem} | {method} | {finding} | {lim} |".format(
            id=note["id"], title=md_cell(note["title"]), problem=md_cell(note["problem"]),
            method=md_cell(note["method"]), finding=md_cell(note["finding"]),
            lim=md_cell(note["limitation"])))
    lines.append("")
    lines.append("## Gap identification")
    lines.append("")
    lines.append("The machine-anchored list is `literature/GAP_REPORT.md`; the two must agree.")
    lines.append("")
    lines.append("| gap-id | gap_type | statement | evidence | priority |")
    lines.append("|--------|----------|-----------|----------|----------|")
    for gap in gaps:
        lines.append(f"| {gap['gap_id']} | {gap['gap_type']} | {md_cell(gap['statement'])} | "
                     f"{', '.join(gap['evidence'])} | {gap['priority']} |")
    lines.append("")
    lines.append("## Coverage and caveats")
    lines.append("")
    lines.append("- Gaps derived from `unstated_limitation` are evidence gaps, not claims that no limitation exists.")
    lines.append("- `cross_paper_connection` gaps are low-confidence lexical candidates, not validated findings.")
    lines.append("- No novelty, truth, or feasibility claim is made by this report.")
    lines.append("- The 0.8B model must not be used as the sole source of a citation or a research claim.")
    lines.append("")
    return "\n".join(lines)


def gap_report_markdown(direction: str, gaps: Sequence[Dict[str, Any]]) -> str:
    lines: List[str] = []
    lines.append(f"# GAP_REPORT — {direction}")
    lines.append("")
    lines.append("> Broad-wave gap list. Every gap carries at least one verified cite key from "
                 "`literature/verified_papers.json`. The 0.8B model is a grounded formatter; "
                 "human review is required before any gap is treated as established.")
    lines.append("")
    lines.append("| gap-id | gap_type | statement | evidence (cite keys) | priority | confidence |")
    lines.append("|--------|----------|-----------|----------------------|----------|------------|")
    for gap in gaps:
        lines.append(f"| {gap['gap_id']} | {gap['gap_type']} | {md_cell(gap['statement'])} | "
                     f"{', '.join(gap['evidence'])} | {gap['priority']} | {gap['confidence']} |")
    lines.append("")
    lines.append("## Gap details")
    lines.append("")
    for gap in gaps:
        lines.append(f"### {gap['gap_id']} — {gap['gap_type']}")
        lines.append("")
        lines.append(f"- Statement: {gap['statement']}")
        lines.append(f"- Evidence: {', '.join(gap['evidence'])}")
        lines.append(f"- Priority: {gap['priority']}")
        lines.append(f"- Confidence: {gap['confidence']} ({gap['origin']})")
        lines.append(f"- Anchor question: {gap.get('anchor_question', '')}")
        lines.append(f"- Suggested perspectives: {', '.join(gap.get('suggested_perspectives', []))}")
        lines.append(f"- Status: {gap['status']}")
        lines.append("")
    lines.append("## Evidence discipline")
    lines.append("")
    lines.append("- `contradiction`, `unsolved_node`, `method_blank`, `data_blank`, and "
                 "`generalization_blank` follow the SciForge gap-type vocabulary.")
    lines.append("- `unstated_limitation` is an evidence gap; it is not proof that no limitation exists.")
    lines.append("- `cross_paper_connection` is a low-confidence lexical candidate, not a validated gap.")
    lines.append("- No gap may rest on an unverified or absent paper; evidence keys must resolve to "
                 "`verified_papers.json`.")
    lines.append("")
    return "\n".join(lines)


def stage_lit_survey(papers_path: Path, out_dir: Path, direction: str,
                     mode: str, api_base: str, model: str, limit: int,
                     source_mode: str = "provided") -> Dict[str, Any]:
    papers = load_papers(papers_path)
    notes = build_notes(papers, mode, api_base, model, limit)
    gaps = build_gaps(notes)
    lit = out_dir / "literature"
    lit.mkdir(parents=True, exist_ok=True)

    verified = {
        "schema_version": "1.1",
        "generated_at": now_iso(),
        "problem_anchor": direction,
        "source_mode": source_mode,
        "verification_policy": (
            "Reduced idea-stage: papers are user-supplied or matched to local Open arXiv "
            "metadata. The live 3-layer arXiv/CrossRef/Semantic Scholar verification protocol "
            "is not executed. Verify every citation before use."
        ),
        "recency_ratio_last_2y": recency_ratio(papers),
        "papers": [paper_record(p, source_mode) for p in papers],
    }
    write_json(lit / "verified_papers.json", verified)
    write_json(lit / "paper_notes.json", {
        "schema_version": SCHEMA_VERSION,
        "generated_at": now_iso(),
        "mode": mode,
        "papers": notes,
    })
    write_json(lit / "gaps.json", {
        "schema_version": SCHEMA_VERSION,
        "generated_at": now_iso(),
        "problem_anchor": direction,
        "gaps": gaps,
    })
    write_text(lit / "landscape_report.md",
               landscape_markdown(direction, papers, notes, gaps, source_mode))
    write_text(lit / "GAP_REPORT.md", gap_report_markdown(direction, gaps))
    log_lines = [
        "# VERIFICATION_LOG",
        "",
        f"- Generated: {now_iso()}",
        f"- Source mode: `{source_mode}`",
        "- Policy: reduced idea-stage; no live 3-layer API verification.",
        "",
        "| Paper | Status | Layers passed | Note |",
        "|-------|--------|---------------|------|",
    ]
    for paper in verified["papers"]:
        ver = paper["verification"]
        log_lines.append(f"| {paper['id']} | {ver['status']} | "
                         f"{', '.join(ver['layers_passed']) or '-'} | {md_cell(ver['note'])} |")
    log_lines.append("")
    write_text(lit / "VERIFICATION_LOG.md", "\n".join(log_lines))
    live_notes = sum(1 for n in notes if n.get("notes_origin") == "live-model")
    return {
        "papers": len(papers),
        "notes": len(notes),
        "live_model_notes": live_notes,
        "live_fallback_notes": (len(notes) - live_notes) if mode == "live" else 0,
        "gaps": len(gaps),
        "recency_ratio": verified["recency_ratio_last_2y"],
        "mode": mode,
    }


# ---------------------------------------------------------------------------
# Stage 2: gap refinement / anchors
# ---------------------------------------------------------------------------
def stage_gap(workspace: Path, direction: Optional[str]) -> Dict[str, Any]:
    lit = workspace / "literature"
    gaps_doc = read_json(lit / "gaps.json")
    papers_doc = read_json(lit / "verified_papers.json")
    direction = direction or gaps_doc.get("problem_anchor") or DEFAULT_DIRECTION
    paper_ids = {p["id"] for p in papers_doc.get("papers", [])}
    gaps = gaps_doc.get("gaps", [])
    seen: set = set()
    refined: List[Dict[str, Any]] = []
    for gap in gaps:
        evidence = [e for e in gap.get("evidence", []) if e.lstrip("@") in paper_ids]
        if not evidence:
            eprint(f"[warn] drop {gap.get('gap_id')}: no verifiable evidence")
            continue
        norm = re.sub(r"\W+", " ", gap.get("statement", "").lower()).strip()
        if norm in seen:
            continue
        seen.add(norm)
        gap = dict(gap)
        gap["evidence"] = evidence
        gap["source_paper_ids"] = [e.lstrip("@") for e in evidence]
        gap["anchor_terms"] = key_terms(gap["statement"] + " " + " ".join(evidence), 8)
        gap["anchor_question"] = anchor_question(gap)
        gap["suggested_perspectives"] = suggested_perspectives(gap["gap_type"])
        gap["status"] = "open"
        refined.append(gap)
    for idx, gap in enumerate(refined, 1):
        gap["gap_id"] = f"GAP-{idx:02d}"
    anchors = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": now_iso(),
        "problem_anchor": direction,
        "policy": "Anchor ids are mechanical links from idea nodes to GAP_REPORT rows; "
                  "they are not novelty or truth claims.",
        "gaps": refined,
    }
    write_json(lit / "GAP_ANCHORS.json", anchors)
    write_json(lit / "gaps.json", {
        "schema_version": SCHEMA_VERSION,
        "generated_at": now_iso(),
        "problem_anchor": direction,
        "gaps": refined,
    })
    write_text(lit / "GAP_REPORT.md", gap_report_markdown(direction, refined))
    return {"gaps": len(refined), "gap_ids": [g["gap_id"] for g in refined]}


# ---------------------------------------------------------------------------
# Stage 2b: evidence table + cross-paper limitation/mechanism matches
# ---------------------------------------------------------------------------
STRONG_LIMITATION_CUES = [
    "however", "limitation", "limited", "remains", "remain", "trade-off", "tradeoff",
    "future work", "not evaluated", "not tested", "cannot", "does not", "do not",
    "restricted", "constrain", "bottleneck", "expensive", "open problem", "unclear",
    "suffer", "fail", "underperform", "struggle", "costly", "overhead", "degrade",
]
MECHANISM_CUES = [
    "we propose", "we introduce", "we present", "we develop", "we design", "we use",
    "we employ", "we build", "we derive", "we combine", "we study", "this work",
    "our method", "our approach", "algorithm", "architecture", "mechanism", "update rule",
    "training", "kernel", "cache", "routing", "distillation", "quantization",
]
RESULT_CUES = [
    "outperform", "achieve", "show", "demonstrate", "results", "improve", "enable",
    "reduce", "speedup", "competitive", "gain", "accuracy", "perplexity", "recall",
]
SETTING_RE = re.compile(
    r"\b(\d+(?:\.\d+)?\s?(?:B|M|K|k|billion|million)\b|"
    r"\d+(?:\.\d+)?\s?(?:tokens?|layers?|heads?|GPUs?|NPUs?|chips?|hours?)\b|"
    r"\b(?:context|sequence|window)\s+(?:length|size)?\s*of?\s*\d+[\d,kK]*|"
    r"\b\d+[\d,]*\s*(?:tokens?|samples?|images?|documents?)\b)", re.I)
METRIC_VOCAB = [
    ("perplexity", "困惑度"), ("retrieval", "检索"), ("recall", "召回率"), ("accuracy", "准确率"),
    ("latency", "延迟"), ("throughput", "吞吐"), ("tokens/s", "tokens/s"),
    ("memory", "内存"), ("speedup", "加速比"), ("f1", "F1"),
    ("rouge-l", "ROUGE-L"), ("bleu", "BLEU"), ("cider", "CIDEr"), ("loss", "损失"),
]
CJK_RE = re.compile(r"[㐀-鿿]")
TEMPLATE_TITLE_CUES = [
    "derive the stability condition", "characterize when", "quantify the",
    "probe the", "re-evaluate", "measure the failure modes", "gate–delta co-scheduling",
    "speculative bridge", "cross-domain probe", "joint study:",
]


def detect_language(text: str) -> str:
    value = text or ""
    cjk = len(CJK_RE.findall(value))
    latin = len(re.findall(r"[A-Za-z]", value))
    return "zh" if cjk >= 4 and cjk >= 0.2 * max(1, latin) else "en"


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _has_number(text: str) -> bool:
    return bool(re.search(r"\b\d+(?:\.\d+)?\b", text or ""))


def _metric_in(text: str) -> Tuple[str, str]:
    low = (text or "").lower()
    for en, zh in METRIC_VOCAB:
        if en in low:
            return en, zh
    return "the reported metric", "报告指标"


def _method_name(paper: Dict[str, Any]) -> str:
    title = str(paper.get("title", "")).strip()
    abstract = str(paper.get("abstract", ""))
    patterns = [
        (title, r"^([A-Z][A-Za-z0-9\- ]{2,40})\s*:"),
        (abstract, r"(?:We|we)\s+(?:propose|introduce|present|develop|design)\s+([A-Z][A-Za-z0-9\-]+)"),
        (title, r"\(([A-Z][A-Za-z0-9\-]{2,})\)"),
        (abstract, r"\(([A-Z][A-Za-z0-9\-]{2,})\)"),
        (abstract, r"[Aa]rchitecture,?\s+([A-Z][A-Za-z0-9\-]+(?:\s+[A-Z][A-Za-z0-9\-]+)?)"),
    ]
    for source, pattern in patterns:
        m = re.search(pattern, source)
        if m:
            name = m.group(1).strip()
            if len(name.split()) <= 4:
                return name
    head = title.split(":")[0].strip()
    words = head.split()
    return " ".join(words[:3]) if words else "the method"


def _limitation_phrase(text: str) -> str:
    s = _norm_text(text)
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"(?i)^(motivation|problem|background|introduction|results?|"
               r"discussion|conclusion)\s*[:：]\s*", "", s)
    s = re.sub(r"(?i)^(however|but|yet|still|moreover|in addition|while|although|though)"
               r"[,\s]+", "", s)
    s = re.sub(r"(?i)^(existing methods?|recent (?:work|methods?)|these models?)\s+"
               r"(often\s+)?(suffer|struggle|fail)\s+(from|at|to)\s+", "", s)
    s = s.rstrip(".")
    patterns = [
        r"(?i)(?:suffer|struggle|fail)(?:s|ed)?\s+(?:from|at|to)\s+([^.;]+)",
        r"(?i)(?:do not|does not|did not)\s+(?:provide|report|evaluate|test|address)\s+([^.;]+)",
        r"(?i)([^.;]*?)\s+causes?\s+([^.;]+)",
        r"(?i)trading off\s+([^,.;]+)",
        r"(?i)(?:provide|provides|yield|yields|produce|produces)\s+([^.;]+)",
        r"(?i)(?:bottle-?necked|limited|constrained|hindered)\s+(?:during\s+[^,]+\s+)?by\s+([^.;]+)",
        r"(?i)(?:especially\s+)?on\s+(tasks?\s+that\s+require\s+[^.;]+)",
        r"(?i)(?:struggle|struggles|fail|fails)\s+(?:at|on|to)\s+([^.;]+)",
        r"(?i)(?:trade-?off|tension)\s+between\s+([^.;]+)",
        r"(?i)(?:lack of|absence of|without)\s+([^.;]+)",
        r"(?i)(?:limited|restricted)\s+(?:to|by)\s+([^.;]+)",
        r"(?i)(performance in [^,;.]+)\s+(?:has|have)\s+been\s+limited",
        r"(?i)underperform(?:s)?\s+([^.;]+)",
    ]
    for pattern in patterns:
        m = re.search(pattern, s)
        if m:
            phrase = (m.group(m.lastindex) if m.lastindex and m.lastindex > 1
                      else m.group(1)).strip(" ,;.)]")
            phrase = re.sub(r"^[\)\],;:]+\s*", "", phrase)
            phrase = re.sub(r"^([A-Za-z0-9-]+)\)\s*", r"\1 ", phrase)
            phrase = re.split(r"(?i)\s+remains?\s+", phrase)[0]
            phrase = re.split(r"(?i)\s+to\s+(?:reduce|improve|enable|address|make|achieve)\s+", phrase)[0]
            phrase = re.split(r"(?i)\s+that\s+(?:are|is|often|can|may|remain|do|does|have|has)\b", phrase)[0]
            words = phrase.split()
            if len(words) > 12:
                phrase = " ".join(words[:12])
            return phrase
    clauses = [c.strip() for c in re.split(r",\s*", s) if c.strip()]
    if len(clauses) > 1:
        scored = sorted(clauses, key=lambda c: sum(1 for cue in STRONG_LIMITATION_CUES
                                                   if cue in c.lower()), reverse=True)
        s = scored[0] if scored else s
    s = re.split(r"(?i)\s+remains?\s+", s)[0]
    s = re.split(r"(?i)\s+to\s+(?:reduce|improve|enable|address|make|achieve)\s+", s)[0]
    s = re.split(r"(?i)\s+that\s+(?:are|is|often|can|may|remain|do|does|have|has)\b", s)[0]
    s = re.sub(r"^[\)\],;:]+\s*", "", s)
    s = re.sub(r"^([A-Za-z0-9-]+)\)\s*", r"\1 ", s)
    s = re.sub(r"(?i)^(their|its|the|an?)\s+", "", s)
    words = s.split()
    if len(words) > 12:
        s = " ".join(words[:12])
    return s


GENERIC_MECHANISM_PHRASES = {
    "two parameters", "these mechanisms", "attention", "memory", "routing",
    "kernel", "distillation", "quantization", "loss",
}


def _mechanism_phrase(text: str) -> str:
    low = (text or "").lower()
    terms: List[str] = []
    if "gating" in low:
        terms.append("gating")
    if "delta rule" in low or "delta update" in low:
        terms.append("delta-rule update")
    if "sliding window" in low:
        terms.append("linear + sliding-window attention" if "linear" in low
                     else "sliding-window attention")
    elif "sparse" in low and "linear" in low:
        terms.append("sparse + linear attention")
    elif "hybrid" in low and "linear attention" in low:
        terms.append("hybrid linear attention")
    elif "linear attention" in low:
        terms.append("linear attention")
    if "cross-layer" in low:
        terms.append("cross-layer routing")
    if "selective ssms" in low or "selective state space" in low:
        terms.append("selective state-space")
    if "recurrent state" in low:
        terms.append("recurrent state")
    if "kv cache" in low or "kv-cache" in low:
        terms.append("KV cache")
    for needle, label in (
        ("io-aware algorithm", "IO-aware algorithms"),
        ("hardware-efficient algorithm", "hardware-efficient algorithm"),
        ("hardware-aware parallel algorithm", "hardware-aware parallel algorithm"),
        ("parallel training algorithm", "parallel training algorithm"),
        ("distillation", "distillation"), ("quantization", "quantization"),
        ("routing", "routing"), ("kernel", "kernel"),
    ):
        if needle in low and not any(label in term for term in terms):
            terms.append(label)
    if not terms:
        m = re.search(
            r"(?i)(?:we (?:develop|design|propose|introduce|present)|this work describes)\s+"
            r"([^,;.]{3,70})", text or "")
        if m:
            phrase = re.split(
                r"(?i)\s+(?:that|which|for|into|to enable|to address|to reduce|to improve)\s+",
                m.group(1))[0]
            phrase = re.sub(r"(?i)^(?:a|an|the)\s+", "", phrase).strip(" ,;.")
            if "approximate attention" in phrase.lower():
                return "approximate attention"
            named = re.search(r"(?i)\bnamed\s+([A-Z][A-Za-z0-9\-]+)", phrase)
            if named:
                return named.group(1)
            phrase = " ".join(phrase.split()[:6])
            if phrase:
                return phrase
        return ""
    return " + ".join(terms[:3])


def _setting_phrase(text: str) -> str:
    s = _norm_text(text)
    s = re.split(r"(?i)\s+and\s+(?:show|find|demonstrate|observe)\b", s)[0]
    s = s.rstrip(".;")
    if len(s) > 180:
        s = s[:180].rsplit(" ", 1)[0]
    return s


def extract_evidence_table(papers: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    table: List[Dict[str, Any]] = []
    for paper in papers:
        ss = split_sentences(paper.get("abstract", ""))
        limitations, mechanisms, results, settings = [], [], [], []
        seen_lim, seen_mech, seen_res, seen_set = set(), set(), set(), set()

        def add(bucket, seen, text, index):
            key = _norm_text(text).lower()
            if key and key not in seen and len(bucket) < 5:
                seen.add(key)
                bucket.append({"text": _norm_text(text), "sentence_index": index})

        for i, s in enumerate(ss):
            low = s.lower()
            if is_limitation_sentence(s):
                add(limitations, seen_lim, s, i)
            strong_mech = any(cue in low for cue in (
                "we propose", "we introduce", "we present", "we develop", "we design",
                "we describe", "this work", "our proposed", "building on this insight",
                "we combine", "we construct", "we integrate", "we further enhance",
                "we observe"))
            if (strong_mech and not low.startswith("however")
                    and "http" not in low and "code for this work" not in low
                    and not low.startswith("in this work, we explore")):
                add(mechanisms, seen_mech, s, i)
            if _has_number(s) and contains_any(low, RESULT_CUES):
                add(results, seen_res, s, i)
            starts_setting = bool(re.match(
                r"(?i)^(we (?:train|use|evaluate|build|run|conduct|experiment)|"
                r"experiments? on|for (?:training|evaluation))", s))
            setting_cue = starts_setting
            result_like = contains_any(low, ("outperform", "matches", "show that",
                                             "we find", "we show", "achieve"))
            if (SETTING_RE.search(s) and setting_cue
                    and (starts_setting or not result_like)):
                add(settings, seen_set, s, i)
        metrics = [en for en, _ in METRIC_VOCAB
                   if en in (paper.get("title", "") + " " + paper.get("abstract", "")).lower()]
        table.append({
            "paper_id": paper["id"],
            "doi": paper.get("doi") or None,
            "title": paper.get("title", ""),
            "method_name": _method_name(paper),
            "categories": paper.get("categories") or [],
            "limitations": limitations,
            "mechanisms": mechanisms,
            "results": results,
            "settings": settings,
            "metrics": metrics,
            "terms": key_terms(paper.get("title", "") + " " + paper.get("abstract", ""), 12),
        })
    return table


def stage_evidence(workspace: Path) -> Dict[str, Any]:
    lit = workspace / "literature"
    papers_doc = read_json(lit / "verified_papers.json")
    papers = papers_doc.get("papers", [])
    direction = papers_doc.get("problem_anchor", DEFAULT_DIRECTION)
    table = extract_evidence_table(papers)
    doc = {
        "schema_version": "1.0",
        "generated_at": now_iso(),
        "problem_anchor": direction,
        "language": detect_language(direction),
        "extraction_policy": (
            "Every span below is copied from the supplied abstract. No model and no "
            "external retrieval were used. Empty lists mean the abstract did not expose "
            "that span type."
        ),
        "papers": table,
    }
    write_json(lit / "EVIDENCE_TABLE.json", doc)
    lines = [
        "# EVIDENCE_TABLE — verbatim spans from the supplied abstracts",
        "",
        "> All quotes are extracted by sentence rules from `verified_papers.json`. "
        "No model generated these spans.",
        "",
        "| Paper | Method | Limitations | Mechanisms | Metrics | Settings |",
        "|-------|--------|-------------|------------|---------|----------|",
    ]
    for row in table:
        lines.append(f"| {row['paper_id']} | {md_cell(row['method_name'])} | "
                     f"{len(row['limitations'])} | {len(row['mechanisms'])} | "
                     f"{', '.join(row['metrics']) or '—'} | {len(row['settings'])} |")
    lines.append("")
    for row in table:
        lines.append(f"## {row['paper_id']} — {row['title']}")
        lines.append("")
        if row["doi"]:
            lines.append(f"- DOI: `{row['doi']}`")
        if row["limitations"]:
            lines.append("- Limitation spans:")
            for span in row["limitations"]:
                lines.append(f"  - “{span['text']}”")
        if row["mechanisms"]:
            lines.append("- Mechanism spans:")
            for span in row["mechanisms"]:
                lines.append(f"  - “{span['text']}”")
        if row["settings"]:
            lines.append("- Setting spans:")
            for span in row["settings"]:
                lines.append(f"  - “{span['text']}”")
        lines.append("")
    write_text(lit / "EVIDENCE_TABLE.md", "\n".join(lines))
    return {"papers": len(table),
            "limitations": sum(len(r["limitations"]) for r in table),
            "mechanisms": sum(len(r["mechanisms"]) for r in table),
            "settings": sum(len(r["settings"]) for r in table)}


def _best_sentence(candidates: Sequence[Dict[str, Any]], snippet: str) -> Optional[Dict[str, Any]]:
    if not candidates:
        return None
    norm = _norm_text(snippet).lower()
    for row in candidates:
        if norm and norm in _norm_text(row["text"]).lower():
            return row
    snippet_terms = set(key_terms(snippet, 12))
    return max(candidates, key=lambda row: len(snippet_terms & set(key_terms(row["text"], 12))))


def _gap_limitation(gap: Dict[str, Any], record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    statement = gap.get("statement", "")
    match = re.search(r"reports the limitation:\s*(.+?)(?:\s+No verified method|\s+This is a|$)",
                      statement, re.S | re.I)
    snippet = _norm_text(match.group(1)) if match else statement
    row = _best_sentence(record.get("limitations", []), snippet)
    if row is None:
        return None
    text = row["text"]
    return {
        "paper_id": record["paper_id"],
        "doi": record.get("doi"),
        "title": record.get("title", ""),
        "method_name": record.get("method_name", ""),
        "text": text,
    }


def build_matches(table: Sequence[Dict[str, Any]],
                  gaps: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_id = {row["paper_id"]: row for row in table}
    matches: List[Dict[str, Any]] = []
    seen_limitations: set = set()
    mech_usage: Counter = Counter()
    for gap in gaps:
        ev = [e.lstrip("@") for e in gap.get("evidence", [])]
        lim_id = next((pid for pid in ev if pid in by_id), None)
        if not lim_id:
            continue
        lim_rec = by_id[lim_id]
        limitation = _gap_limitation(gap, lim_rec)
        if limitation is None:
            continue
        lim_key = _norm_text(limitation["text"]).lower()
        if lim_key in seen_limitations:
            continue
        seen_limitations.add(lim_key)
        lim_terms = set(key_terms(limitation["text"], 14))
        options = []
        fallback_options = []
        lim_low = limitation["text"].lower()
        for other in table:
            if other["paper_id"] == lim_id:
                continue
            # Topic-coherence gate: two papers that share fewer than two
            # content terms are not a meaningful cross-paper connection.
            common_terms = sorted(set(lim_rec.get("terms", [])) &
                                  set(other.get("terms", [])))
            if len(common_terms) < 2:
                continue
            lim_corpus = _norm_text(
                lim_rec.get("title", "") + " " + " ".join(
                    s["text"] for s in lim_rec.get("limitations", [])
                    + lim_rec.get("mechanisms", []) + lim_rec.get("results", []))).lower()
            for mech in other.get("mechanisms", []):
                phrase = _mechanism_phrase(mech["text"])
                if not phrase or phrase.lower() in GENERIC_MECHANISM_PHRASES:
                    continue
                overlap = sorted(lim_terms & set(key_terms(mech["text"], 14)))
                category_bonus = 0.5 if set(lim_rec.get("metrics", [])) & set(other.get("metrics", [])) else 0.0
                parts = [p.strip() for p in phrase.split(" + ") if p.strip()]
                ratios = []
                for part in parts:
                    toks = [w for w in re.findall(r"[a-z][a-z0-9-]{2,}", part.lower())]
                    if toks:
                        ratios.append(sum(1 for t in toks if t in lim_corpus) / len(toks))
                redundancy = sum(ratios) / len(ratios) if ratios else 0.0
                paper_overlap = len(set(lim_rec.get("terms", [])) & set(other.get("terms", [])))
                relevance = 0.0
                if any(k in lim_low for k in ("retrieval", "recall", "in-context")):
                    if any(k in phrase.lower() for k in ("state", "memory", "attention")):
                        relevance += 1.0
                if any(k in lim_low for k in ("memory", "kv-cache", "kv cache")):
                    if any(k in phrase.lower() for k in ("cache", "state", "memory", "gating")):
                        relevance += 1.0
                score = (0.5 * paper_overlap + len(overlap) + category_bonus
                         + relevance - 3.0 * redundancy
                         - 1.0 * mech_usage[other["paper_id"]])
                item = {
                    "paper": other, "span": mech, "overlap": overlap,
                    "score": score, "redundancy": round(redundancy, 3),
                    "mechanism_phrase": phrase,
                    "coherence_terms": common_terms,
                }
                fallback_options.append(item)
                if redundancy < 0.5:
                    options.append(item)
        if not options:
            options = fallback_options
        strong = [o for o in options if o["score"] >= 1.5]
        if strong:
            options = strong
        elif options:
            options = options[:1]
        options.sort(key=lambda o: (-o["score"], o["paper"]["paper_id"],
                                    o["span"]["sentence_index"]))
        chosen, seen_papers = [], set()
        for option in options:
            pid = option["paper"]["paper_id"]
            if pid in seen_papers:
                continue
            seen_papers.add(pid)
            chosen.append(option)
            mech_usage[pid] += 1
            if len(chosen) >= 2:
                break
        for rank, option in enumerate(chosen, 1):
            mech_rec = option["paper"]
            mech_text = option["span"]["text"]
            metric_en, metric_zh = _metric_in(limitation["text"] + " " + mech_text)
            lim_settings = lim_rec.get("settings", [])
            mech_settings = mech_rec.get("settings", [])
            if lim_settings:
                setting_row = _best_sentence(lim_settings,
                                             limitation["text"] + " " + mech_text)
                setting_pid, setting_doi = lim_id, lim_rec.get("doi")
            else:
                setting_row = _best_sentence(mech_settings,
                                             limitation["text"] + " " + mech_text)
                setting_pid, setting_doi = mech_rec["paper_id"], mech_rec.get("doi")
            setting_text = _setting_phrase(setting_row["text"]) if setting_row else ""
            method_b = mech_rec.get("method_name", "")
            co_mentioned = []
            method_token = next((w for w in tokenize(method_b) if len(w) > 2), "")
            for row in table:
                if row["paper_id"] in (lim_id, mech_rec["paper_id"]):
                    continue
                low = _norm_text(row["title"] + " " + " ".join(
                    s["text"] for s in row.get("limitations", []) + row.get("mechanisms", []))).lower()
                if method_token and method_token in low and any(t in low for t in list(lim_terms)[:4]):
                    co_mentioned.append(row["paper_id"])
            matches.append({
                "match_id": f"M-{gap['gap_id']}-{rank}",
                "gap_id": gap["gap_id"],
                "rank": rank,
                "score": round(float(option["score"]), 3),
                "redundancy": option.get("redundancy", 0.0),
                "overlap_terms": option["overlap"],
                "coherence_terms": option.get("coherence_terms", []),
                "coherence": round(len(option.get("coherence_terms", [])) /
                                   max(1, len(lim_rec.get("terms", []))), 3),
                "limitation": limitation,
                "mechanism": {
                    "paper_id": mech_rec["paper_id"],
                    "doi": mech_rec.get("doi"),
                    "title": mech_rec.get("title", ""),
                    "method_name": method_b,
                    "mechanism_phrase": option.get("mechanism_phrase", ""),
                    "text": mech_text,
                },
                "metric": metric_en,
                "metric_zh": metric_zh,
                "setting": setting_text,
                "setting_paper_id": setting_pid if setting_text else None,
                "setting_doi": setting_doi if setting_text else None,
                "co_mentioned_in": co_mentioned,
                "connection_policy": (
                    "Lexical limitation/mechanism match only. A match is a "
                    "candidate connection, not a validated gap or novelty claim."
                ),
            })
    return matches


def stage_matches(workspace: Path) -> Dict[str, Any]:
    lit = workspace / "literature"
    table = read_json(lit / "EVIDENCE_TABLE.json").get("papers", [])
    gaps_doc = read_json(lit / "gaps.json")
    gaps = gaps_doc.get("gaps", [])
    matches = build_matches(table, gaps)
    doc = {
        "schema_version": "1.0",
        "generated_at": now_iso(),
        "problem_anchor": gaps_doc.get("problem_anchor", DEFAULT_DIRECTION),
        "language": detect_language(gaps_doc.get("problem_anchor", DEFAULT_DIRECTION)),
        "policy": (
            "Each match links one verbatim limitation span to one verbatim mechanism "
            "span. Matching is deterministic lexical overlap plus a shared-metric bonus. "
            "It does not run an experiment and does not prove novelty."
        ),
        "matches": matches,
    }
    write_json(lit / "MATCHES.json", doc)
    lines = [
        "# MATCHES — limitation × mechanism connections",
        "",
        "> Deterministic lexical matches between verbatim spans. A match is a candidate "
        "connection, not a validated gap or a novelty claim.",
        "",
        "| Match | Gap | Limitation paper | Mechanism paper | Overlap | Shared metric |",
        "|-------|-----|------------------|-----------------|---------|---------------|",
    ]
    for m in matches:
        lines.append(
            f"| {m['match_id']} | {m['gap_id']} | {m['limitation']['paper_id']} | "
            f"{m['mechanism']['paper_id']} | {', '.join(m['overlap_terms']) or '—'} | "
            f"{m['metric']} |")
    lines.append("")
    for m in matches:
        lines.append(f"## {m['match_id']} — {m['gap_id']}")
        lines.append("")
        lines.append(f"- Limitation ({m['limitation']['paper_id']}, {m['limitation']['doi']}): "
                     f"“{m['limitation']['text']}”")
        lines.append(f"- Mechanism ({m['mechanism']['paper_id']}, {m['mechanism']['doi']}): "
                     f"“{m['mechanism']['text']}”")
        if m.get("setting"):
            lines.append(f"- Setting span: “{m['setting']}”")
        if m.get("co_mentioned_in"):
            lines.append(f"- Co-mentioned in: {', '.join(m['co_mentioned_in'])}")
        lines.append("")
    write_text(lit / "MATCHES.md", "\n".join(lines))
    return {"matches": len(matches),
            "gaps_with_matches": len({m["gap_id"] for m in matches})}


# ---------------------------------------------------------------------------
# Stage 3: idea discovery (4 perspectives, 8-12 roots, 2-round PUCT DAG, 1-3 final)
# ---------------------------------------------------------------------------
def axis(verdict: str, score: float, reason: str) -> Dict[str, Any]:
    return {"verdict": verdict, "score": round(score, 3), "reason": reason}


def pre_screen(gap_anchor: str) -> Dict[str, Dict[str, Any]]:
    anchored = gap_anchor != "exploratory"
    screens = {
        "novelty": axis("CONSTRAINED", 0.50,
                        "Not verified. Only the supplied corpus was checked; human/literature review required."),
        "feasibility": axis("PASS", 0.75,
                            "Idea-stage text only; no experiment or code execution is proposed here."),
        "relevance": axis("PASS" if anchored else "CONSTRAINED",
                          0.85 if anchored else 0.50,
                          "Directly anchored to a supplied gap." if anchored else
                          "Exploratory slot; relevance is capped and cannot be promoted without human override."),
        "tractability": axis("PASS", 0.80,
                             "No compute is required at the idea stage; tractability is about the proposal, not a run."),
        "data_readiness": axis("CONSTRAINED", 0.60,
                               "Uses the supplied paper metadata only; no new data were collected or verified."),
        "engineering_grounding": axis("PASS", 0.70,
                                      "Output is a proposal document; implementation is deliberately out of scope."),
    }
    composite = sum(AXIS_WEIGHTS[k] * screens[k]["score"] for k in AXES)
    if not anchored:
        composite = min(composite, 0.55)
    screens["_composite"] = {"verdict": "PASS" if composite >= PROMOTE_SCORE else "CONSTRAINED",
                             "score": round(composite, 3),
                             "reason": "Weighted 6-axis mechanical pre-screen; novelty is unverified."}
    return screens



# ---------------------------------------------------------------------------
def _quote(text: str) -> str:
    return f"“{_norm_text(text)}”"


def _doi_text(doi: Optional[str]) -> str:
    return f"DOI {doi}" if doi else "DOI not supplied"


def _zh_spacing(text: str) -> str:
    text = re.sub(r"([A-Za-z0-9\)])([㐀-鿿])", r"\1 \2", text or "")
    return re.sub(r"([㐀-鿿])([A-Za-z])", r"\1 \2", text)


def _field(cand: Dict[str, Any], name: str) -> str:
    loc = cand.get("localized") or {}
    return str(loc.get(name) or cand.get(name) or "")


def evidence_candidate(gap: Dict[str, Any], perspective: str, idx: int,
                       papers: Sequence[Dict[str, Any]], match: Dict[str, Any],
                       language: str = "en") -> Dict[str, Any]:
    """Build one candidate from two verbatim spans.

    The sentence frames are only glue. Every substantive claim, method name,
    metric and setting is either copied from the supplied abstracts or labelled
    as a corpus-level connection; no result or number is invented.
    """
    lim = match["limitation"]
    mech = match["mechanism"]
    lim_id, mech_id = lim["paper_id"], mech["paper_id"]
    lim_text, mech_text = lim["text"], mech["text"]
    lim_title, mech_title = lim["title"], mech["title"]
    method_a = lim.get("method_name") or _method_name({"title": lim_title, "abstract": ""})
    method_b = mech.get("method_name") or _method_name({"title": mech_title, "abstract": ""})
    lim_phrase = _limitation_phrase(lim_text) or "the stated limitation"
    lim_phrase_cap = lim_phrase[:1].upper() + lim_phrase[1:]
    intervention = (match.get("mechanism", {}).get("mechanism_phrase")
                    or _mechanism_phrase(mech_text) or method_b)
    metric_en = match.get("metric") or _metric_in(lim_text + " " + mech_text)[0]
    metric_zh = match.get("metric_zh") or _metric_in(lim_text + " " + mech_text)[1]
    lim_low = lim_text.lower()
    if "kv-cache" in lim_low or "kv cache" in lim_low:
        metric_zh = "KV-cache 内存"
    elif "in-context retrieval" in lim_low:
        metric_zh = "上下文检索"
    setting = _norm_text(match.get("setting") or "")
    setting_short = short(setting, 180) if setting else ""
    co = match.get("co_mentioned_in") or []

    plural = intervention.endswith("s") and not intervention.endswith("ss")
    lim_title = (f"performance on {lim_phrase}"
                 if lim_phrase.lower().startswith("tasks that require") else lim_phrase)
    lim_title_cap = lim_title[:1].upper() + lim_title[1:]
    lim_title_mid = lim_title[:1].lower() + lim_title[1:]
    frames_en = {
        "theoretical": [
            f"{'Do' if plural else 'Does'} {intervention} change {lim_title_mid}?",
            f"When does {intervention} alter {lim_title_mid}?",
            f"{lim_title_cap}: a conditional test of {intervention}",
        ],
        "computational": [
            f"{intervention} for {method_a}: {lim_title_mid}",
            f"What changes when {intervention} is added to {method_a}? {lim_title_mid}",
            f"Adding {intervention} to {method_a}: {lim_title_mid}",
        ],
        "empirical": [
            f"{method_a} vs {intervention}: {lim_title}",
            f"{lim_title_cap} in {method_a} and {intervention}",
            f"Comparing {method_a} and {intervention} on {lim_title_mid}",
        ],
        "qualitative": [
            f"Assumptions behind {lim_title_mid} in {method_a}",
            f"What {intervention} assumes about {lim_title_mid}",
            f"{lim_title_cap}: the assumption behind {method_a}",
        ],
    }
    frames = frames_en.get(perspective, frames_en["empirical"])
    gap_num = int(re.sub(r"\D", "", gap.get("gap_id", "")) or idx)
    title_en = frames[gap_num % len(frames)]

    framing_en = (
        f"Matched comparison of {method_a} and {method_b}. "
        f"Limitation source: {lim_title} ({_doi_text(lim['doi'])}). "
        f"Mechanism source: {mech_title} ({_doi_text(mech['doi'])})."
    )
    insight_en = (
        f"{lim_id} reports verbatim: {_quote(lim_text)} ({_doi_text(lim['doi'])}). "
        f"{mech_id} proposes the mechanism: {_quote(mech_text)} ({_doi_text(mech['doi'])}). "
        "This is a corpus-level connection, not an experiment or a novelty result."
    )
    if co:
        novelty_en = (
            f"{method_b} and the limitation terms co-occur in {', '.join(co)}, but not as a "
            "matched limitation/mechanism test in the supplied corpus. This is a corpus-level "
            "connection, not a verified novelty claim."
        )
    else:
        novelty_en = (
            f"No supplied abstract co-mentions {method_b} and the limitation terms. This is a "
            "corpus-level connection, not a verified novelty claim."
        )
    claim_en = (
        f"Under {('“' + setting_short + '”') if setting_short else 'the reported protocol'}, "
        f"applying {intervention} to {method_a} changes {metric_en} relative to {method_a} alone; "
        f"unchanged {metric_en} at matched compute falsifies the claim."
    )
    mechanism_en = f"{mech_id}: {_quote(mech_text)} ({_doi_text(mech['doi'])})."
    boundary_en = (
        f"The claim covers only {('“' + setting_short + '”') if setting_short else 'the supplied abstracts'}; "
        "no experiment was run by this pipeline."
    )
    experiment_en = (
        f"Re-run {method_a} on the protocol reported by {lim_id} ({_doi_text(lim['doi'])}); "
        f"add the mechanism ({intervention}) from {mech_id}; compare {metric_en} at matched compute and data."
    )
    signal_en = (
        f"A {metric_en} change beyond the variation reported in the source abstracts; no change "
        "means the mechanism does not address the stated limitation."
    )

    localized = None
    if language == "zh":
        frames_zh = {
            "theoretical": [
                f"{intervention} 能否改变 {method_a} 的{metric_zh}？",
                f"{intervention} 何时会改变 {method_a} 的{metric_zh}？",
                f"{method_a}的{metric_zh} 在 {intervention} 下会变吗？",
            ],
            "computational": [
                f"把 {intervention} 用于 {method_a}：{metric_zh}会变吗？",
                f"在 {method_a} 上加入 {intervention}：{metric_zh}的组合检验",
                f"{intervention} × {method_a}：{metric_zh}",
            ],
            "empirical": [
                f"{method_a} vs {intervention}：{metric_zh}",
                f"{method_a}与 {intervention} 的{metric_zh}比较",
                f"比较 {method_a} 与 {intervention} 的{metric_zh}",
            ],
            "qualitative": [
                f"{intervention} 与 {method_a} 的{metric_zh}边界",
                f"{method_a} 的{metric_zh}依赖什么假设？",
                f"{metric_zh}背后的假设：{method_a} 与 {intervention}",
            ],
        }
        zh_frames = frames_zh.get(perspective, frames_zh["empirical"])
        localized = {
            "idea_title": zh_frames[gap_num % len(zh_frames)],
            "framing": (f"匹配比较 {method_a} 与 {method_b}。限制来自 {lim_title} 的"
                        f"{_quote(lim_phrase)}（{_doi_text(lim['doi'])}），机制来自 {mech_title}"
                        f"（{_doi_text(mech['doi'])}）。"),
            "insight": (f"{lim_id} 原文指出：{_quote(lim_text)}（{_doi_text(lim['doi'])}）。"
                        f"{mech_id} 给出的机制是：{_quote(mech_text)}（{_doi_text(mech['doi'])}）。"
                        "这是语料级连接，不是实验结果，也不是新颖性结论。"),
            "novelty_delta": (
                f"{intervention} 与限制相关词在 {', '.join(co)} 中同时出现，但语料中没有把它们作为"
                "限制/机制配对检验。这是语料内的连接，不是经过验证的新颖性结论。"
                if co else
                f"没有摘要同时出现 {intervention} 与限制相关词。这是语料内的连接，不是经过验证的新颖性结论。"
            ),
            "falsifiable_claim": (
                f"在{('“' + setting_short + '”') if setting_short else '原文报告协议'}下，"
                f"把 {intervention} 用于 {method_a}，{metric_zh}应相对 {method_a} 单独运行发生变化；"
                f"若在匹配算力下{metric_zh}无变化，则该断言被推翻。"
            ),
            "mechanism": f"{mech_id} 原文：{_quote(mech_text)}（{_doi_text(mech['doi'])}）。",
            "boundary": (
                f"只覆盖{('“' + setting_short + '”') if setting_short else '所给摘要'}；"
                "本流程没有运行实验。"
            ),
            "minimal_experiment": (
                f"复现 {lim_id} 报告的协议（{_doi_text(lim['doi'])}），加入 {mech_id} 的机制（{intervention}），"
                f"在匹配算力与数据下比较{metric_zh}。"
            ),
            "expected_signal": (
                f"{metric_zh}出现超出原文报告波动的变化；若无变化，说明该机制未触及所述限制。"
            ),
        }
        localized = {k: _zh_spacing(v) for k, v in localized.items()}

    spans = [
        {"paper_id": lim_id, "doi": lim.get("doi"), "role": "limitation", "text": lim_text},
        {"paper_id": mech_id, "doi": mech.get("doi"), "role": "mechanism", "text": mech_text},
    ]
    if setting:
        spans.append({"paper_id": match.get("setting_paper_id") or lim_id,
                      "doi": match.get("setting_doi") or lim.get("doi"),
                      "role": "setting", "text": setting})

    return {
        "id": f"IDEA-{idx:03d}", "perspective": perspective,
        "idea_title": title_en, "framing": framing_en, "gap_anchor": gap["gap_id"],
        "exploratory_justification": None,
        "evidence_ids": [f"@{lim_id}", f"@{mech_id}"],
        "evidence_match_id": match.get("match_id"),
        "evidence_spans": spans,
        "language": language,
        "localized": localized,
        "search_methods": {
            "limitation_method": method_a,
            "mechanism_method": method_b,
            "mechanism_phrase": intervention,
            "match_score": match.get("score"),
            "limitation_phrase": lim_phrase,
            "metric": metric_en,
            "metric_zh": metric_zh,
            "setting": setting_short,
        },
        "insight": insight_en, "novelty_delta": novelty_en,
        "falsifiable_claim": claim_en, "mechanism": mechanism_en,
        "boundary": boundary_en, "minimal_experiment": experiment_en,
        "expected_signal": signal_en,
        "pre_screen": pre_screen(gap["gap_id"]),
        "type_a": {"verdict": "PASS", "checks": {
            "requires_gpu_gb": 0, "requires_packages": [],
            "data_required": "supplied paper metadata only",
            "code_snippet": "", "syntax": "not-applicable"}},
    }


def candidate_from_gap(gap: Dict[str, Any], perspective: str, idx: int,
                       papers: Sequence[Dict[str, Any]] = (),
                       match: Optional[Dict[str, Any]] = None,
                       language: str = "en") -> Dict[str, Any]:
    if match is None:
        raise SystemExit(f"{gap.get('gap_id')}: no limitation/mechanism match; run `matches` first")
    return evidence_candidate(gap, perspective, idx, papers, match, language)


def engineering_grounding(score: float = 0.7) -> Dict[str, Any]:
    def dim(s: int, tier: str, note: str) -> Dict[str, Any]:
        return {"score": s, "tier": tier, "notes": note}
    dims = {
        "compute_footprint": dim(9, "READY", "no experiment at idea stage"),
        "dependency_chain": dim(8, "READY", "stdlib pipeline only"),
        "ai_dev_cycle": dim(7, "READY", "single document pass"),
        "reproducibility_risk": dim(6, "CONSTRAINED", "human review required"),
        "capital_cost": dim(9, "READY", "no additional cost"),
        "code_complexity": dim(8, "READY", "proposal text only"),
        "temporal_maturity": dim(7, "READY", "method is mature"),
        "regulatory_readiness": dim(9, "READY", "no regulated data"),
    }
    avg = round(sum(d["score"] for d in dims.values()) / len(dims), 2)
    dims["eg_average"] = avg
    dims["eg_tier"] = "READY" if avg >= 7 else "CONSTRAINED"
    return dims


def make_dag_node(cand: Dict[str, Any], state: str, score: float, ucb: float,
                  visits: int, parent_ids: Optional[List[str]] = None,
                  pruned_reason: Optional[str] = None,
                  crossover_parents: Optional[List[str]] = None) -> Dict[str, Any]:
    return {
        "id": cand["id"],
        "parent_ids": parent_ids or [],
        "crossover_parents": crossover_parents or [],
        "idea_title": cand["idea_title"],
        "idea_sketch": cand["framing"],
        "discipline": "general",
        "perspective": cand["perspective"],
        "gap_anchor": cand["gap_anchor"],
        "exploratory_justification": cand["exploratory_justification"],
        "state": state,
        "fidelity_scores": {
            "low": {
                "verdict": "promising" if score >= PROMOTE_SCORE else "weak",
                "score": round(score, 3),
                "reason": "2-round PUCT DAG search; novelty unverified.",
                "evaluated_at": now_iso(),
            },
            "mid": None,
            "high": None,
        },
        "ucb_score": round(ucb, 3),
        "visits": visits,
        "data_fit_flags": {
            "scale": "constrained",
            "quality": "constrained",
            "drift_risk": "constrained",
            "density": "supported",
            "structure": "supported",
        },
        "engineering_grounding": engineering_grounding(),
        "children": [],
        "edge_types": {},
        "pre_screen": cand["pre_screen"],
        "type_a": cand["type_a"],
        "insight": cand["insight"],
        "novelty_delta": cand["novelty_delta"],
        "falsifiable_claim": cand["falsifiable_claim"],
        "mechanism": cand["mechanism"],
        "boundary": cand["boundary"],
        "minimal_experiment": cand.get("minimal_experiment", ""),
        "expected_signal": cand.get("expected_signal", ""),
        "evidence_ids": cand["evidence_ids"],
        "evidence_match_id": cand.get("evidence_match_id"),
        "evidence_spans": cand.get("evidence_spans", []),
        "search_methods": cand.get("search_methods", {}),
        "language": cand.get("language", "en"),
        "localized": cand.get("localized"),
        "created_at": now_iso(),
        "last_updated": now_iso(),
        "pruned_reason": pruned_reason,
    }


def _short_title(text: str, words: int = 7) -> str:
    return " ".join((text or "").split()[:words])


def _score_candidate(cand: Dict[str, Any]) -> float:
    if cand.get("_search_score") is not None:
        return float(cand["_search_score"])
    base = float(cand["pre_screen"]["_composite"]["score"])
    bonus = 0.03 * len(cand.get("evidence_ids") or [])
    penalty = 0.10 if cand.get("gap_anchor") == "exploratory" else 0.0
    return round(min(0.95, base + bonus - penalty), 3)


def crossover_candidate(parent: Dict[str, Any], other: Dict[str, Any],
                        idx: int) -> Dict[str, Any]:
    """A deterministic interaction candidate built from two grounded parents.

    The child keeps both parents' verbatim spans and asks whether the two
    mechanisms compose. It is a search operator, not a claimed result.
    """
    if (parent.get("gap_anchor") == "exploratory"
            or other.get("gap_anchor") == "exploratory"):
        raise ValueError("crossover children require two anchored parents")
    screens = pre_screen(parent.get("gap_anchor", "exploratory"))
    p_score = float(parent["pre_screen"]["_composite"]["score"])
    o_score = float(other["pre_screen"]["_composite"]["score"])
    joint = round(0.5 * (p_score + o_score) - 0.03, 3)
    screens["_composite"] = {
        "verdict": "PASS" if joint >= PROMOTE_SCORE else "CONSTRAINED",
        "score": joint,
        "reason": "Mean of parent pre-screens minus 0.03 composition risk; novelty unverified.",
    }
    evidence = []
    spans = []
    seen_spans = set()
    for cand in (parent, other):
        for e in cand.get("evidence_ids") or []:
            if e not in evidence:
                evidence.append(e)
        for span in cand.get("evidence_spans") or []:
            key = (span.get("paper_id"), span.get("text"))
            if key not in seen_spans:
                seen_spans.add(key)
                spans.append(span)
    pm = parent.get("search_methods") or {}
    om = other.get("search_methods") or {}
    m1 = pm.get("mechanism_phrase") or pm.get("mechanism_method") or _short_title(parent.get("idea_title", ""), 4)
    m2 = om.get("mechanism_phrase") or om.get("mechanism_method") or _short_title(other.get("idea_title", ""), 4)
    phrase = pm.get("limitation_phrase") or _short_title(parent.get("idea_title", ""), 8)
    metric = pm.get("metric") or "the reported metric"
    metric_zh = pm.get("metric_zh") or "报告指标"
    lang = parent.get("language") or "en"

    parent_lim = next((s["text"] for s in parent.get("evidence_spans", [])
                       if s.get("role") == "limitation"), "")
    other_lim = next((s["text"] for s in other.get("evidence_spans", [])
                      if s.get("role") == "limitation"), "")
    other_mech = next((s["text"] for s in other.get("evidence_spans", [])
                       if s.get("role") == "mechanism"), "")
    p_mech = next((s["text"] for s in parent.get("evidence_spans", [])
                   if s.get("role") == "mechanism"), "")
    o_mech = other_mech

    title_en = f"Combining {m1} and {m2} against {phrase}"
    insight_en = (
        f"{parent['id']} reports the limitation {_quote(parent_lim)} and the mechanism "
        f"{_quote(p_mech)}. {other['id']} reports the limitation {_quote(other_lim)} and "
        f"the mechanism {_quote(o_mech)}. This child tests whether the two mechanisms compose; "
        "neither parent reports the combination."
    )
    novelty_en = (
        f"The child unions two corpus-level matches ({parent['id']} × {other['id']}). "
        "It is a search operator over supplied abstracts, not a verified novelty claim."
    )
    claim_en = (
        f"At matched compute, the combination changes {metric} relative to both parents; "
        f"unchanged {metric} means the mechanisms are redundant."
    )
    mechanism_en = f"{parent['id']}: {_quote(p_mech)} {other['id']}: {_quote(o_mech)}"
    boundary_en = (
        "Applies only when the two parent mechanisms share a measurable bottleneck; "
        "no experiment was run by this pipeline."
    )
    experiment_en = (
        f"Run {parent['id']}, {other['id']}, and the combination under the protocols "
        f"reported by both; compare {metric} at matched compute and data."
    )
    signal_en = (
        f"A Pareto improvement over both parents on {metric}; no improvement means redundancy."
    )

    localized = None
    if lang == "zh":
        localized = {
            "idea_title": f"{m1} 与 {m2} 的组合能否改变{metric_zh}？",
            "framing": (f"组合 {parent['id']} 与 {other['id']} 的两条证据链；"
                        "检验两个机制是否作用于同一瓶颈。"),
            "insight": (f"{parent['id']} 的原文限制是：{_quote(parent_lim)}；其机制是："
                        f"{_quote(p_mech)}。{other['id']} 的原文限制是：{_quote(other_lim)}；"
                        f"其机制是：{_quote(o_mech)}。该候选检验两者组合，而不是任一单独机制。"),
            "novelty_delta": (f"组合了 {parent['id']} × {other['id']} 两条语料内连接；"
                              "这是搜索算子，不是新颖性证明。"),
            "falsifiable_claim": (f"在匹配算力下，组合相对两个父候选改变{metric_zh}；"
                                  f"若{metric_zh}无变化，则两个机制冗余。"),
            "mechanism": f"{parent['id']}：{_quote(p_mech)}；{other['id']}：{_quote(o_mech)}",
            "boundary": "仅当两个机制作用于可测量的同一瓶颈时适用；本流程未运行实验。",
            "minimal_experiment": (f"在 {parent['id']} 与 {other['id']} 报告的协议下同时运行两个父候选"
                                   f"与组合，比较{metric_zh}。"),
            "expected_signal": f"{metric_zh} 相对两个父候选出现帕累托改进；无改进说明机制冗余。",
        }
        localized = {k: _zh_spacing(v) for k, v in localized.items()}
    return {
        "id": f"IDEA-{idx:03d}",
        "perspective": parent.get("perspective", "computational"),
        "idea_title": title_en,
        "framing": (f"Combination of {parent['id']} and {other['id']}. The child asks whether "
                    f"{m1} and {m2} compose under a matched protocol."),
        "gap_anchor": parent.get("gap_anchor", "exploratory"),
        "exploratory_justification": None,
        "evidence_ids": evidence,
        "evidence_match_id": f"X-{parent['id']}-{other['id']}",
        "evidence_spans": spans,
        "language": lang,
        "localized": localized,
        "insight": insight_en,
        "novelty_delta": novelty_en,
        "falsifiable_claim": claim_en,
        "mechanism": mechanism_en,
        "boundary": boundary_en,
        "minimal_experiment": experiment_en,
        "expected_signal": signal_en,
        "search_methods": {
            "limitation_method": pm.get("limitation_method") or "",
            "mechanism_method": f"{m1} + {m2}",
            "limitation_phrase": phrase,
            "metric": metric,
            "metric_zh": metric_zh,
            "setting": pm.get("setting") or "",
        },
        "pre_screen": screens,
        "_search_score": joint,
        "type_a": parent.get("type_a", {"verdict": "PASS", "checks": {}}),
        "crossover_parents": [parent.get("id"), other.get("id")],
        "edge_type": "crossover",
    }


def stage_idea(workspace: Path, max_final: int = MAX_FINAL) -> Dict[str, Any]:
    lit = workspace / "literature"
    out = workspace / "refine-logs"
    out.mkdir(parents=True, exist_ok=True)
    gaps_doc = read_json(lit / "gaps.json")
    papers_doc = read_json(lit / "verified_papers.json")
    gaps = gaps_doc.get("gaps", [])
    papers = papers_doc.get("papers", [])
    if not gaps:
        raise SystemExit("no gaps found; run sciforge-gap first")

    # The evidence table and matches are prerequisites: every candidate must
    # start from a verbatim limitation span and a verbatim mechanism span.
    if not (lit / "EVIDENCE_TABLE.json").is_file():
        stage_evidence(workspace)
    if not (lit / "MATCHES.json").is_file():
        stage_matches(workspace)
    matches_doc = read_json(lit / "MATCHES.json")
    matches_by_gap: Dict[str, List[Dict[str, Any]]] = {}
    for match in matches_doc.get("matches", []):
        matches_by_gap.setdefault(match["gap_id"], []).append(match)
    language = detect_language(gaps_doc.get("problem_anchor") or DEFAULT_DIRECTION)

    # Prefer stated limitations / method gaps over aggregate evidence gaps.
    order = {"high": 0, "medium": 1, "low": 2}
    gaps = sorted(gaps, key=lambda g: (order.get(g.get("priority"), 3),
                                      g.get("gap_id", "")))
    # 5 gaps x 2 perspectives = up to 10 anchored roots. Exploratory slots are
    # omitted: without a real evidence pair they would be template text.
    roots: List[Dict[str, Any]] = []
    used_limitations: set = set()
    for gap in gaps[:6]:
        gap_matches = matches_by_gap.get(gap["gap_id"], [])
        if not gap_matches:
            continue
        lim_key = _norm_text(gap_matches[0]["limitation"]["text"]).lower()
        if lim_key in used_limitations:
            continue
        used_limitations.add(lim_key)
        persp = list(gap.get("suggested_perspectives") or PERSPECTIVES)[:3]
        while len(persp) < 3:
            for p in PERSPECTIVES:
                if p not in persp:
                    persp.append(p)
                    break
        for j, p in enumerate(persp):
            match = gap_matches[j % len(gap_matches)]
            roots.append(candidate_from_gap(gap, p, len(roots) + 1, papers,
                                            match, language))
    roots = roots[:MAX_ROOTS]
    if len(roots) < MIN_ROOTS:
        raise SystemExit(f"only {len(roots)} evidence-backed roots; need at least {MIN_ROOTS} "
                         "(the corpus must expose at least one limitation/mechanism pair)")

    # Hard filter: BLOCKED axis or missing garbage-idea fields is rejected.
    survivors: List[Dict[str, Any]] = []
    rejected: List[Tuple[Dict[str, Any], str]] = []
    for cand in roots:
        blocked = [k for k, v in cand["pre_screen"].items()
                   if k != "_composite" and v.get("verdict") == "BLOCKED"]
        fields = ["insight", "novelty_delta", "falsifiable_claim", "mechanism", "boundary"]
        empty = [f for f in fields if not str(cand.get(f) or "").strip()]
        if blocked or empty:
            rejected.append((cand, f"hard-filter: blocked={blocked}, empty={empty}"))
        else:
            survivors.append(cand)

    # Round 1: root expansion. Round 2: deterministic crossover + scoring.
    total_roots = max(1, len(survivors))
    scored: List[Tuple[float, float, Dict[str, Any]]] = []
    for cand in survivors:
        v = float(cand["pre_screen"]["_composite"]["score"])
        ucb = v + 1.414 * math.sqrt(math.log(total_roots) / 1.0)
        scored.append((v, ucb, cand))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)

    simulated = []
    for v, ucb, cand in scored[:6]:
        simulated.append((_score_candidate(cand), v, ucb, cand))
    simulated.sort(key=lambda x: x[0], reverse=True)

    # Round 2: crossover children between high-value roots from different gaps.
    children = []
    child_meta: Dict[str, Dict[str, Any]] = {}
    seen_method_pairs: set = set()
    for i, (sim, v, ucb, parent) in enumerate(simulated[:4]):
        if parent["gap_anchor"] == "exploratory":
            continue
        parent_method = ((parent.get("search_methods") or {}).get("mechanism_phrase")
                         or (parent.get("search_methods") or {}).get("mechanism_method", ""))
        partner = None
        for _, _, _, cand in simulated:
            if (cand["gap_anchor"] == "exploratory"
                    or cand["gap_anchor"] == parent["gap_anchor"]):
                continue
            other_method = ((cand.get("search_methods") or {}).get("mechanism_phrase")
                            or (cand.get("search_methods") or {}).get("mechanism_method", ""))
            if not parent_method or not other_method or parent_method == other_method:
                continue
            key = tuple(sorted((parent_method, other_method)))
            if key in seen_method_pairs:
                continue
            partner = cand
            seen_method_pairs.add(key)
            break
        if partner is None:
            continue
        child = crossover_candidate(parent, partner, 100 + i)
        child_sim = _score_candidate(child)
        child_ucb = child_sim + 1.414 * math.sqrt(
            math.log(total_roots + len(children) + 1) / 1.0)
        children.append((child_sim, child_sim, child_ucb, child))
        child_meta[child["id"]] = {
            "parent": parent["id"], "partner": partner["id"],
            "edge_type": "crossover",
        }
    children.sort(key=lambda x: x[0], reverse=True)

    all_scored = sorted(
        [(_score_candidate(cand), v, ucb, cand) for v, ucb, cand in scored] + children,
        key=lambda x: x[0], reverse=True)
    promoted = [(sim, v, ucb, c) for sim, v, ucb, c in all_scored
                if sim >= PROMOTE_SCORE]

    # Final cap: 1-3, one proposal per gap anchor, ranked by PUCT score.
    def _mech_key(cand: Dict[str, Any]) -> str:
        sm = cand.get("search_methods") or {}
        return sm.get("mechanism_phrase") or sm.get("mechanism_method") or ""

    final = []
    seen_anchors: set = set()
    cap = max(1, min(MAX_FINAL, max_final))
    for item in promoted:
        anchor = item[3]["gap_anchor"]
        if anchor in seen_anchors:
            continue
        score = (item[3].get("search_methods") or {}).get("match_score")
        if score is not None and score < 1.5 and final:
            continue
        final.append(item)
        seen_anchors.add(anchor)
        if len(final) >= cap:
            break
    for item in promoted:
        if len(final) >= cap:
            break
        if item[3]["gap_anchor"] not in seen_anchors:
            final.append(item)
            seen_anchors.add(item[3]["gap_anchor"])
    # Fill the remaining slots with the best scored candidates that use a
    # different mechanism, even if their gap anchor is already represented.
    seen_mechs = {_mech_key(item[3]) for item in final if _mech_key(item[3])}
    for item in promoted:
        if len(final) >= cap:
            break
        if item in final:
            continue
        mech = _mech_key(item[3])
        if mech and mech in seen_mechs:
            continue
        score = (item[3].get("search_methods") or {}).get("match_score")
        if score is not None and score < 1.5:
            continue
        final.append(item)
        if mech:
            seen_mechs.add(mech)
    # If every final proposal landed on the same perspective, replace the
    # lowest-ranked slot with a different perspective from the same gap.
    if len(final) > 1 and len({item[3].get("perspective") for item in final}) == 1:
        for pos in range(len(final) - 1, -1, -1):
            anchor = final[pos][3]["gap_anchor"]
            current_id = final[pos][3]["id"]
            replacement = next(
                (item for item in promoted
                 if item[3]["gap_anchor"] == anchor
                 and item[3]["perspective"] != final[pos][3].get("perspective")
                 and item[3]["id"] not in {f[3]["id"] for f in final}
                 and ((item[3].get("search_methods") or {}).get("match_score") or 0) >= 1.5),
                None)
            if replacement is not None:
                final[pos] = replacement
                break
    final_ids = {c["id"] for _, _, _, c in final}
    promoted_ids = [c["id"] for _, _, _, c in promoted]

    # DAG: up to 12 evidence-backed roots + crossover children.
    base_nodes = simulated + [(0.0, v, ucb, c) for v, ucb, c in scored[6:]]
    all_nodes = base_nodes + children
    total_nodes = max(2, len(all_nodes))
    visits = {cand["id"]: 1 for _, _, _, cand in all_nodes}
    for meta in child_meta.values():
        visits[meta["parent"]] = visits.get(meta["parent"], 1) + 1
    nodes: List[Dict[str, Any]] = []
    for sim, v, ucb, cand in all_nodes:
        cid = cand["id"]
        meta = child_meta.get(cid, {})
        value = sim if sim > 0 else v
        node_ucb = round(value + 1.414 * math.sqrt(
            math.log(total_nodes) / max(1, visits[cid])), 3)
        if cid in final_ids:
            state, reason = "promoted", None
        elif cid in promoted_ids:
            state = "pruned"
            reason = "Passed the 0.60 threshold but ranked below the final 1-3 cap; human may re-open."
        else:
            state = "pruned"
            reason = ("Crossover child scored below the promotion threshold."
                      if meta else "Round 2 score below the 0.60 promotion threshold.")
        node = make_dag_node(
            cand, state, value, node_ucb,
            visits=visits[cid],
            parent_ids=[meta["parent"]] if meta else [],
            pruned_reason=reason,
            crossover_parents=[meta["parent"], meta["partner"]] if meta else [],
        )
        nodes.append(node)

    nodes.sort(key=lambda n: n["id"])
    edges: List[Dict[str, Any]] = []
    by_id = {n["id"]: n for n in nodes}
    for n in nodes:
        meta = child_meta.get(n["id"])
        if meta:
            edges.append({
                "from": meta["parent"], "to": n["id"],
                "type": "crossover",
                "partner": meta["partner"],
                "weight": n["fidelity_scores"]["low"]["score"],
            })
            parent_node = by_id.get(meta["parent"])
            if parent_node is not None:
                parent_node["children"].append(n["id"])
                parent_node["edge_types"][n["id"]] = "crossover"
    root_ids = [n["id"] for n in nodes if not n["parent_ids"]]
    pruned_ids = [n["id"] for n in nodes if n["state"] == "pruned"]
    search_meta = {
        "total_visits": sum(n["visits"] for n in nodes),
        "total_iterations": MAX_ROUNDS,
        "max_iterations": MAX_ROUNDS,
        "best_score": max((n["fidelity_scores"]["low"]["score"] for n in nodes), default=0.0),
        "best_idea_id": final[0][3]["id"] if final else None,
        "algorithm": "deterministic PUCT-style DAG (MCTS-shaped, no LLM rollout)",
        "exploration_constant_c": 1.414,
        "min_promote_score": PROMOTE_SCORE,
        "final_fill_min_match_score": 1.5,
        "rounds_run": MAX_ROUNDS,
        "final_count": len(final_ids),
        "mutation_edges": len(edges),
        "root_count": len(root_ids),
        "child_count": len(children),
        "note": ("Deterministic 2-round search: roots + crossover children with "
                 "PUCT-style scoring, one final proposal per gap anchor first, then "
                 "distinct-mechanism fill; the learned verifier reranks all candidates. "
                 "No LLM rollout and no experiment."),
    }
    dag = {
        "schema_version": DAG_SCHEMA_VERSION,
        "generated_at": now_iso(),
        "problem_anchor": gaps_doc.get("problem_anchor", DEFAULT_DIRECTION),
        "language": language,
        "idea_dag": {
            "language": language,
            "nodes": nodes,
            "edges": edges,
            "root_ids": root_ids,
            "promoted_ids": [c["id"] for _, _, _, c in final],
            "pruned_ids": pruned_ids,
            "search_metadata": search_meta,
        },
    }
    write_json(out / "IDEA_DAG.json", dag)

    # PUCT search log.
    log: List[str] = []
    log.append("# SEARCH_LOG — 2-round PUCT-style idea DAG")
    log.append("")
    log.append("> Deterministic search over supplied evidence. The 0.8B model is a grounded "
               "formatter; no experiment was run and no novelty claim is made.")
    log.append("")
    log.append("## Round 1 — Expansion")
    log.append("")
    log.append(f"- Root candidates: {len(root_ids)} (target 8–12)")
    log.append(f"- Crossover children (round 2): {len(children)}")
    log.append(f"- Crossover edges: {len(edges)}")
    log.append(f"- Perspectives: {', '.join(PERSPECTIVES)}")
    log.append(f"- Exploratory slots: {sum(1 for n in nodes if n['gap_anchor'] == 'exploratory')} "
               f"(cap {EXPLORATORY_CAP})")
    log.append("")
    log.append("| Root | Perspective | Gap anchor | Composite | Status |")
    log.append("|------|-------------|------------|-----------|--------|")
    for v, ucb, cand in scored:
        log.append(f"| {cand['id']} | {cand['perspective']} | {cand['gap_anchor']} | "
                   f"{v:.3f} | root |")
    log.append("")
    log.append("## Round 2 — Selection and mechanical scoring")
    log.append("")
    log.append("UCB = V + c * sqrt(ln(N_total) / n), c = 1.414. The search score adds "
               "0.03 per resolved evidence key; exploratory slots are not generated.")
    log.append("")
    log.append("| Idea | Kind | Parents | V | UCB | Score | Promoted |")
    log.append("|------|------|---------|----|-----|-------|----------|")
    for sim, v, ucb, cand in all_scored:
        meta = child_meta.get(cand["id"])
        flag = "yes" if cand["id"] in promoted_ids else "no"
        if meta:
            log.append(f"| {cand['id']} | crossover | {meta['parent']}+{meta['partner']} | "
                       f"{v:.3f} | {ucb:.3f} | {sim:.3f} | {flag} |")
        else:
            log.append(f"| {cand['id']} | root | — | {v:.3f} | {ucb:.3f} | {sim:.3f} | {flag} |")
    log.append("")
    log.append("## Promotions and rejections")
    log.append("")
    for sim, v, ucb, cand in promoted:
        selected = "selected for FINAL_PROPOSAL" if cand["id"] in final_ids else "deferred by final cap"
        log.append(f"- {cand['id']}: {sim:.3f} — {selected}.")
    for _, _, cand in scored:
        if cand["id"] not in promoted_ids:
            log.append(f"- {cand['id']}: pruned (below {PROMOTE_SCORE:.2f} or exploratory cap).")
    for cand, reason in rejected:
        log.append(f"- {cand['id']}: rejected before the search ({reason}).")
    log.append("")
    log.append("## Cap compliance")
    log.append("")
    log.append(f"- Rounds: {MAX_ROUNDS}/{MAX_ROUNDS}")
    log.append(f"- Roots: {len(root_ids)} (8–12); children: {len(children)}")
    log.append(f"- PUCT backprop: each crossover edge adds one visit to its parent; "
               f"child nodes start at 1; total visits {search_meta['total_visits']}.")
    log.append(f"- Final proposals: {len(final_ids)} (1–3)")
    log.append("- No experiments, plots, papers, or rebuttals were produced.")
    log.append("")
    write_text(out / "SEARCH_LOG.md", "\n".join(log))

    # Candidate list.
    cand_lines: List[str] = []
    cand_lines.append("# IDEA_CANDIDATES — mechanically pre-screened candidates")
    cand_lines.append("")
    cand_lines.append("> Every candidate is a candidate direction for human screening. "
                      "`novelty` is CONSTRAINED because no novelty verification was run.")
    cand_lines.append("")
    cand_lines.append("| Idea | Perspective | Gap | " + " | ".join(AXES) + " | Composite |")
    cand_lines.append("|------|-------------|-----|" + "|".join(["---"] * len(AXES)) + "|-----------|")
    for node in nodes:
        sc = node["pre_screen"]
        cells = " | ".join(f"{sc[a]['verdict']} ({sc[a]['score']:.2f})" for a in AXES)
        cand_lines.append(f"| {node['id']} | {node['perspective']} | {node['gap_anchor']} | "
                          f"{cells} | {sc['_composite']['score']:.3f} |")
    cand_lines.append("")
    cand_lines.append("## Candidate details")
    cand_lines.append("")
    zh = language == "zh"
    for node in nodes:
        cand_lines.append(f"### {node['id']} — {_field(node, 'idea_title')}")
        cand_lines.append("")
        cand_lines.append(f"- {'视角' if zh else 'Perspective'}: {node['perspective']}")
        cand_lines.append(f"- {'缺口锚点' if zh else 'Gap anchor'}: {node['gap_anchor']}")
        cand_lines.append(f"- {'证据' if zh else 'Evidence'}: {', '.join(node['evidence_ids'])}")
        cand_lines.append(f"- {'洞察' if zh else 'Insight'}: {_field(node, 'insight')}")
        cand_lines.append(f"- {'新颖性增量（未验证）' if zh else 'Novelty delta (unverified)'}: "
                          f"{_field(node, 'novelty_delta')}")
        cand_lines.append(f"- {'可证伪断言' if zh else 'Falsifiable claim'}: "
                          f"{_field(node, 'falsifiable_claim')}")
        cand_lines.append(f"- {'机制' if zh else 'Mechanism'}: {_field(node, 'mechanism')}")
        cand_lines.append(f"- {'边界' if zh else 'Boundary'}: {_field(node, 'boundary')}")
        if node.get("minimal_experiment"):
            cand_lines.append(f"- {'最小实验' if zh else 'Minimal experiment'}: "
                              f"{_field(node, 'minimal_experiment')}")
            cand_lines.append(f"- {'预期信号' if zh else 'Expected signal'}: "
                              f"{_field(node, 'expected_signal')}")
        cand_lines.append(f"- {'状态' if zh else 'State'}: {node['state']}")
        cand_lines.append("")
    write_text(out / "IDEA_CANDIDATES.md", "\n".join(cand_lines))

    # Gap anchor log.
    ga: List[str] = []
    ga.append("# GAP_ANCHOR_LOG")
    ga.append("")
    ga.append("> Every idea cites a gap id from `literature/GAP_REPORT.md` or the literal "
              "`exploratory` with a justification. Exploratory slots are capped at "
              f"{EXPLORATORY_CAP} per round.")
    ga.append("")
    ga.append("| Idea | Gap anchor | Anchor question | Evidence | Status |")
    ga.append("|------|------------|-----------------|----------|--------|")
    gap_by_id = {g["gap_id"]: g for g in gaps}
    for node in nodes:
        anchor = node["gap_anchor"]
        if anchor == "exploratory":
            question = node["exploratory_justification"]
            status = "exploratory (human override required)"
        else:
            question = gap_by_id.get(anchor, {}).get("anchor_question", "")
            status = "resolved" if anchor in gap_by_id else "invalid"
        ga.append(f"| {node['id']} | {anchor} | {md_cell(question)} | "
                  f"{', '.join(node['evidence_ids'])} | {status} |")
    ga.append("")
    ga.append("## Re-anchoring events")
    ga.append("")
    ga.append("- None in this run. Re-anchor only after a targeted retrieval wave shows a gap was misread.")
    ga.append("")
    write_text(out / "GAP_ANCHOR_LOG.md", "\n".join(ga))

    # Final proposal (1-3 ranked proposals; human must pick).
    zh = language == "zh"
    fp: List[str] = []
    fp.append("# FINAL_PROPOSAL — 排序后的 idea 提案" if zh
              else "# FINAL_PROPOSAL — ranked idea-stage proposals")
    fp.append("")
    fp.append(f"**{'研究命题' if zh else 'Problem Anchor'}:** "
              f"{gaps_doc.get('problem_anchor', DEFAULT_DIRECTION)}")
    fp.append("")
    fp.append("> 强制人工检查点：这些是 1–3 条排序提案，不是最终决策。流程不自行选定唯一 idea、"
              "不运行实验、不画图、不写论文。" if zh else
              "> Forced human checkpoint: these are 1–3 ranked proposals, not a final decision. "
              "The agent does not self-select a single final idea, does not run experiments, "
              "does not plot, and does not write a paper.")
    fp.append("")
    fp.append("> 按机械搜索分数排序；学习验证器的单条推荐见 `refine-logs/RECOMMENDATION.md`。"
              if zh else
              "> Ranked by the mechanical search score; the learned verifier's single "
              "recommendation is in `refine-logs/RECOMMENDATION.md`.")
    fp.append("")
    fp.append(f"**{'语言' if zh else 'Language'}:** {language}")
    fp.append(f"**{'提案数' if zh else 'Proposals'}:** {len(final)}")
    fp.append("")
    for rank, (sim, v, ucb, cand) in enumerate(final, 1):
        sc = cand["pre_screen"]
        fp.append(f"## {rank}. {cand['id']} — {_field(cand, 'idea_title')}")
        fp.append("")
        fp.append(f"- {'视角' if zh else 'Perspective'}: {cand['perspective']}")
        fp.append(f"- {'缺口锚点' if zh else 'Gap anchor'}: {cand['gap_anchor']}")
        fp.append(f"- {'证据' if zh else 'Evidence'}: {', '.join(cand['evidence_ids'])}")
        fp.append(f"- 6-axis: novelty {sc['novelty']['verdict']} ({sc['novelty']['score']:.2f}, "
                  f"unverified); feasibility {sc['feasibility']['verdict']}; relevance "
                  f"{sc['relevance']['verdict']}; tractability {sc['tractability']['verdict']}; "
                  f"data-readiness {sc['data_readiness']['verdict']}; EG "
                  f"{sc['engineering_grounding']['verdict']}.")
        if cand.get("crossover_parents"):
            fp.append(f"- PUCT search: Round 2 crossover child of "
                      f"{cand['crossover_parents'][0]} and {cand['crossover_parents'][1]}; "
                      f"V={v:.3f}, UCB={ucb:.3f}, score={sim:.3f}.")
        else:
            fp.append(f"- PUCT search: Round 1 root; Round 2 V={v:.3f}, UCB={ucb:.3f}, score={sim:.3f}.")
        fp.append(f"- {'问题框架' if zh else 'Framing'}: {_field(cand, 'framing')}")
        fp.append(f"- {'洞察' if zh else 'Insight'}: {_field(cand, 'insight')}")
        fp.append(f"- {'新颖性增量（未验证）' if zh else 'Novelty delta (unverified)'}: "
                  f"{_field(cand, 'novelty_delta')}")
        fp.append(f"- {'可证伪断言' if zh else 'Falsifiable claim'}: "
                  f"{_field(cand, 'falsifiable_claim')}")
        fp.append(f"- {'机制' if zh else 'Mechanism'}: {_field(cand, 'mechanism')}")
        fp.append(f"- {'边界' if zh else 'Boundary'}: {_field(cand, 'boundary')}")
        if cand.get("minimal_experiment"):
            fp.append(f"- {'最小实验' if zh else 'Minimal experiment'}: "
                      f"{_field(cand, 'minimal_experiment')}")
            fp.append(f"- {'预期信号' if zh else 'Expected signal'}: "
                      f"{_field(cand, 'expected_signal')}")
        fp.append(f"- {'证据原文' if zh else 'Verbatim evidence'}:")
        for span in cand.get("evidence_spans", []):
            fp.append(f"  - {span.get('role')} [{span.get('paper_id')}] "
                      f"“{span.get('text')}” — {_doi_text(span.get('doi'))}")
        fp.append("")
    fp.append("## 被拒 / 延后的方案" if zh else "## Rejected / deferred alternatives")
    fp.append("")
    fp.append("| Idea | Gap | Reason |" if not zh else "| 候选 | 缺口 | 原因 |")
    fp.append("|------|-----|--------|")
    for node in nodes:
        if node["state"] != "promoted":
            fp.append(f"| {node['id']} | {node['gap_anchor']} | {md_cell(node['pruned_reason'] or '')} |")
    fp.append("")
    fp.append("## PUCT 搜索收敛证据" if zh else "## PUCT search convergence evidence")
    fp.append("")
    fp.append(f"- {'轮数' if zh else 'Rounds run'}: {MAX_ROUNDS}")
    fp.append(f"- {'根节点' if zh else 'Roots'}: {len(root_ids)}; "
              f"{'交叉边' if zh else 'crossover edges'}: {len(edges)}")
    fp.append(f"- {'总访问' if zh else 'Total visits'}: {search_meta['total_visits']}")
    fp.append(f"- {'高于阈值' if zh else 'Promoted above'} {PROMOTE_SCORE:.2f}: {len(promoted_ids)}")
    fp.append(f"- {'最终排序提案' if zh else 'Final ranked proposals'}: {len(final_ids)}")
    fp.append("- Search metadata: `refine-logs/IDEA_DAG.json` → `idea_dag.search_metadata`.")
    fp.append("")
    fp.append("## 需要人工决策" if zh else "## Human decision required")
    fp.append("")
    fp.append("请选择一条、修改它，或全部拒绝。任何下游工作前，必须由更大模型或人类专家"
              "核实新颖性与可行性。" if zh else
              "Pick one proposal, revise it, or reject all. A larger model or a human expert must "
              "verify novelty and feasibility before any downstream work.")
    fp.append("")
    write_text(out / "FINAL_PROPOSAL.md", "\n".join(fp))

    return {
        "roots": len(root_ids),
        "promoted": len(promoted_ids),
        "final": len(final_ids),
        "final_ids": [c["id"] for _, _, _, c in final],
        "exploratory": sum(1 for n in nodes if n["gap_anchor"] == "exploratory"),
    }


# ---------------------------------------------------------------------------
# Stage 4: mechanical critic (no truth/novelty claim)
# ---------------------------------------------------------------------------
def topo_acyclic(nodes: Sequence[Dict[str, Any]], edges: Sequence[Dict[str, Any]]) -> bool:
    ids = [n["id"] for n in nodes]
    adj: Dict[str, List[str]] = {i: [] for i in ids}
    indeg: Dict[str, int] = {i: 0 for i in ids}
    for e in edges:
        a, b = e.get("from"), e.get("to")
        if a in adj and b in adj:
            adj[a].append(b)
            indeg[b] += 1
    queue = [i for i in ids if indeg[i] == 0]
    seen = 0
    while queue:
        cur = queue.pop()
        seen += 1
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    return seen == len(ids)


def collect_texts(root: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".md", ".json"}:
            continue
        if "input" in path.parts:
            continue
        try:
            out[str(path)] = path.read_text(encoding="utf-8")
        except Exception:  # noqa: BLE001
            continue
    return out


def stage_critic(workspace: Path) -> Dict[str, Any]:
    lit = workspace / "literature"
    out = workspace / "refine-logs"
    issues: List[Dict[str, str]] = []
    checks: Dict[str, Any] = {}

    required = [
        lit / "verified_papers.json",
        lit / "landscape_report.md",
        lit / "GAP_REPORT.md",
        lit / "GAP_ANCHORS.json",
        lit / "EVIDENCE_TABLE.json",
        lit / "MATCHES.json",
        out / "IDEA_DAG.json",
        out / "SEARCH_LOG.md",
        out / "FINAL_PROPOSAL.md",
        out / "GAP_ANCHOR_LOG.md",
    ]
    missing = [str(p.relative_to(workspace)) for p in required if not p.is_file()]
    checks["artifact_presence"] = {"ok": not missing, "missing": missing}
    for m in missing:
        issues.append({"severity": "error", "code": "missing_artifact", "detail": m})

    papers = read_json(lit / "verified_papers.json").get("papers", []) if (lit / "verified_papers.json").is_file() else []
    paper_ids = {p["id"] for p in papers}
    gaps = read_json(lit / "gaps.json").get("gaps", []) if (lit / "gaps.json").is_file() else []
    gap_ids = {g["gap_id"] for g in gaps}
    dag_doc = read_json(out / "IDEA_DAG.json") if (out / "IDEA_DAG.json").is_file() else {}
    dag = dag_doc.get("idea_dag", {})
    nodes = dag.get("nodes", [])
    edges = dag.get("edges", [])

    # DAG structure.
    ids = [n.get("id") for n in nodes]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    dangling = [e for e in edges if e.get("from") not in ids or e.get("to") not in ids]
    acyclic = topo_acyclic(nodes, edges) if nodes else False
    checks["dag_structure"] = {
        "ok": bool(nodes) and not dup and not dangling and acyclic,
        "nodes": len(nodes),
        "edges": len(edges),
        "duplicate_ids": dup,
        "dangling_edges": dangling,
        "acyclic": acyclic,
    }
    if dup:
        issues.append({"severity": "error", "code": "duplicate_idea_id", "detail": ", ".join(dup)})
    if dangling:
        issues.append({"severity": "error", "code": "dangling_edge", "detail": str(dangling)})
    if nodes and not acyclic:
        issues.append({"severity": "error", "code": "dag_cycle", "detail": "IDEA_DAG has a cycle"})

    # Verbatim evidence: every span must be an exact substring of its paper.
    papers_by_id = {p["id"]: p for p in papers}
    evidence_doc = read_json(lit / "EVIDENCE_TABLE.json") if (lit / "EVIDENCE_TABLE.json").is_file() else {}
    matches_doc = read_json(lit / "MATCHES.json") if (lit / "MATCHES.json").is_file() else {}
    match_ids = {m["match_id"] for m in matches_doc.get("matches", [])}
    span_errors: List[str] = []
    match_errors: List[str] = []
    for node in nodes:
        nid = node.get("id", "?")
        spans = node.get("evidence_spans") or []
        if len(spans) < 2:
            span_errors.append(f"{nid}: fewer than two evidence spans")
        for span in spans:
            pid = span.get("paper_id")
            text = _norm_text(span.get("text", ""))
            paper = papers_by_id.get(pid)
            if paper is None:
                span_errors.append(f"{nid}: unknown paper {pid}")
                continue
            if not text or text.lower() not in _norm_text(paper.get("abstract", "")).lower():
                span_errors.append(f"{nid}: span not verbatim in {pid}: {text[:60]}")
        mid = node.get("evidence_match_id")
        if mid and not str(mid).startswith("X-") and mid not in match_ids:
            match_errors.append(f"{nid}: unknown match id {mid}")
    checks["evidence_verbatim"] = {"ok": not span_errors, "errors": span_errors}
    checks["match_links"] = {"ok": not match_errors, "errors": match_errors}
    for e in span_errors:
        issues.append({"severity": "error", "code": "non_verbatim_span", "detail": e})
    for e in match_errors:
        issues.append({"severity": "error", "code": "unknown_match", "detail": e})

    # No template titles, no duplicate titles, no large shared-prefix groups.
    titles = [str(n.get("idea_title", "")).strip() for n in nodes]
    norm_titles = [re.sub(r"\W+", " ", t.lower()).strip() for t in titles]
    dup_titles = sorted({t for t in norm_titles if norm_titles.count(t) > 1})
    cue_hits = []
    for n, title in zip(nodes, titles):
        low = title.lower()
        for cue in TEMPLATE_TITLE_CUES:
            if cue in low:
                cue_hits.append(f"{n.get('id')}: {cue}")
    prefix_counts: Counter = Counter()
    for title in titles:
        words = re.findall(r"[A-Za-z一-鿿]+", title.lower())[:4]
        if len(words) >= 2:
            prefix_counts[" ".join(words)] += 1
    prefix_groups = {k: v for k, v in prefix_counts.items() if v > 3}
    template_ok = not dup_titles and not cue_hits and not prefix_groups
    checks["template_audit"] = {
        "ok": template_ok,
        "duplicate_titles": dup_titles,
        "template_cues": cue_hits,
        "shared_prefix_groups": prefix_groups,
    }
    for d in dup_titles:
        issues.append({"severity": "error", "code": "duplicate_title", "detail": d})
    for h in cue_hits:
        issues.append({"severity": "error", "code": "template_title", "detail": h})
    for k, v in prefix_groups.items():
        issues.append({"severity": "error", "code": "shared_title_prefix",
                       "detail": f"{v} titles start with {k!r}"})

    # Numbers must exist in the supplied papers/DOIs/spans.
    number_source = " ".join(
        [p.get("title", "") + " " + p.get("abstract", "") + " " + str(p.get("doi", ""))
         for p in papers]
        + [str(g.get("statement", "")) for g in gaps]
        + [str(m.get("limitation", {}).get("text", "")) + " " +
           str(m.get("mechanism", {}).get("text", "")) for m in matches_doc.get("matches", [])]
    )
    source_numbers = set(re.findall(r"\d+(?:\.\d+)?", number_source))
    number_errors: List[str] = []
    for node in nodes:
        text = " ".join(str(node.get(field) or "") for field in (
            "idea_title", "idea_sketch", "insight", "novelty_delta",
            "falsifiable_claim", "mechanism", "boundary", "minimal_experiment",
            "expected_signal"))
        localized = node.get("localized") or {}
        text += " " + " ".join(str(v) for v in localized.values() if isinstance(v, str))
        text = re.sub(r"\bIDEA-\d+\b|\bP\d+\b|\bM-[A-Za-z0-9-]+\b", " ", text)
        for num in set(re.findall(r"\d+(?:\.\d+)?", text)):
            if num not in source_numbers:
                number_errors.append(f"{node.get('id')}: {num}")
    checks["number_audit"] = {"ok": not number_errors, "errors": sorted(set(number_errors))}
    for e in sorted(set(number_errors)):
        issues.append({"severity": "error", "code": "unsourced_number", "detail": e})

    # Language policy: mirror the direction language, except when a Chinese
    # question retrieves non-Chinese evidence; then use the evidence language.
    # Localized quotes must contain the canonical verbatim spans.
    direction = (read_json(lit / "gaps.json").get("problem_anchor")
                 if (lit / "gaps.json").is_file() else "")
    direction_lang = detect_language(direction)
    answer_lang = dag_doc.get("language") or direction_lang
    corpus_lang = dag_doc.get("corpus_language")
    # A Chinese question over an English corpus is answered in English: cross-
    # language paraphrase cannot be verbatim-grounded. The evidence stays exact.
    evidence_language = (
        direction_lang == "zh" and answer_lang == "en" and corpus_lang not in (None, "zh")
    )
    lang_errors: List[str] = []
    for node in nodes:
        expected_node_lang = "en" if evidence_language else direction_lang
        if node.get("language", "en") != expected_node_lang:
            lang_errors.append(
                f"{node.get('id')}: language {node.get('language')} != {expected_node_lang}")
        if expected_node_lang == "zh":
            localized = node.get("localized") or {}
            if not localized.get("insight"):
                lang_errors.append(f"{node.get('id')}: missing localized insight")
            else:
                localized_blob = " ".join(str(v) for v in localized.values() if isinstance(v, str))
                for span in node.get("evidence_spans", []):
                    if span.get("role") not in ("limitation", "mechanism"):
                        continue
                    if _norm_text(span.get("text", "")) not in _norm_text(localized_blob):
                        lang_errors.append(f"{node.get('id')}: localized text drops {span.get('role')} span")
        elif node.get("localized"):
            # A Chinese display translation is allowed on an English run only
            # when it is explicitly marked and keeps the grounded text intact.
            loc = node["localized"]
            if loc.get("translation") is not True or not loc.get("proposal_text"):
                lang_errors.append(
                    f"{node.get('id')}: unexpected localized text for English run")
            elif detect_language(loc.get("proposal_text", "")) != "zh":
                lang_errors.append(f"{node.get('id')}: translation is not Chinese")
            else:
                src = node.get("proposal_text", "")
                dst = loc.get("proposal_text", "")
                src_nums = set(re.findall(r"\d+(?:\.\d+)?", src))
                dst_nums = set(re.findall(r"\d+(?:\.\d+)?", dst))
                if dst_nums - src_nums:
                    lang_errors.append(f"{node.get('id')}: translation adds numbers")
                if set(re.findall(r"\[P\d+\]", src)) != set(re.findall(r"\[P\d+\]", dst)):
                    lang_errors.append(f"{node.get('id')}: translation changes citations")
    checks["language_audit"] = {
        "ok": not lang_errors,
        "language": "en" if evidence_language else direction_lang,
        "direction_language": direction_lang,
        "corpus_language": corpus_lang,
        "policy": "evidence-language" if evidence_language else "direction-language",
        "errors": lang_errors,
    }
    for e in lang_errors:
        issues.append({"severity": "error", "code": "language_mismatch", "detail": e})

    # Required fields / 6-axis / anchors / citations.
    field_errors: List[str] = []
    anchor_errors: List[str] = []
    cite_errors: List[str] = []
    exploratory = 0
    for node in nodes:
        nid = node.get("id", "?")
        for field in ("id", "idea_title", "idea_sketch", "perspective", "gap_anchor",
                      "insight", "novelty_delta", "falsifiable_claim", "mechanism",
                      "boundary", "evidence_ids", "pre_screen"):
            if not node.get(field):
                field_errors.append(f"{nid}: missing {field}")
        for axis_name in AXES:
            if axis_name not in node.get("pre_screen", {}):
                field_errors.append(f"{nid}: missing axis {axis_name}")
        anchor = node.get("gap_anchor")
        if anchor == "exploratory":
            exploratory += 1
            if not node.get("exploratory_justification"):
                anchor_errors.append(f"{nid}: exploratory without justification")
        elif anchor not in gap_ids:
            anchor_errors.append(f"{nid}: gap anchor {anchor} not in GAP_REPORT")
        for eid in node.get("evidence_ids", []):
            if eid.lstrip("@") not in paper_ids:
                cite_errors.append(f"{nid}: unresolved evidence id {eid}")
    checks["required_fields"] = {"ok": not field_errors, "errors": field_errors}
    checks["gap_anchors"] = {"ok": not anchor_errors, "errors": anchor_errors,
                             "exploratory_count": exploratory, "cap": EXPLORATORY_CAP}
    checks["idea_citations"] = {"ok": not cite_errors, "errors": cite_errors}

    # No novelty claim: every novelty axis must stay CONSTRAINED (or non-PASS).
    novelty_claims: List[str] = []
    for node in nodes:
        nov = node.get("pre_screen", {}).get("novelty", {})
        if nov.get("verdict") == "PASS" or float(nov.get("score", 0) or 0) > 0.5:
            novelty_claims.append(f"{node.get('id')}: novelty={nov.get('verdict')}/{nov.get('score')}")
    checks["novelty_claim_audit"] = {
        "ok": not novelty_claims,
        "policy": "novelty axis may not PASS; no novelty verification was run",
        "violations": novelty_claims,
    }
    for e in novelty_claims:
        issues.append({"severity": "error", "code": "unverified_novelty_claim", "detail": e})

    for e in field_errors:
        issues.append({"severity": "error", "code": "missing_idea_field", "detail": e})
    for e in anchor_errors:
        issues.append({"severity": "error", "code": "invalid_gap_anchor", "detail": e})
    for e in cite_errors:
        issues.append({"severity": "error", "code": "unresolved_citation", "detail": e})
    if exploratory > EXPLORATORY_CAP:
        issues.append({"severity": "error", "code": "exploratory_cap",
                       "detail": f"{exploratory} > {EXPLORATORY_CAP}"})

    # Citation audit across all artifact text.
    texts = collect_texts(workspace)
    bad_cites: List[str] = []
    for path, text in texts.items():
        for m in CITE_RE.finditer(text):
            pid = m.group(1) or m.group(2)
            if pid not in paper_ids:
                bad_cites.append(f"{Path(path).name}:{pid}")
    checks["citation_audit"] = {"ok": not bad_cites, "unresolved": sorted(set(bad_cites))}
    for b in sorted(set(bad_cites)):
        issues.append({"severity": "error", "code": "unresolved_citation", "detail": b})

    # Gap evidence audit.
    gap_bad: List[str] = []
    for gap in gaps:
        if not gap.get("evidence"):
            gap_bad.append(f"{gap.get('gap_id')}: no evidence")
        for e in gap.get("evidence", []):
            if e.lstrip("@") not in paper_ids:
                gap_bad.append(f"{gap.get('gap_id')}: unresolved {e}")
    checks["gap_evidence"] = {"ok": not gap_bad, "errors": gap_bad}
    for b in gap_bad:
        issues.append({"severity": "error", "code": "gap_evidence", "detail": b})

    # Overclaim scan on idea values only.
    overclaims: List[str] = []
    for node in nodes:
        for field in ("idea_title", "insight", "novelty_delta", "falsifiable_claim",
                      "mechanism", "boundary"):
            val = re.sub(r"“[^”]*”|\"[^\"]*\"", "", str(node.get(field) or ""))
            m = OVERCLAIM_RE.search(val)
            if m and any(m.group(0).lower() in (sp.get("text") or "").lower()
                         for sp in (node.get("evidence_spans") or [])):
                m = None
            if m:
                overclaims.append(f"{node.get('id')}:{field}:{m.group(0)}")
    checks["overclaim_scan"] = {"ok": not overclaims, "hits": overclaims}
    for b in overclaims:
        issues.append({"severity": "warn", "code": "overclaim_phrase", "detail": b})

    # Forbidden scope artifacts: no plots, papers, experiments, rebuttals.
    forbidden: List[str] = []
    for path in workspace.rglob("*"):
        if not path.is_file():
            continue
        name = path.name.lower()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".pdf", ".tex", ".svg"}:
            forbidden.append(str(path.relative_to(workspace)))
        if any(part in {"experiments", "experiment_runs", "plots", "figures",
                        "paper", "rebuttal"} for part in path.parts):
            forbidden.append(str(path.relative_to(workspace)))
    checks["scope_audit"] = {"ok": not forbidden, "forbidden_artifacts": sorted(set(forbidden))}
    for b in sorted(set(forbidden)):
        issues.append({"severity": "error", "code": "forbidden_scope_artifact", "detail": b})

    # Final count.
    final_count = len(dag.get("promoted_ids", []))
    checks["final_count"] = {"ok": 1 <= final_count <= MAX_FINAL, "count": final_count}
    if not (1 <= final_count <= MAX_FINAL):
        issues.append({"severity": "error", "code": "final_count",
                       "detail": f"{final_count} not in 1–{MAX_FINAL}"})

    errors = [i for i in issues if i["severity"] == "error"]
    warns = [i for i in issues if i["severity"] == "warn"]
    verdict = "FAIL" if errors else ("WARN" if warns else "PASS")
    audited = {}
    for path in required:
        if path.is_file():
            audited[str(path.relative_to(workspace))] = sha256_file(path)
    audit = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": now_iso(),
        "verdict": verdict,
        "claim_boundary": (
            "Mechanical audit only. It checks artifact presence, ids, citations, DAG shape, "
            "scope, and overclaim phrases. It does NOT judge truth, novelty, feasibility, "
            "scientific validity, or whether an idea is worth pursuing."
        ),
        "audited_input_hashes": audited,
        "checks": checks,
        "issues": issues,
        "counts": {"errors": len(errors), "warnings": len(warns), "ideas": len(nodes)},
    }
    write_json(out / "CRITIC_AUDIT.json", audit)

    lines = [
        "# CRITIC_REPORT — mechanical audit",
        "",
        f"**Verdict:** {verdict}",
        "",
        "> This audit is mechanical only. It does not judge truth, novelty, feasibility, or "
        "scientific validity. Human review is mandatory.",
        "",
        "## Checks",
        "",
        "| Check | Result | Detail |",
        "|-------|--------|--------|",
    ]
    for name, value in checks.items():
        ok = value.get("ok")
        detail = ""
        if name == "dag_structure":
            detail = f"{value.get('nodes')} nodes, {value.get('edges')} edges, acyclic={value.get('acyclic')}"
        elif name == "gap_anchors":
            detail = f"exploratory={value.get('exploratory_count')}/{value.get('cap')}"
        elif name == "final_count":
            detail = f"{value.get('count')} proposals"
        elif value.get("errors"):
            detail = "; ".join(value["errors"][:3])
        elif value.get("missing"):
            detail = ", ".join(value["missing"])
        elif value.get("forbidden_artifacts"):
            detail = ", ".join(value["forbidden_artifacts"][:3])
        lines.append(f"| {name} | {'PASS' if ok else 'FAIL'} | {md_cell(detail)} |")
    lines.append("")
    lines.append("## Issues")
    lines.append("")
    if issues:
        for issue in issues:
            lines.append(f"- [{issue['severity']}] {issue['code']}: {issue['detail']}")
    else:
        lines.append("- None.")
    lines.append("")
    lines.append("## Claim boundary")
    lines.append("")
    lines.append(audit["claim_boundary"])
    lines.append("")
    write_text(out / "CRITIC_REPORT.md", "\n".join(lines))
    return {"verdict": verdict, "errors": len(errors), "warnings": len(warns)}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def stage_all(papers_path: Path, out_dir: Path, direction: str, mode: str,
              api_base: str, model: str, limit: int, max_final: int) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    survey = stage_lit_survey(papers_path, out_dir, direction, mode, api_base, model, limit)
    evidence = stage_evidence(out_dir)
    gap = stage_gap(out_dir, direction)
    matches = stage_matches(out_dir)
    idea = stage_idea(out_dir, max_final)
    critic = stage_critic(out_dir)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": now_iso(),
        "problem_anchor": direction,
        "mode": mode,
        "capability_boundary": (
            "Qwen3.5-0.8B is a grounded formatter/extractor. This run produced idea-stage "
            "artifacts only: no experiments, plots, papers, or rebuttals. Human review required."
        ),
        "stages": {"lit_survey": survey, "evidence": evidence, "gap": gap,
                   "matches": matches, "idea": idea, "critic": critic},
        "artifacts": [
            "literature/verified_papers.json",
            "literature/paper_notes.json",
            "literature/landscape_report.md",
            "literature/GAP_REPORT.md",
            "literature/gaps.json",
            "literature/GAP_ANCHORS.json",
            "literature/VERIFICATION_LOG.md",
            "literature/EVIDENCE_TABLE.json",
            "literature/EVIDENCE_TABLE.md",
            "literature/MATCHES.json",
            "literature/MATCHES.md",
            "refine-logs/IDEA_CANDIDATES.md",
            "refine-logs/IDEA_DAG.json",
            "refine-logs/SEARCH_LOG.md",
            "refine-logs/FINAL_PROPOSAL.md",
            "refine-logs/GAP_ANCHOR_LOG.md",
            "refine-logs/CRITIC_AUDIT.json",
            "refine-logs/CRITIC_REPORT.md",
        ],
    }
    write_json(out_dir / "RUN_SUMMARY.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Optional local Open arXiv retrieval
# ---------------------------------------------------------------------------
def stage_retrieve(query: str, top_k: int, years: List[int], corpus: Path,
                   cache: Path, out: Path) -> int:
    try:
        import pandas as pd  # type: ignore
    except Exception as exc:  # noqa: BLE001
        eprint(f"pandas is required for --retrieve: {exc}")
        return 2
    if cache.exists():
        df = pd.read_parquet(cache)
    else:
        frames = []
        for year in years:
            for path in sorted((corpus / str(year)).glob("*.parquet")):
                try:
                    frames.append(pd.read_parquet(
                        path, columns=["id", "title", "abstract", "update_date",
                                       "categories", "authors"]))
                except Exception:  # noqa: BLE001
                    continue
        if not frames:
            eprint(f"no parquet files under {corpus} for {years}")
            return 2
        df = pd.concat(frames, ignore_index=True)
        df = df[df["abstract"].notna() & df["title"].notna()].copy()
        df["abstract"] = df["abstract"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
        df = df[df["abstract"].str.len() > 200].drop_duplicates(subset=["title"])
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cache, index=False)
        except Exception:  # noqa: BLE001
            pass
    terms = [t for t in re.findall(r"[A-Za-z0-9\-]+", query.lower()) if len(t) > 2]
    if not terms:
        eprint("query has no searchable terms")
        return 2
    pattern = "|".join(re.escape(t) for t in terms)
    mask = df["title"].str.lower().str.contains(pattern, regex=True) | \
        df["abstract"].str.lower().str.contains(pattern, regex=True)
    hits = df[mask]
    if hits.empty:
        eprint("no local corpus hits")
        return 1
    hits = hits.assign(_score=hits["title"].str.lower().str.count(pattern) * 3 +
                       hits["abstract"].str.lower().str.count(pattern))
    hits = hits.sort_values("_score", ascending=False).head(top_k)
    papers = []
    for _, row in hits.iterrows():
        title = str(row["title"]).strip()
        abstract = str(row["abstract"]).strip()
        if not title or not abstract:
            continue
        authors = row.get("authors")
        if hasattr(authors, "tolist"):
            authors = authors.tolist()
        categories = row.get("categories")
        if isinstance(categories, str):
            categories = [categories]
        papers.append({
            "id": f"P{len(papers) + 1}",
            "title": title,
            "authors": authors if isinstance(authors, list) else [],
            "year": int(str(row.get("update_date", ""))[:4]) if str(row.get("update_date", ""))[:4].isdigit() else None,
            "venue": "arXiv",
            "arxiv_id": str(row.get("id") or ""),
            "url": f"https://arxiv.org/abs/{row.get('id')}" if row.get("id") else "",
            "categories": categories if isinstance(categories, list) else [],
            "abstract": abstract[:2000],
            "source": "local-open-arxiv",
        })
    write_json(out, papers)
    eprint(f"wrote {len(papers)} papers to {out}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Reduced SciForge idea-stage pipeline (0.8B grounded formatter).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    def add_mode(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--dry-run", action="store_true",
                        help="deterministic, no network/model (default)")
        sp.add_argument("--live", action="store_true",
                        help="use the local OpenAI-compatible model to rewrite extracted notes")
        sp.add_argument("--api-base", default=DEFAULT_API_BASE)
        sp.add_argument("--model", default=DEFAULT_MODEL)

    sp = sub.add_parser("lit-survey", help="papers -> verified_papers/landscape/GAP_REPORT")
    sp.add_argument("--papers", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--direction", default=DEFAULT_DIRECTION)
    sp.add_argument("--limit", type=int, default=0,
                    help="live mode: process at most N papers through the model")
    sp.add_argument("--source-mode", default="provided",
                    choices=["provided", "local-arxiv"])
    add_mode(sp)

    sp = sub.add_parser("evidence", help="extract verbatim limitation/mechanism spans")
    sp.add_argument("--workspace", required=True)

    sp = sub.add_parser("gap", help="refine GAP_REPORT and write GAP_ANCHORS.json")
    sp.add_argument("--workspace", required=True)
    sp.add_argument("--direction", default=None)

    sp = sub.add_parser("matches", help="match limitation spans to mechanism spans")
    sp.add_argument("--workspace", required=True)

    sp = sub.add_parser("idea", help="4 perspectives, 8-12 roots, 2-round PUCT DAG, 1-3 final")
    sp.add_argument("--workspace", required=True)
    sp.add_argument("--max-final", type=int, default=MAX_FINAL)

    sp = sub.add_parser("critic", help="mechanical citation/pre-screen audit")
    sp.add_argument("--workspace", required=True)

    sp = sub.add_parser("pipeline", help="run all six stages")
    sp.add_argument("--papers", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--direction", default=DEFAULT_DIRECTION)
    sp.add_argument("--limit", type=int, default=0)
    sp.add_argument("--max-final", type=int, default=MAX_FINAL)
    add_mode(sp)

    sp = sub.add_parser("retrieve", help="optional local Open arXiv TF-IDF retrieval")
    sp.add_argument("--query", required=True)
    sp.add_argument("--top-k", type=int, default=4)
    sp.add_argument("--years", type=int, nargs="+", default=[2024, 2025, 2026])
    sp.add_argument("--corpus", default="/workspace/agentic_data/open_arxiv/data")
    sp.add_argument("--cache", default="/tmp/sciforge_open_arxiv_recent.parquet")
    sp.add_argument("--out", required=True)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    mode = "live" if getattr(args, "live", False) else "dry-run"
    try:
        if args.command == "lit-survey":
            if not Path(args.papers).is_file():
                raise SystemExit(f"papers file not found: {args.papers}")
            result = stage_lit_survey(Path(args.papers), Path(args.out), args.direction,
                                      mode, args.api_base, args.model, args.limit,
                                      args.source_mode)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "evidence":
            result = stage_evidence(Path(args.workspace))
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "gap":
            result = stage_gap(Path(args.workspace), args.direction)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "matches":
            result = stage_matches(Path(args.workspace))
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "idea":
            result = stage_idea(Path(args.workspace), args.max_final)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "critic":
            result = stage_critic(Path(args.workspace))
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["verdict"] != "FAIL" else 1
        if args.command == "pipeline":
            result = stage_all(Path(args.papers), Path(args.out), args.direction,
                               mode, args.api_base, args.model, args.limit,
                               args.max_final)
            print(json.dumps({
                "out": str(args.out),
                "mode": result["mode"],
                "stages": result["stages"],
            }, ensure_ascii=False, indent=2))
            return 0 if result["stages"]["critic"]["verdict"] != "FAIL" else 1
        if args.command == "retrieve":
            return stage_retrieve(args.query, args.top_k, args.years,
                                  Path(args.corpus), Path(args.cache), Path(args.out))
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        eprint(f"ERROR: {exc}")
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())