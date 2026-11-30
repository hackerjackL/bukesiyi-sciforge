#!/usr/bin/env python3
"""Fetch real arXiv metadata for a query (or explicit ids) and cache it.

Language policy:
  - arXiv metadata is English. Any non-English query (CJK, etc.) is rewritten
    to English search keywords by the LOCAL Qwen endpoint (real model, no
    hardcoded phrase list). If the local model is down, retrieval fails loudly
    instead of silently dropping Chinese terms.
  - English queries are passed through (optional light rewrite only if asked).

Usage:
    python3 scripts/retrieval/fetch_arxiv.py --query "农业病虫害目标检测" --limit 8 \
        --out /tmp/retrieval.json --metadata \
        --llm-base http://127.0.0.1:18120/v1
    python3 scripts/retrieval/fetch_arxiv.py --ids 2412.06464,2205.14135 --out ...
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

CJK_RE = re.compile(r"[㐀-鿿豈-﫿぀-ヿ가-힯]")
# Also treat fullwidth / CJK punctuation blocks as non-ASCII scientific text
NON_LATIN_RE = re.compile(r"[^\x00-\x7F]")

STOP = {
    "the", "a", "an", "of", "for", "and", "or", "on", "in", "with", "to",
    "via", "using", "from", "by", "is", "are", "we", "our", "this", "that",
    "method", "methods", "approach", "study", "based", "toward", "towards",
}


def has_cjk(text: str) -> bool:
    return bool(CJK_RE.search(text or ""))


def is_mostly_non_english(text: str) -> bool:
    """True when the query is not a plain English/arXiv-friendly string."""
    t = (text or "").strip()
    if not t:
        return False
    if has_cjk(t):
        return True
    # e.g. Japanese kana / Hangul without CJK ideographs already covered; keep simple
    letters = [c for c in t if c.isalpha()]
    if not letters:
        return False
    ascii_letters = sum(1 for c in letters if "a" <= c.lower() <= "z")
    return ascii_letters / len(letters) < 0.6


def query_terms(query: str):
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", query or "")]
    kept = [w for w in words if w.lower() not in STOP]
    return kept if kept else words


def _http_json(url: str, payload: dict, timeout: float = 90.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer local-placeholder",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def llm_rewrite_query(
    query: str,
    llm_base: str,
    llm_model: str,
    timeout: float = 90.0,
) -> str:
    """Ask the local model for English arXiv keywords. No glossary."""
    base = (llm_base or "").rstrip("/")
    if not base:
        raise RuntimeError("llm_base is empty; cannot rewrite non-English query")
    url = base + "/chat/completions"
    system = (
        "You translate a research question into one concise English arXiv search query. "
        "Output only the English query, 3-8 words, no Chinese, no quotes, no explanation. "
        "Do not answer the research question.\n"
        "Examples:\n"
        "农业病虫害目标检测 -> agricultural pest object detection\n"
        "蛋白质结构预测不确定性 -> protein structure prediction uncertainty\n"
        "面向本科课程：如何检测大语言模型生成的伪造引用 -> "
        "large language model citation fabrication detection\n"
        "珊瑚礁白化预测 -> coral reef bleaching prediction\n"
        "城市热岛缓解 -> urban heat island mitigation"
    )
    body = _http_json(
        url,
        {
            "model": llm_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": query},
            ],
            "max_tokens": 64,
            "temperature": 0.0,
            "stream": False,
        },
        timeout=timeout,
    )
    text = body["choices"][0]["message"]["content"] or ""
    # Keep only latin tokens / hyphenated terms
    terms = re.findall(r"[A-Za-z][A-Za-z0-9-]{1,}", text)
    if not terms:
        raise RuntimeError(f"local model returned no English terms: {text!r}")
    return " ".join(terms[:8])


def resolve_query(query: str, llm_base: str, llm_model: str) -> tuple[str, str]:
    """Return (resolved_query, method)."""
    q = (query or "").strip()
    if not q:
        raise RuntimeError("empty query")
    if not is_mostly_non_english(q):
        return q, "passthrough-en"
    if not llm_base:
        raise RuntimeError(
            f"query is not English ({q!r}) and --llm-base was not provided; "
            "start the local model and pass --llm-base"
        )
    rewritten = llm_rewrite_query(q, llm_base, llm_model)
    return rewritten, "local-llm"


def fetch(url: str, retries: int = 2) -> bytes:
    last = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url, headers={"User-Agent": "SciForge/1.0 (local-research; +https://arxiv.org/help/api)"}
        )
        try:
            # Keep the whole retry budget below the UI's 120 s call timeout.
            with urllib.request.urlopen(req, timeout=45) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            last = exc
            # 429/503 means the API is throttling us; back off longer.
            import time

            wait = 8.0 * (attempt + 1) if exc.code in (429, 503) else 1.5 * (attempt + 1)
            time.sleep(wait)
        except Exception as exc:  # noqa: BLE001
            last = exc
            # arXiv rate-limits aggressive clients; back off and retry.
            import time

            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"arXiv fetch failed after {retries} tries: {last}")


def parse(xml: bytes):
    root = ET.fromstring(xml)
    out = []
    for e in root.findall("a:entry", NS):
        aid = e.findtext("a:id", default="", namespaces=NS).rsplit("/", 1)[-1]
        aid = re.sub(r"v\d+$", "", aid)
        title = " ".join((e.findtext("a:title", default="", namespaces=NS) or "").split())
        abstract = " ".join((e.findtext("a:summary", default="", namespaces=NS) or "").split())
        published = e.findtext("a:published", default="", namespaces=NS)
        authors = [
            a.findtext("a:name", default="", namespaces=NS) for a in e.findall("a:author", NS)
        ]
        cats = [c.get("term") for c in e.findall("a:category", NS)]
        doi = e.findtext("arxiv:doi", default="", namespaces=NS) or f"10.48550/arXiv.{aid}"
        out.append(
            {
                "id": aid,
                "title": title,
                "authors": authors,
                "year": int(published[:4]) if published[:4].isdigit() else None,
                "venue": "arXiv",
                "categories": cats,
                "url": f"https://arxiv.org/abs/{aid}",
                "doi": doi,
                "abstract": abstract,
                "limitations": "",
            }
        )
    return out


def arxiv_search(resolved: str, limit: int):
    words = query_terms(resolved)[:6]
    if not words:
        raise SystemExit(f"no English search terms after rewrite: {resolved!r}")
    q_and = urllib.parse.quote(" AND ".join(f"all:{w}" for w in words[:4]))
    url = (
        "https://export.arxiv.org/api/query?search_query="
        + q_and
        + f"&start=0&max_results={limit}&sortBy=relevance"
    )
    papers = parse(fetch(url))
    if len(papers) < 2:
        q_or = urllib.parse.quote(" OR ".join(f"all:{w}" for w in words))
        url = (
            "https://export.arxiv.org/api/query?search_query="
            + q_or
            + f"&start=0&max_results={limit}&sortBy=relevance"
        )
        papers = parse(fetch(url))
    return papers, words


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", default="")
    ap.add_argument("--ids", default="")
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--metadata", action="store_true")
    ap.add_argument(
        "--llm-base",
        default=os.environ.get("SCIFORGE_IDEA_BASE_URL", "http://127.0.0.1:18120/v1"),
    )
    ap.add_argument(
        "--llm-model",
        default=os.environ.get("SCIFORGE_IDEA_MODEL", "qwen3.5-0.8b"),
    )
    args = ap.parse_args()

    resolve_method = "ids"
    resolved = args.query
    if args.ids:
        url = (
            "https://export.arxiv.org/api/query?id_list="
            + urllib.parse.quote(args.ids)
            + f"&max_results={args.limit}"
        )
        papers = parse(fetch(url))
    elif args.query:
        try:
            resolved, resolve_method = resolve_query(
                args.query, args.llm_base, args.llm_model
            )
        except Exception as exc:  # noqa: BLE001 — surface model/network failures clearly
            raise SystemExit(
                f"query rewrite failed via local model ({args.llm_base}): {exc}"
            ) from exc
        print(f"resolved query: {resolved}  [{resolve_method}]", file=sys.stderr)
        papers, _words = arxiv_search(resolved, args.limit)
    else:
        raise SystemExit("need --query or --ids")

    if not papers:
        raise SystemExit("no papers returned")

    query_words = query_terms(resolved)
    if query_words:

        def relevance(p):
            title = str(p.get("title", "")).lower()
            abstract = str(p.get("abstract", "")).lower()
            return sum(
                3 if w.lower() in title else (1 if w.lower() in abstract else 0)
                for w in query_words
            )

        papers.sort(key=relevance, reverse=True)
        need = max(2, int(len(query_words) * 0.5 + 0.999))

        def covered(p):
            text = (str(p.get("title", "")) + " " + str(p.get("abstract", ""))).lower()
            return sum(1 for w in query_words if w.lower() in text)

        kept = [p for p in papers if covered(p) >= need]
        if len(kept) >= 2:
            papers = kept

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = papers
    if args.metadata:
        from datetime import datetime, timezone

        payload = {
            "schema_version": "1.0",
            "source": "arxiv-api",
            "query": args.query,
            "resolved_query": resolved,
            "resolve_method": resolve_method,
            "retrieved_at": datetime.now(timezone.utc)
            .astimezone()
            .isoformat(timespec="seconds"),
            "papers": papers,
        }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        json.dumps(
            {
                "n": len(papers),
                "out": str(out),
                "resolved_query": resolved,
                "resolve_method": resolve_method,
                "titles": [p["title"] for p in papers],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
