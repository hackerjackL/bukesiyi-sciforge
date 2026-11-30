#!/usr/bin/env python3
"""Convert local PDF / DOCX / Markdown / text files into a local corpus.

This is the local-knowledge-base path: no network and no cloud upload. Each
file becomes one paper record with extracted text; the same evidence engine and
Qwen proposal stage then run over it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
import zipfile
from pathlib import Path


def pdf_text(path: Path) -> tuple[str, str | None]:
    try:
        import pymupdf
        with pymupdf.open(path) as doc:
            text = "\n".join(page.get_text("text") for page in doc)
            title = None
            if doc.page_count:
                lines = []
                for block in doc[0].get_text("dict").get("blocks", []):
                    for line in block.get("lines", []):
                        value = "".join(s.get("text", "") for s in line.get("spans", [])).strip()
                        if not value:
                            continue
                        size = max((float(s.get("size", 0)) for s in line.get("spans", [])), default=0)
                        if re.match(r"(?i)^(arxiv:|published as|preprint|under review)", value):
                            continue
                        lines.append((size, value))
                if lines:
                    top = max(size for size, _ in lines)
                    title_lines = [value for size, value in lines if abs(size - top) < 0.2]
                    if title_lines:
                        title = re.sub(r"\s+", " ", " ".join(title_lines)).strip(" :")
            return text, title
    except Exception:
        pass
    try:
        from pypdf import PdfReader
        return "\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages), None
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"cannot parse PDF {path.name}: {exc}")


def docx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8", errors="ignore")
    xml = re.sub(r"</w:p>", "\n", xml)
    return re.sub(r"<[^>]+>", " ", xml)


def html_text(text: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", text)
    text = re.sub(r"(?i)<br\s*/?>|</p>", "\n", text)
    return re.sub(r"<[^>]+>", " ", text)


def extract(path: Path) -> tuple[str, str | None]:
    suffix = path.suffix.lower()
    title_hint = None
    if suffix == ".pdf":
        text, title_hint = pdf_text(path)
    elif suffix == ".docx":
        text = docx_text(path)
    else:
        text = path.read_text(encoding="utf-8", errors="ignore")
        if suffix in {".html", ".htm"}:
            text = html_text(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFKC", text)
    # Join PDF line-wrap hyphenation: "mod-\nels" -> "models"; keep real compounds.
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)
    text = re.sub(r"-\n(?=[a-z])", "-", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip(), title_hint


def infer_title(text: str, path: Path) -> str:
    for line in text.splitlines()[:20]:
        line = line.strip(" #*-")
        if 8 <= len(line) <= 180 and not line.lower().startswith(("abstract", "doi", "arxiv")):
            return line
    return path.stem.replace("_", " ").replace("-", " ")


def strip_front_matter(text: str, title: str) -> str:
    """Start at the abstract and drop the title/DOI/arXiv header."""
    lines = [line.strip() for line in text.splitlines()]
    for i, line in enumerate(lines[:40]):
        if line.strip(" #*-").lower() in {"abstract", "摘要"}:
            lines = lines[i + 1:]
            break
    title_norm = re.sub(r"\s+", " ", title).strip().lower()
    out, started = [], False
    for raw in lines:
        line = raw.strip()
        if not started:
            if not line:
                continue
            plain = re.sub(r"\s+", " ", line.strip(" #*-")).strip()
            low = plain.lower()
            if title_norm and (low in title_norm or title_norm in low):
                continue
            if low in {"abstract", "summary", "摘要"}:
                continue
            if re.match(r"(?i)^(doi|arxiv|https?://|published|received|accepted|copyright|©)", plain):
                continue
            started = True
        out.append(raw)
    return "\n".join(out).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--files", nargs="+", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    papers, manifest = [], []
    for i, src in enumerate(args.files, 1):
        path = Path(src)
        if not path.is_file():
            continue
        text, title_hint = extract(path)
        if len(text) < 100:
            continue
        title = title_hint or infer_title(text, path)
        body = strip_front_matter(text, title)
        head = text[:3000]
        doi_m = re.search(
            r"(?i)(?:doi\s*[:：]?\s*|https?://doi\.org/)(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)",
            head)
        arxiv_m = re.search(r"(?i)arxiv:\s*(\d{4}\.\d{4,5})(?:v\d+)?", text[:12000])
        if not arxiv_m:
            arxiv_m = re.search(r"(?i)10\.48550/arxiv\.(\d{4}\.\d{4,5})", head)
        year_m = re.search(r"(?i)(?:©|copyright|published as[^\n]{0,80})\s*((?:19|20)\d{2})", head)
        year = int(year_m.group(1)) if year_m else None
        if arxiv_m:
            year = 2000 + int(arxiv_m.group(1)[:2])
        pid = f"D{i}"
        url = f"https://arxiv.org/abs/{arxiv_m.group(1)}" if arxiv_m else ""
        papers.append({
            "id": pid, "title": title, "authors": [], "year": year,
            "venue": "Local knowledge base", "url": url, "arxiv_id": arxiv_m.group(1) if arxiv_m else "",
            "doi": doi_m.group(1) if doi_m else "",
            "categories": ["local"], "abstract": body[:8000], "source": "local-kb",
            "kb_file": path.name,
        })
        manifest.append({
            "id": pid, "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "chars": len(text), "title": title, "doi": doi_m.group(1) if doi_m else None,
            "arxiv_id": arxiv_m.group(1) if arxiv_m else None,
        })
    if len(papers) < 2:
        raise SystemExit("need at least two readable local documents")
    doc = {
        "schema_version": "1.0", "source": "local-kb",
        "created_at": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).astimezone().isoformat(timespec="seconds"),
        "papers": papers,
    }
    (out / "papers.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "KB_MANIFEST.json").write_text(json.dumps(
        {"schema_version": "1.0", "source": "local-kb", "files": manifest},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n": len(papers), "out": str(out),
                      "titles": [p["title"] for p in papers]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
