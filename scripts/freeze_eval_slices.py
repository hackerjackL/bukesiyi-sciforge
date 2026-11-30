#!/usr/bin/env python3
"""Freeze the public evaluation slices into ``data/eval``.

This reuses the exact loader logic from ``evaluation/final/eval_public.py`` and
writes deterministic JSON slices (``{"id", "input", "ref"}`` only) plus a
``MANIFEST.json`` recording counts, sha256 checksums, source paths and the
exact commands used.

Usage:
    AGENTIC_DATA=/workspace/agentic_data python3 scripts/freeze_eval_slices.py
    python3 scripts/freeze_eval_slices.py --pub /workspace/agentic_data

The generated files are what ``eval_public.py --slice ...`` consumes, so the
public evaluation no longer needs the external ``agentic_data`` download.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.final import eval_public as ep  # noqa: E402

DEFAULT_PUB = Path("/workspace/agentic_data")
OUT_DIR = ROOT / "data" / "eval"

# filename -> (dataset, loader call, source paths relative to PUB)
SPECS = [
    {
        "filename": "scitldr_test618.json",
        "dataset": "scitldr",
        "loader": "load_scitldr(618)",
        "source_paths": ["scitldr/Abstract/test/0000.parquet"],
        "call": lambda: ep.load_scitldr(618),
        "freeze_args": "--dataset scitldr --limit 618",
    },
    {
        "filename": "qasper_val661.json",
        "dataset": "qasper",
        "loader": "load_qasper(661)",
        "source_paths": ["qasper/qasper/validation/0000.parquet"],
        "call": lambda: ep.load_qasper(661),
        "freeze_args": "--dataset qasper --limit 661",
    },
    {
        "filename": "proposals_190.json",
        "dataset": "proposals",
        "loader": "load_proposals(190, offset=1200)",
        "source_paths": ["arxiv_research_proposals/train_cot.jsonl"],
        "call": lambda: ep.load_proposals(190, 1200),
        "freeze_args": "--dataset proposals --limit 190 --proposal-offset 1200",
    },
    {
        "filename": "openreview_95.json",
        "dataset": "openreview",
        # `load_openreview` samples then filters; the published 95-row report
        # was produced with --limit 100, which yields exactly the 95 ids.
        "loader": "load_openreview(100)",
        "source_paths": ["openreview_papers_reviews/data/train-*.parquet"],
        "call": lambda: ep.load_openreview(100),
        "freeze_args": "--dataset openreview --limit 100",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pub", default=os.environ.get("AGENTIC_DATA", str(DEFAULT_PUB)),
                    help="external dataset root (default: $AGENTIC_DATA or "
                         "/workspace/agentic_data)")
    ap.add_argument("--out", default=str(OUT_DIR),
                    help="output directory for frozen slices")
    args = ap.parse_args()

    pub = Path(args.pub)
    out_dir = Path(args.out)
    if not pub.is_dir():
        print(f"error: dataset root not found: {pub}", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    # The loaders read the module-level PUB global.
    ep.PUB = pub

    freeze_cmd = (f"AGENTIC_DATA={pub} python3 scripts/freeze_eval_slices.py")
    manifest: dict = {
        "schema": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_root": str(pub),
        "output_dir": "data/eval",
        "format": {"records": ["id", "input", "ref"],
                   "encoding": "utf-8",
                   "json": "ensure_ascii=False, indent=1"},
        "freeze_command": freeze_cmd,
        "slices": {},
    }

    for spec in SPECS:
        records = spec["call"]()
        clean = [{"id": str(r["id"]), "input": str(r["input"]), "ref": str(r["ref"])}
                 for r in records]
        ids = [r["id"] for r in clean]
        if len(ids) != len(set(ids)):
            print(f"error: duplicate ids in {spec['dataset']}", file=sys.stderr)
            return 1

        path = out_dir / spec["filename"]
        path.write_text(json.dumps(clean, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
        size = path.stat().st_size
        digest = sha256_file(path)
        manifest["slices"][spec["filename"]] = {
            "dataset": spec["dataset"],
            "loader": spec["loader"],
            "count": len(clean),
            "sha256": digest,
            "bytes": size,
            "source_paths": [str(pub / p) for p in spec["source_paths"]],
            "freeze_command": (
                f"AGENTIC_DATA={pub} python3 scripts/freeze_eval_slices.py"),
            "eval_command": (
                f"python3 evaluation/final/eval_public.py {spec['freeze_args']} "
                f"--slice data/eval/{spec['filename']} --tag frozen"),
        }
        print(f"wrote {path} ({len(clean)} records, {size} bytes, sha256={digest})")

    (out_dir / "MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / 'MANIFEST.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())