#!/usr/bin/env python3
"""Frozen evaluation slices for the public benchmarks.

The frozen slices under ``data/eval`` make the public evaluation
self-contained: no dependency on the external ``/workspace/agentic_data``
download is needed at evaluation time.

This module deliberately has no heavy dependencies (no pandas / no torch) so
it can be imported by CPU-only tests.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_EVAL = ROOT / "data" / "eval"

# name -> filename, expected record count
SLICES: dict[str, tuple[str, int]] = {
    "scitldr": ("scitldr_test618.json", 618),
    "qasper": ("qasper_val661.json", 661),
    "proposals": ("proposals_190.json", 190),
    "openreview": ("openreview_95.json", 95),
}

REQUIRED_KEYS = ("id", "input", "ref")


def load_slice(path: str | Path) -> list[dict]:
    """Load a frozen slice and validate its records."""
    path = Path(path)
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"{path}: expected a JSON list, got {type(records).__name__}")
    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"{path}: record {i} is not an object")
        if set(rec) != set(REQUIRED_KEYS):
            raise ValueError(
                f"{path}: record {i} has keys {sorted(rec)}, expected {list(REQUIRED_KEYS)}")
        for key in REQUIRED_KEYS:
            if not isinstance(rec[key], str) or not rec[key].strip():
                raise ValueError(f"{path}: record {i} has empty/non-string {key!r}")
    ids = [rec["id"] for rec in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate ids in slice")
    return records


def load_named_slice(name: str) -> list[dict]:
    """Load a slice by its short dataset name (``scitldr``, ``qasper`` ...)."""
    if name not in SLICES:
        raise KeyError(f"unknown slice {name!r}; known: {sorted(SLICES)}")
    return load_slice(DATA_EVAL / SLICES[name][0])