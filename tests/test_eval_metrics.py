#!/usr/bin/env python3
"""CPU-only tests for the public evaluation metrics and frozen slices.

No NPU, no network and no external ``agentic_data`` download is required.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.final.eval_public import rouge_l, tok_f1  # noqa: E402
from evaluation.final.eval_slices import (  # noqa: E402
    DATA_EVAL,
    REQUIRED_KEYS,
    SLICES,
    load_slice,
)

# Expected record counts of the frozen files in data/eval.
# openreview is 95 (load_openreview(100) yields exactly the 95 published rows);
# this is the actual list returned by the loader (the older report used 95).
EXPECTED_COUNTS = {
    "scitldr_test618.json": 618,
    "qasper_val661.json": 661,
    "proposals_190.json": 190,
    "openreview_95.json": 95,
}
SLICE_COUNTS = {filename: count for filename, count in SLICES.values()}


# ---------------------------------------------------------------- metrics ---

def test_identical_text_scores_one():
    text = "The quick brown fox jumps over the lazy dog."
    assert tok_f1(text, text) == pytest.approx(1.0)
    assert rouge_l(text, text) == pytest.approx(1.0)


def test_disjoint_text_scores_zero():
    assert tok_f1("alpha beta gamma", "one two three") == 0.0
    assert rouge_l("alpha beta gamma", "one two three") == 0.0


def test_known_partial_overlap():
    # ref has 6 tokens, hyp is the first 3: precision=1, recall=1/2 -> F1=2/3
    ref = "the cat sat on the mat"
    hyp = "the cat sat"
    assert tok_f1(ref, hyp) == pytest.approx(2.0 / 3.0)
    assert rouge_l(ref, hyp) == pytest.approx(2.0 / 3.0)


def test_known_partial_overlap_lcs():
    # LCS = "a b d" (3 tokens); p = r = 3/4 -> 0.75
    assert rouge_l("a b c d", "a b x d") == pytest.approx(0.75)


def test_empty_inputs_score_zero():
    assert tok_f1("", "anything") == 0.0
    assert tok_f1("anything", "") == 0.0
    assert rouge_l("", "anything") == 0.0
    assert rouge_l("anything", "") == 0.0


def test_normalization_ignores_case_and_punctuation():
    assert tok_f1("Hello, WORLD!", "hello world") == pytest.approx(1.0)
    assert rouge_l("Hello, WORLD!", "hello world") == pytest.approx(1.0)


# ----------------------------------------------------------------- slices ---

def test_manifest_and_slice_files_exist():
    manifest_path = DATA_EVAL / "MANIFEST.json"
    assert manifest_path.is_file(), f"missing {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(EXPECTED_COUNTS) <= set(manifest["slices"])


@pytest.mark.parametrize("filename,expected_count", sorted(EXPECTED_COUNTS.items()))
def test_frozen_slice(filename: str, expected_count: int):
    path = DATA_EVAL / filename
    assert path.is_file(), f"missing frozen slice {path}"

    records = load_slice(path)
    assert len(records) == expected_count
    assert len(records) == SLICE_COUNTS[filename]

    ids = [rec["id"] for rec in records]
    assert len(ids) == len(set(ids)), f"duplicate ids in {filename}"

    for rec in records:
        assert set(rec) == set(REQUIRED_KEYS), f"unexpected keys in {filename}"
        assert isinstance(rec["id"], str) and rec["id"].strip()
        assert isinstance(rec["input"], str) and rec["input"].strip()
        assert isinstance(rec["ref"], str) and rec["ref"].strip()


@pytest.mark.parametrize("filename,expected_count", sorted(EXPECTED_COUNTS.items()))
def test_manifest_checksums_match(filename: str, expected_count: int):
    manifest = json.loads((DATA_EVAL / "MANIFEST.json").read_text(encoding="utf-8"))
    meta = manifest["slices"][filename]
    data = (DATA_EVAL / filename).read_bytes()
    assert meta["count"] == expected_count
    assert meta["bytes"] == len(data)
    assert meta["sha256"] == hashlib.sha256(data).hexdigest()