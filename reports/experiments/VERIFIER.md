# Learned verifier / decision model (2026-10-23)

## What it is

A pairwise/pointwise verifier for SciForge candidates. It is **not** a new
generator and **not** an autonomous decision maker:

```
candidate text + evidence papers
  -> frozen Qwen3.5-0.8B base encoder (last-token hidden, 1024-d)
  -> + 10 handcrafted evidence features            (input 1034 = 1024 + 10)
  -> MLP 1034 -> 256 -> 64 -> 5  (3 Linear layers, GELU between)
  -> grounded / novelty / feasibility / testability / overall (1-5)
```

The deterministic 6-axis + fidelity score remains the baseline; both rankings
are stored in `DECISION.json`. The verifier only re-ranks already-generated
candidates; it cannot invent a candidate.

## Data

- 622 paper groups = 597 training groups (`data/agentic/raw/train_groups.jsonl`)
  + 25 held-out groups (`data/agentic/benchmark_groups.json`).
- 4,158 candidates from the deterministic SciForge idea stage (`IDEA_DAG.json`).
- Every candidate was scored 1-5 on groundedness, novelty, feasibility,
  testability and overall. Raw records: `data/verifier/reference_scores.jsonl.gz`;
  parsed scores: `data/verifier/reference_scores_parsed.jsonl`.
- Split is by **group**, not by candidate: 3,988 train / 170 held-out
  candidates; a held-out group never appears in training.

## Held-out results (25 groups, 170 candidates)

| metric | learned verifier | deterministic baseline |
|---|---|---|
| pairwise accuracy | **0.852** (357 pairs) | 0.669 |
| top-1, tie-aware | **0.60** | 0.40 |
| top-3 recall | **0.92** | 0.72 |
| Spearman (overall) | **0.653** | — |

Tie-aware top-1 means: if the verifier's first choice has the same reference
overall score as the group's best, it counts as correct. Exact top-1 is 0.32
for the verifier and 0.28 for the mechanical baseline; reference scores have many ties, so the tie-aware/top-3 numbers are the
meaningful ones. The learned verifier is a clear improvement over the mechanical
ranking, but it is **not** human gold.

At runtime, `score_run.py` also writes `refine-logs/RECOMMENDATION.md`: the
single top-ranked candidate with its verbatim evidence and DOI. This is a
verifier ranking over the existing pool, not a new idea and not human gold.

## Artifacts

- `refine-logs/RECOMMENDATION.md` — single recommended candidate (runtime)
- `data/verifier/candidates.jsonl` — candidate texts + deterministic features
- `data/verifier/reference_scores_parsed.jsonl` — 1-5 labels
- `data/verifier/features.npz` — frozen hidden states + features (cached)
- `data/verifier/verifier.pt` — MLP head + normalization (1.1 MB)
- `reports/experiments/verifier_heldout_metrics.json` — machine-readable metrics
- `scripts/verifier/{build_candidates,score_candidates,train_verifier,score_run,verifier_lib}.py`

## Reproduce

```bash
python3 scripts/verifier/build_candidates.py --workers 8
python3 scripts/verifier/score_candidates.py --workers 4
python3 scripts/verifier/train_verifier.py
python3 scripts/verifier/score_run.py --run-dir frontend/demo/out --device npu:1
```

## Limitations

- Reference labels are a proxy; no human preference study.
- The verifier re-ranks deterministic candidates; it does not improve the
  generator's novelty.
- 25 held-out groups is small; the confidence interval on top-1 is wide.
- The head is trained on base-model hidden states; an SFT encoder may shift
  the feature distribution and requires recalibration.
- The training pool (4,158 candidates) came from an earlier deterministic
  generator. The current runtime uses Qwen3.5-0.8B-written proposals, so the
  text distribution has shifted further; scores are a ranking prior, not a
  calibrated probability. Only one released verifier is kept in the repository.
- The verifier ranks candidates but does not verify that a proposed mechanism
  is scientifically appropriate; the critic checks verbatim evidence, not
  mechanism validity.