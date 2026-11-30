---
name: sciforge-lit-survey
description: "Reduced SciForge universal-retrieval for the idea stage. Use supplied papers and optional local arXiv metadata to write literature/verified_papers.json, landscape_report.md, and GAP_REPORT.md with GAP-xx ids, gap types, and evidence keys. The 0.8B model is a grounded formatter/extractor; human review is required. No experiments, plots, or paper writing."
whenToUse: "Use first when the user provides a paper set or asks for a literature survey / gap report in the SciForge idea stage."
---

# sciforge-lit-survey — reduced universal-retrieval

> **Model role.** Qwen3.5-0.8B is a **grounded formatter/extractor**, not an
> autonomous scientist. It may copy, shorten, and label text from the supplied
> abstracts. It must not add facts, numbers, venues, citations, or related work.
> **A human must review every artifact before it is used as a research claim.**

## When to use

Use this skill first, when the user supplies a paper set (or asks to retrieve
one) and wants a literature landscape plus a machine-anchored gap list.

## Input

- A JSON list of papers, or `{"papers": [...]}`. Each paper needs `title` and
  `abstract`; `year`, `venue`, `authors`, `url`, `arxiv_id`, `categories`, and an
  optional `limitations` note are accepted.
- Optional local arXiv retrieval (no network): `retrieve` subcommand over the
  local Open arXiv parquet corpus. This is slow on a cold cache; prefer a
  supplied paper set for demos.

## Outputs (all under the chosen workspace)

| File | Content |
|---|---|
| `literature/verified_papers.json` | paper records + verification status + recency ratio |
| `literature/landscape_report.md` | clusters, method families, timeline, per-paper notes, gap section |
| `literature/GAP_REPORT.md` | `GAP-xx` table and details: id, type, statement, evidence keys, priority |
| `literature/paper_notes.json` | per-paper problem / method / finding / limitation |
| `literature/gaps.json` | machine-readable gap list |
| `literature/VERIFICATION_LOG.md` | what was and was not verified |

## Rules

1. **Gap types** are exactly: `contradiction`, `unsolved_node`, `method_blank`,
   `data_blank`, `generalization_blank`.
2. Every gap carries **at least one evidence key** (`@P1`, `@P2`, ...) that
   resolves to a paper in `verified_papers.json`.
3. An `unstated_limitation` gap is an **evidence gap**, not proof that no
   limitation exists. A `cross_paper_connection` gap is a low-confidence lexical
   candidate, not a validated gap.
4. `landscape_report.md` §Gap identification and `GAP_REPORT.md` must agree.
5. Verification is **provided/local-metadata only**. The live 3-layer
   arXiv → CrossRef → Semantic Scholar protocol is out of scope; never label a
   paper "verified" on the basis of this skill alone.
6. Do not run experiments, plot, or write a paper.

## Commands

### Dry-run (deterministic; no model, no network)

```bash
python3 .agents/skills/_sciforge_common/sciforge.py lit-survey \
  --papers tests/fixtures/papers_demo.json \
  --out frontend/demo/out \
  --direction "Efficient long-context sequence modelling on Ascend NPU" \
  --dry-run
```

### Evidence spans (deterministic, after the survey)

```bash
python3 .agents/skills/_sciforge_common/sciforge.py evidence \
  --workspace frontend/demo/out
```

This writes `literature/EVIDENCE_TABLE.{json,md}`: verbatim limitation,
mechanism, result and setting sentences copied from each abstract. It does not
call a model and does not add text.

### Live (local OpenAI-compatible server on port 18120 (the base model started by `bash frontend/bukesiyi-sciforge/start.sh`))

```bash
python3 .agents/skills/_sciforge_common/sciforge.py lit-survey \
  --papers tests/fixtures/papers_demo.json \
  --out frontend/demo/out_live \
  --direction "Efficient long-context sequence modelling on Ascend NPU" \
  --live --api-base http://127.0.0.1:18120/v1 --model qwen3.5-0.8b --limit 4
```

Live mode asks the model to rewrite each paper's four note fields from its own
title+abstract. Missing or unparseable fields fall back to the extractive
baseline and are labelled in `field_sources`; a model failure never invents a
field.

### Optional local arXiv retrieval

```bash
python3 .agents/skills/_sciforge_common/sciforge.py retrieve \
  --query "linear attention long context efficiency" --top-k 4 \
  --years 2024 2025 2026 --out frontend/demo/retrieved_papers.json

# Then feed the retrieved list to the survey with local-metadata provenance:
python3 .agents/skills/_sciforge_common/sciforge.py lit-survey \
  --papers frontend/demo/retrieved_papers.json \
  --out frontend/demo/out_local --source-mode local-arxiv --dry-run
```

The retrieval path is optional and slow on a cold parquet cache; a supplied
paper set is the recommended demo path.

## Hand-off check

- [ ] `jq '.papers | length' literature/verified_papers.json` matches the input.
- [ ] Every `GAP-xx` in `GAP_REPORT.md` has an `@P#` key that exists.
- [ ] No artifact contains a claim that a paper was live-verified.
- [ ] Human has reviewed the gap statements before running `sciforge-gap`.