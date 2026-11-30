---
name: sciforge-gap
description: "Refine the SciForge GAP_REPORT and build gap anchors. Deduplicates gaps, re-validates evidence keys, assigns anchor terms and anchor questions, and writes literature/GAP_ANCHORS.json plus a refined GAP_REPORT.md. The 0.8B model is a grounded formatter; human review is required. No experiments, plots, or paper writing."
whenToUse: "Use after sciforge-lit-survey and before sciforge-idea, when the gap list needs refinement or stable gap anchors."
---

# sciforge-gap — gap refinement and anchors

> **Model role.** Qwen3.5-0.8B is a **grounded formatter**, not a gap discoverer.
> This stage is deterministic bookkeeping over the gap list produced from
> supplied evidence. **Human review is required** before a gap is treated as
> established.

## When to use

Use after `sciforge-lit-survey`, when `literature/gaps.json` and
`literature/GAP_REPORT.md` exist and the idea stage needs stable `GAP-xx`
anchors.

## Job

1. Load `literature/gaps.json` and `literature/verified_papers.json`.
2. Drop any gap whose evidence no longer resolves to a supplied paper.
3. Deduplicate by normalized statement.
4. Re-assign `GAP-01 ... GAP-nn` in report order.
5. For each gap, compute:
   - `anchor_terms` — the load-bearing terms from the statement and evidence;
   - `anchor_question` — one question the idea stage may answer;
   - `suggested_perspectives` — a subset of `theoretical`, `computational`,
     `qualitative`, `empirical`;
   - `status` — `open`.
6. Rewrite `literature/GAP_REPORT.md` and write `literature/GAP_ANCHORS.json`.

## Rules

- **No new facts.** This stage never adds a paper, a number, or a mechanism.
- A gap keeps its original `gap_type` from the fixed SciForge vocabulary:
  `contradiction`, `unsolved_node`, `method_blank`, `data_blank`,
  `generalization_blank`.
- Evidence keys must be `@P#` and resolve to `verified_papers.json`.
- An `unstated_limitation` gap stays labelled as an evidence gap; do not upgrade
  it to a substantive gap.
- Do not run experiments, plot, or write a paper.

## Commands

### Dry-run (recommended; deterministic)

```bash
python3 .agents/skills/_sciforge_common/sciforge.py gap \
  --workspace frontend/demo/out
```

Optional explicit problem anchor:

```bash
python3 .agents/skills/_sciforge_common/sciforge.py gap \
  --workspace frontend/demo/out \
  --direction "Efficient long-context sequence modelling on Ascend NPU"
```

### Limitation × mechanism matches (after the gap stage)

```bash
python3 .agents/skills/_sciforge_common/sciforge.py matches \
  --workspace frontend/demo/out
```

This writes `literature/MATCHES.{json,md}`. Each match links one verbatim
limitation span to one verbatim mechanism span using deterministic lexical
overlap, a shared-metric bonus, a redundancy penalty and a mechanism-usage
penalty. It is a candidate connection, not a validated gap.

### Live

This stage has no model call by design: gap refinement must stay auditable.
To run the whole chain live from paper extraction, use the `pipeline` command
with `--live` (the survey stage is the only model-backed stage):

```bash
python3 .agents/skills/_sciforge_common/sciforge.py pipeline \
  --papers tests/fixtures/papers_demo.json --out frontend/demo/out_live \
  --direction "Efficient long-context sequence modelling on Ascend NPU" \
  --live --api-base http://127.0.0.1:18120/v1 --model qwen3.5-0.8b --limit 4
```

## Hand-off check

- [ ] `literature/GAP_ANCHORS.json` has the same gap ids as `GAP_REPORT.md`.
- [ ] Every gap has non-empty `evidence`, `anchor_terms`, and `anchor_question`.
- [ ] No gap was silently deleted without a warning on stderr.
- [ ] Human has reviewed the refined statements before `sciforge-idea`.