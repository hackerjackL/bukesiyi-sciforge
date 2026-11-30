---
name: sciforge-critic
description: "Mechanical pre-screen, verbatim-evidence, template, number, and language audit for the SciForge idea stage. Checks artifact presence, DAG shape, idea fields, gap anchors, evidence keys, verbatim spans, title duplication/template cues, unsourced numbers, language mirroring, overclaim phrases, and forbidden scope artifacts, then writes a PASS/WARN/FAIL audit. It does not judge truth, novelty, feasibility, or scientific validity. The 0.8B model is a grounded formatter; human review is required."
whenToUse: "Use last, after sciforge-idea, to run a mechanical audit before a human reviews the proposals."
---

# sciforge-critic — mechanical audit only

> **Model role.** Qwen3.5-0.8B is a **grounded formatter**, not a reviewer.
> Human review is required.
>
> **Claim boundary.** This skill is a **mechanical auditor**, not a reviewer.
> It can say that an artifact is missing, an id does not resolve, a field is
> empty, or an overclaim phrase appears. It **cannot** say that an idea is true,
> novel, feasible, or scientifically valid. The 0.8B model is not used to judge
> those properties. **Human review is mandatory.**

## When to use

Use after `sciforge-idea`, before a human reads `FINAL_PROPOSAL.md`.

## Checks

| Check | What it verifies |
|---|---|
| artifact presence | the required literature and refine-log files exist |
| DAG structure | unique ids, no dangling edges, acyclic; 1–3 model proposals or 8–12 deterministic roots |
| required fields | every idea has the six fields, 6-axis pre-screen, evidence ids |
| gap anchors | every idea cites an existing `GAP-xx`; exploratory slots are omitted unless backed by a real evidence pair |
| idea citations | every evidence id resolves to `verified_papers.json` |
| citation audit | every `[P#]` / `@P#` in the artifacts resolves |
| gap evidence | every gap has at least one resolvable evidence key |
| evidence verbatim | every evidence span is an exact substring of its cited abstract |
| match links | every root points to a match in `MATCHES.json` |
| template audit | no duplicate titles, no legacy template cues, no shared-prefix group > 3 |
| number audit | every number in a proposal appears in the supplied papers/DOIs/spans |
| language audit | candidate language matches the direction; Chinese runs carry localized text and preserve both verbatim spans |
| novelty claim audit | no idea has `novelty = PASS` or a score above 0.5 |
| overclaim scan | flags "SOTA", "breakthrough", "for the first time", "proves", etc. |
| scope audit | no plots, PDFs, LaTeX, paper, experiment, or rebuttal artifacts |
| final count | 1–3 ranked proposals |

## Outputs

| File | Content |
|---|---|
| `refine-logs/CRITIC_AUDIT.json` | verdict, checks, issues, `audited_input_hashes`, claim boundary |
| `refine-logs/CRITIC_REPORT.md` | human-readable check table and issue list |

Verdict: `PASS` (no errors/warnings), `WARN` (warnings only), `FAIL` (errors).

## Rules

- Never rewrite an idea to make it pass. Report and stop.
- Never issue a truth, novelty, or feasibility verdict.
- Never run an experiment, plot, or write a paper.
- A `PASS` means "mechanically consistent", not "scientifically valid".

## Commands

### Dry-run / mechanical audit (no model needed)

```bash
python3 .agents/skills/_sciforge_common/sciforge.py critic \
  --workspace frontend/demo/out
```

Exit code is `0` for PASS/WARN and `1` for FAIL.

### Live

The audit has no model call by design. To run the whole chain live, use:

```bash
python3 .agents/skills/_sciforge_common/sciforge.py pipeline \
  --papers tests/fixtures/papers_demo.json --out frontend/demo/out_live \
  --direction "Efficient long-context sequence modelling on Ascend NPU" \
  --live --api-base http://127.0.0.1:18120/v1 --model qwen3.5-0.8b --limit 4
```

## Hand-off check

- [ ] `CRITIC_AUDIT.json` verdict is `PASS` or an understood `WARN`.
- [ ] No error issue remains.
- [ ] A human has read `FINAL_PROPOSAL.md` and the audit's claim boundary.
- [ ] No downstream experiment/paper step is started from this idea stage
      without a human decision.