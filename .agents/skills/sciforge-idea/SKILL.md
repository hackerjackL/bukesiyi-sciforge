---
name: sciforge-idea
description: "Reduced SciForge idea-discovery. Generates 3-12 evidence-backed candidates (8-12 when the corpus permits) from verbatim limitation and mechanism spans, applies a 6-axis pre-screen, runs a 2-round PUCT-style DAG search (roots + crossover children), and writes 1-3 ranked proposals with IDEA_DAG.json, SEARCH_LOG.md, FINAL_PROPOSAL.md, and GAP_ANCHOR_LOG.md. Titles and claims are assembled from supplied abstracts, not from fixed domain templates; Chinese inputs produce Chinese framing with English verbatim quotes. The 0.8B model is a grounded formatter; human review is required. No experiments, plots, or paper writing."
whenToUse: "Use after sciforge-gap when the user asks for research ideas, candidate directions, or a ranked idea DAG."
---

# sciforge-idea — reduced idea-discovery

> **Model role.** Qwen3.5-0.8B is a **grounded formatter**, not an autonomous
> idea generator. It recombines supplied gap and note text into a fixed proposal
> skeleton. It does **not** verify novelty, truth, feasibility, or scientific
> value. **Human review is required; the output is candidate material for
> human screening.**

## When to use

Use after `sciforge-gap`, when `literature/gaps.json` is ready and the user asks
for research ideas or candidate directions.

## Budget (hard caps)

| Item | Cap |
|---|---|
| Perspectives | 4: `theoretical`, `computational`, `qualitative`, `empirical` |
| Root candidates | 3–12 (8–12 when the corpus exposes enough limitation/mechanism pairs) |
| PUCT search rounds | 2 maximum (round 1 roots, round 2 crossover children) |
| Final proposals | 1–3 (ranked; human chooses) |
| Exploratory slots | 2 per round, each with a one-line justification |
| Experiments / plots / papers | 0 — never produced |

## Every idea must carry

- `gap_anchor`: a `GAP-xx` id from `literature/GAP_REPORT.md`. The exploratory
  slot is omitted unless a real evidence pair exists.
- The six anti-garbage fields: `insight`, `novelty_delta`, `falsifiable_claim`,
  `mechanism`, `boundary`, `gap_anchor`.
- A 6-axis pre-screen: `novelty`, `feasibility`, `relevance`, `tractability`,
  `data_readiness`, `engineering_grounding`.
- `novelty` is always `CONSTRAINED`: no novelty verification is run.

## Outputs (under `refine-logs/`)

| File | Content |
|---|---|
| `IDEA_CANDIDATES.md` | ranked candidates + 6-axis table + six fields |
| `IDEA_DAG.json` | DAG schema: roots, crossover edges, PUCT metadata, promoted/pruned states |
| `SEARCH_LOG.md` | Round 1 root expansion, Round 2 crossover scoring/backprop, promotions, rejections |
| `FINAL_PROPOSAL.md` | 1–3 ranked proposals, rejected alternatives, forced human checkpoint |
| `GAP_ANCHOR_LOG.md` | per-idea gap anchor, anchor question, evidence, status |

## Rules

1. Do not commit to the first idea. Run both rounds (roots + crossover children) and log them.
2. Any pre-screen axis `BLOCKED` → reject before the search.
3. Every candidate starts from one verbatim limitation span and one verbatim
   mechanism span from the supplied abstracts; no template-only candidate.
4. Never invent a citation, number, dataset, or experimental result.
5. Do not run experiments, generate plots, write a paper, or draft a rebuttal.
6. **Human checkpoint:** the agent presents 1–3 proposals; the human selects or
   rejects. The agent does not self-select the final idea.

## Commands

### Dry-run (deterministic; no model, no network)

```bash
python3 .agents/skills/_sciforge_common/sciforge.py idea \
  --workspace frontend/demo/out --max-final 3
```

### Live (local OpenAI-compatible server on port 18120 (the base model started by `bash frontend/bukesiyi-sciforge/start.sh`))

```bash
python3 .agents/skills/_sciforge_common/sciforge.py pipeline \
  --papers tests/fixtures/papers_demo.json --out frontend/demo/out_live \
  --direction "Efficient long-context sequence modelling on Ascend NPU" \
  --live --api-base http://127.0.0.1:18120/v1 --model qwen3.5-0.8b --limit 4
```

The idea stage itself is deterministic: live mode changes only how the paper
notes are extracted. Candidate framing is assembled from a verbatim limitation
span and a verbatim mechanism span; there is no domain template bank, and every
quote is checked as a substring by the critic.

## Hand-off check

- [ ] `IDEA_DAG.json` has 3–12 evidence-backed roots (8–12 for an 8-paper corpus), no template-only
      exploratory slots, real crossover edges where a distinct mechanism pair
      exists, and exactly 2 rounds in `search_metadata`.
- [ ] `FINAL_PROPOSAL.md` contains 1–3 proposals and the forced human checkpoint.
- [ ] Every idea has a valid `gap_anchor`; every span is an exact substring of its paper.
- [ ] No experiment, figure, paper, or rebuttal artifact exists.
- [ ] Human has reviewed the proposals before any downstream work.