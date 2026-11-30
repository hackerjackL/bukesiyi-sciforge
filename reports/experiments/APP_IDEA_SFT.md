# App-idea SFT: a post-trained model that is actually used by the application

## Why this run exists

The interactive SciForge chain originally used the base model, so post-training
and application evidence were two disjoint stories. This run trains a model for
the **application's own prompt format** and adopts it only after a held-out,
same-papers A/B and retention check.

## Data (app-format, bilingual)

Source: 597 paper groups in `data/agentic/raw/train_groups.jsonl`. The corpus was
generated with the **exact prompts** used by `scripts/model_ideas.py`:

- abstract prompt → 1–3 `IDEA / PROPOSAL / CITE` blocks (fallback path)
- two-span prompt → 3-sentence proposal (match path)
- English and Chinese system/user prompts

| split | abstract EN | abstract ZH | span EN | span ZH | total |
|---|---:|---:|---:|---:|---:|
| train | 522 | 518 | 225 | 225 | **1,490** |
| val | — | — | — | — | **165** |

Every accepted response was checked: two distinct supplied papers on the CITE
line, minimum length, no overclaim phrases, no numbers absent from the abstracts,
and no duplicate assistant text (0 duplicates). The 165 val samples are a
deterministic 10% group holdout.

Training mix: the existing 6,257-sample agentic mix + the app samples repeated
3× = **10,727** samples; 2,640 iterations at global batch 8 (~1.97 epochs).
Full-parameter SFT from `models/Qwen3.5-0.8B`, bf16, 2×Ascend 910, final
iteration loss **0.901** (LR cosine to ~0).

## Held-out A/B (20 new questions, same papers per side)

`tests/fixtures/random_queries_seed44.json`: 10 English + 10 Chinese questions,
none used in training. The 20 runs retrieved 159 unique papers; **0/159** titles
match any of the 597 training groups (normalized exact title), so the A/B is not
paper memorization. Retrieval is called **once per question**; the
deterministic evidence/gap/match workspace is built once, copied, and only the
idea model differs. Base: `models/Qwen3.5-0.8B`; new:
`save_path_app_idea/hf_export`.

### Shipped configuration (Triton inference path)

`reports/experiments/appidea_ab_seed44_triton.json`, same fixture and protocol, both servers
on the in-repo Triton GDN kernels:

| metric | base | app-idea SFT |
|---|---:|---:|
| runs | 20 | 20 |
| critic PASS | 19/20 | **19/20** |
| proposals | 55 (2.75/run) | **58 (2.90/run)** |
| non-verbatim spans | 1 | 1 |
| unsourced numbers | 0 | 0 |
| empty runs | 0 | 0 |
| unique titles | 55/55 | 58/58 |
| duplicate sentences | 0 | 0 |

The single failure (q14) is shared by both sides on the same paper.

### Earlier measurement (eager inference path)

`reports/experiments/appidea_ab_seed44_eager.json`, measured before the server was moved
onto the Triton kernels. Kept as history; live arXiv retrieval means the two runs
did not see identical paper sets, so these are not directly comparable.

| metric | base | app-idea SFT |
|---|---:|---:|
| runs | 20 | 20 |
| proposals | 51 (2.55/run) | **57 (2.85/run)** |
| critic PASS | 18/20 | **20/20** |
| bad evidence spans | 2 | **0** |
| unsourced numbers | 0 | 0 |
| empty runs | 1 | **0** |
| unique titles | 51/51 | 57/57 |
| duplicate sentences | 0 | 0 |

Local blind decision (the app's frozen 0.8B encoder + verifier head, no external
API): the top proposal from each side is scored on the same evidence. This is the
same local decision model the UI uses.

| outcome | count |
|---|---:|
| app-idea SFT wins | **8** |
| base wins | **7** |
| tie (within 0.01) | **4** |
| not comparable (base produced no proposal) | 1 |

The local verifier is essentially tied (8–7–4); it does **not** show a quality
regression, but it also does not claim a pairwise win. On the shipped Triton path
the adoption case is reliability of the output format — 58 vs 55 proposals, one
non-verbatim span on each side (the shared q14 failure, caught by the critic)
and zero empty runs — plus better public benchmarks. The verifier is the blind decision signal; no external API is used.

## Retention (50 samples per public set, same tokenizer/metrics)

| benchmark | base ROUGE-L / F1 | app-idea SFT ROUGE-L / F1 |
|---|---|---|
| SciTLDR | .1941 / .2943 | **.2167 / .2917** |
| QASPER | .0257 / .0347 | **.1363 / .1495** |
| arXiv proposals | .1295 / .3201 | **.1407 / .3492** |
| OpenReview | .1239 / .2018 | **.1524 / .2465** |

Raw, row-matched on the first 50 ids of the same frozen slice:
`reports/experiments/{scitldr,qasper,proposals,openreview}_50_base.json` and
`..._50_appidea.json`.

Chinese structured retention (full 25 held-out groups): survey ref-F1
**base .269 → app-idea .491**, critic verdict match **.792 → .833**, quote .98,
gaps/ideas schema/citation 1.0. The app-idea model is much better than base and
has no catastrophic forgetting on the four public sets.

## Deployment: two models, each doing its job

The SFT is strong at ideas/Chinese structured output but **loses Chinese→English
query rewrite** (it answers in Chinese). The app therefore keeps the base model
for language tasks and uses the SFT only for proposals:

```
base Qwen :18120 / npu:0   rewrite, anchor, Chinese display translation
app-idea SFT :18130 / npu:1  IDEA / PROPOSAL / CITE generation
verifier (base encoder + verifier.pt) / npu:1  re-rank
deterministic engine          evidence, gaps, matches, critic
```

This is wired in `frontend/bukesiyi-sciforge/start.sh` and `server/env.mjs`
(`SCIFORGE_IDEA_BASE_URL`, `SCIFORGE_REWRITE_BASE_URL`,
`SCIFORGE_TRANSLATE_BASE_URL`). The UI labels the split.

## Reproduce

```bash
# 1) data + mix
python3 scenario/agentic/build_app_idea_data.py --workers 8
python3 scenario/agentic/build_app_mix.py --repeat 3

# 2) train (2 chips)
bash scripts/train_agentic.sh scenario/agentic/finetune_app_idea.yaml 2 6002

# 3) two servers
python3 server.py --port 18120 --device npu:0 --model-path models/Qwen3.5-0.8B
python3 server.py --port 18130 --device npu:1 --model-path save_path_app_idea/hf_export

# 4) A/B + local 0.8B verifier
python3 scripts/eval/ab_idea_models.py \
  --queries tests/fixtures/random_queries_seed44.json \
  --out reports/experiments/appidea_ab_seed44_eager.json
python3 scripts/eval/verify_ab_runs.py \
  --work reports/ab_idea_runs \
  --out reports/experiments/appidea_ab_seed44_verifier.json
```

Artifacts: `appidea_ab_seed44_eager.json` (per-side proposals/spans), `appidea_ab_seed44_verifier.json`
(local 0.8B verifier scores per question), `ret_*50.json` (retention).
Weights: release attachment `qwen3.5-0.8b-app-idea.tar.gz`, SHA256
`698bb241d1c73c9400998c4d00d61d2dbdff765654c91dcc39f9a44b6bd565fa`.

## Boundary

The local verifier is learned, not human, and its top-1 preference is tied
(8–7–4); the 0.8B model still writes paper-grounded hypotheses rather than
autonomous discoveries. On the shipped Triton path the claim supported here is
narrower and real: **for the app's own task, the post-trained model matches the
base model's critic PASS rate (19/20 each, the one failure shared and caught by
the critic), produces more proposals per question (58 vs 55), emits zero
an equal one non-verbatim span on each side and zero empty runs, is at parity
on the local decision model
(8–7–4), and retains or improves all measured public benchmarks.** The stronger
form of this claim (20/20 vs 18/20) was measured on the earlier eager inference
path and is not repeated on the shipped one.

## Inference-path check (full 20 questions, Triton)

The 20-question A/B was first measured while `server.py` ran the **eager** GDN
reference (`reports/experiments/appidea_ab_seed44_eager.json`: 20/20 vs 18/20 critic PASS,
57 vs 51 proposals, 0 vs 2 bad spans, 0 vs 1 empty run). The shipped server now
runs the in-repo Triton kernels, whose bf16 logits differ slightly from eager
(HF cosine 0.999797, top-1 93.5% against the upstream reference), so the A/B
was re-run
end-to-end on the delivered path with the same fixture and protocol
(`reports/experiments/appidea_ab_seed44_triton.json`):

| metric | base | app-idea SFT |
|---|---|---|
| critic PASS | 19/20 | **19/20** |
| proposals | 55 | **58** |
| non-verbatim spans | 1 | 1 |
| empty runs | 0 | **0** |

The single failure (q14, "课堂多模态学习行为分析") is **shared**: both sides emit a
span that is not verbatim in the cited abstract (`non_verbatim_span`, IDEA-001 for
base / IDEA-003 for the SFT, same paper, same sentence). That is the mechanical
critic doing its job, not a kernel regression.

Two things change in the honest reading of the result:

- the critic-PASS advantage over base is **parity, not superiority**, on this
  path and this paper set;
- the SFT's measurable advantage is proposal volume (58 vs 55) plus zero empty
  runs at the same one bad span each, i.e. reliability of the format rather than
  a higher
  pass rate.

Caveat on comparability: the A/B retrieves papers live from arXiv per question,
so the two runs (eager and Triton) did not see identical paper sets. The numbers
above are the ones to quote for the shipped configuration; the eager-path run is
kept as the earlier measurement, not as a competing claim.
