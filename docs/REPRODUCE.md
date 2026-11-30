# Reproduce the final numbers

All commands are relative to the repository root:

```bash
cd "$(git rev-parse --show-toplevel)"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# models/Qwen3.5-0.8B present (git LFS)
# save_path_app_idea/hf_export present (fetch the release asset or train)
# optional COCO caption: WITH_CAPTION=1 bash scripts/fetch_assets.sh
```

## Fast path (no NPU required)

```bash
bash scripts/reproduce_quick.sh
```

Checks the environment, runs the CPU tests, reproduces the SciForge dry-run
pipeline, and recomputes the public-benchmark metrics from the frozen slices.

## Full NPU path

```bash
bash scripts/reproduce_npu.sh operators   # strict operator tests + benches + GDN sweep
bash scripts/reproduce_npu.sh precision   # official 100-iter, 2 chips
bash scripts/reproduce_npu.sh eval        # public + agentic, 1 chip/model
bash scripts/reproduce_npu.sh coco        # COCO caption BLEU-4 / ROUGE-L / CIDEr
bash scripts/reproduce_npu.sh long        # 32k..262k prefill + 100k batch + NIAH
bash scripts/reproduce_npu.sh mtp         # cache/MTP equivalence + MTP benchmark
bash scripts/reproduce_npu.sh all         # all of the above
```

The older staged runner is still available:

```bash
bash scripts/reproduce_final.sh public   # full public benchmarks
bash scripts/reproduce_final.sh agentic  # 25-group agentic benchmark
bash scripts/reproduce_final.sh long     # 32k..250k prefill + 100k batch 2/4
bash scripts/reproduce_final.sh coco     # COCO caption metrics
bash scripts/reproduce_final.sh train    # SFT SFT (2 chips)
bash scripts/reproduce_final.sh all      # public + agentic + long + COCO
```

The script starts servers on ports 18000/18001 and kills them on exit.

## Expected outputs (final app-idea SFT)

| benchmark | n | base | app-idea SFT |
|---|---|---|---|
| SciTLDR ROUGE-L / F1 | 618 | .1936 / .2931 | **.2137 / .2919** |
| QASPER ROUGE-L / F1 | 661 | .0403 / .0497 | **.1311 / .1557** |
| arXiv proposals ROUGE-L / F1 | 190 | .1304 / .3263 | **.1408 / .3516** |
| OpenReview ROUGE-L / F1 | 95 | .1218 / .2019 | **.1507 / .2510** |
| agentic survey ref-F1 | 25 | .269 | **.491** |
| agentic critic match | 25 | .792 | **.833** |
| COCO token-F1 | 200 | .4863 | **.5556** |
| COCO caption BLEU-4 / CIDEr | 200 | .1277 / .4090 | **.2037 / .5724** |

The four public slices are frozen in `data/eval/`; `--slice` removes the
`/workspace/agentic_data` requirement.

Operators (5 repeats, median): GDN **10.56x** (16.60 → 1.57 ms), conv1d
**0.92x (slower)**, RMSNorm 2.67x, RoPE 3.98x, SiLU 1.11x, FlashAttention
1.09x vs SDPA with cosine 1.0. 100-iter: **1.925482 → 1.448867**, steady
median step **735.5 ms**. Final-model HF logits cosine **0.999797**, rel_l2 **1.32%**, top-1 **93.5%**.

Long context (batch 1, bf16, steady state): 32k 0.80 s, 65k 1.84 s, 98k 3.26 s,
128k 4.89 s, 250k **14.84 s / 16,860 tok/s** / 47.3 GB after run with bf16 (eager historical
70.83 s; first request at each new length pays a one-time JIT, 18.00 s at 250k). Decode TPOT at 128k 127.8 ms, 250k 206.7 ms (fp32 historical).
100k batch 2: 45.85 s; batch 4: 90.33 s (both 2/4 OK, 39.8 GB). NIAH: 4/4 hit
at 8k/32k/131k/262k.

MTP: `server.py --mtp` (batch 1, greedy) 44.48 tok/s (bf16; historical 32.29-34.81 fp32) / TPOT 19.1 ms,
64/64 token equivalence, 84.1% acceptance; batch>1 falls back. See
`reports/final/SERVER_MTP.md`.

COCO official: `evaluation/final/eval_coco_official.py` (200 images, 5 refs;
BLEU-4/ROUGE-L/CIDEr). Conversation SFT is not a caption model; caption SFT is
`examples/qwen3_5/qwen3_5_0.8B_coco_caption_sft.yaml`. Rebuild the 9000-caption
training file with `python3 data/COCO/build_caption_data.py --verify-existing`.
Fetch the released caption export first:

```bash
WITH_CAPTION=1 bash scripts/fetch_assets.sh
bash scripts/reproduce_npu.sh coco
```

不可思议sciforge (Qwen proposal demo): `cd frontend/bukesiyi-sciforge &&
bash start.sh` starts base Qwen on :18120 (rewrite/anchor/translation), the
app-idea SFT on :18130 (proposals) and the UI on :18121; `bash start.sh ui`
runs without NPU; `bash start.sh status` / `bash stop.sh`. Engine: `sciforge.py`;
scope: idea stage only (Qwen-written 1–3 proposals + critic; the reference run
has 3).

Three work modes share the same evidence engine:

- **科研选题**: live arXiv retrieval (up to 8 papers, real DOIs).
- **实验室知识库**: `POST /api/kb/upload` with PDF/DOCX/MD/TXT files; `scripts/kb/ingest.py`
  parses locally, writes `papers.json` + `KB_MANIFEST.json` under `.runs/kb/`, and the
  same Qwen/critic/verifier path runs over the local corpus (no cloud upload).
- **教学 / 学位论文**: same retrieval and validation, with Qwen prompted for a thesis
  topic, feasible scope and reading/experiment path.

When a Chinese question retrieves English evidence, proposals are written in English
and the UI says so: the exact English spans stay verbatim instead of being
cross-language paraphrased. A Chinese display translation is attached when it
passes deterministic checks (Chinese text, numbers and `[P#]` citations unchanged);
it is labelled as a model translation, not evidence.

Random bilingual check (20 unique questions, live arXiv each time):

```bash
python3 scripts/eval/random_bilingual_eval.py --queries tests/fixtures/random_queries_seed42.json \
  --tag random20_seed42 --output reports/experiments/random_bilingual_seed42.json
python3 scripts/eval/summarize_random_eval.py reports/experiments/random_bilingual_seed42.json
```

## App-idea SFT (the model used by the UI)

```bash
# 1) build app-format bilingual data (generator API) and the training mix
python3 scenario/agentic/build_app_idea_data.py --workers 8
python3 scenario/agentic/build_app_mix.py --repeat 3

# 2) full-parameter SFT from base, 2 chips; exports save_path_app_idea/hf_export
bash scripts/train_agentic.sh scenario/agentic/finetune_app_idea.yaml 2 6002

# 3) same-papers A/B on 20 new questions + local 0.8B verifier
python3 server.py --port 18120 --device npu:0 --model-path models/Qwen3.5-0.8B &
python3 server.py --port 18130 --device npu:1 --model-path save_path_app_idea/hf_export &
python3 scripts/eval/ab_idea_models.py \
  --queries tests/fixtures/random_queries_seed44.json \
  --out reports/experiments/appidea_ab_seed44_eager.json
python3 scripts/eval/verify_ab_runs.py \
  --work reports/ab_idea_runs \
  --out reports/experiments/appidea_ab_seed44_verifier.json
```

Corpus: `data/agentic/raw/train_groups.jsonl` (597 groups) and
`data/agentic/raw/holdout_groups.jsonl` (25 held-out groups); the eval-ready form of
the latter, with reference answers, is `data/agentic/benchmark_groups.json`.

Data: 597 groups, 1,490 train / 165 val app-format samples
(EN/ZH × abstract/span), all citation/length/number/dedup checked. Training:
10,727-sample mix, 2,640 iterations, final iteration loss .901. A/B (shipped
Triton path): 19/20 vs 19/20 critic PASS (one shared failure), 58 vs 55
proposals, 1 vs 1 bad spans, local 0.8B verifier 8–7–4 (parity). The earlier
eager-path run (20/20 vs 18/20, 57 vs 51) is kept in
`reports/experiments/appidea_ab_seed44_eager.json`.
See `reports/experiments/APP_IDEA_SFT.md`.

## Automated migration Skill

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 .agents/skills/qwen35-ascend-migrate/scripts/migrate.py \
  --model-path save_path_app_idea/hf_export --device npu:0 \
  --out reports/migration/run-003
```

The report is `MIGRATION_REPORT.{json,md}`. `--skip-tests` / `--skip-bench`
shorten the run; neither option changes the model or skips the NPU smoke test.

## Decision model (verifier)

```bash
python3 scripts/verifier/build_candidates.py --workers 8
python3 scripts/verifier/score_candidates.py --workers 4
python3 scripts/verifier/train_verifier.py
python3 scripts/verifier/score_run.py --run-dir frontend/demo/out --device npu:1
```

The head is tracked at `data/verifier/verifier.pt`; 不可思议sciforge invokes
`score_run.py` after a run when `SCIFORGE_VERIFIER=1`. Raw scoring records:
`data/verifier/reference_scores.jsonl.gz`.


## Artifacts

- app-idea SFT (used by the UI): `save_path_app_idea/hf_export` (tarball SHA256 `698bb241...bd565fa`)
- COCO caption: `save_path_coco_caption/hf_export` (SHA256 `2ab22199...b59ac7fd`)
- base: `models/Qwen3.5-0.8B` (SHA256 `04b1c301...fe4696`)

Use `main` as the code snapshot. The release's auto-generated **source archive**
is not the code of record; only its model attachments are used here. The base
weights are in git LFS. The SFT exports are published as AtomGit release assets
and fetched by `bash scripts/fetch_assets.sh` (SHA256 verified);
they are not normal git objects. The COCO caption export is fetched with
`WITH_CAPTION=1 bash scripts/fetch_assets.sh`. Anonymous download may require
AtomGit repository access; `ag-cli` uses the authenticated session. See
`reports/final/ARTIFACTS.md`.

COCO images: 2000 train2017 images are tracked locally for offline replay. If
you prefer not to redistribute them, `data/COCO/IMAGE_IDS.json` plus
`python3 scripts/fetch_coco_images.py` re-downloads the exact ids from the
official COCO host (`https://cocodataset.org/#download`).

## Cache equivalence (fp32 reference + bf16 shipped path)

`tests/test_server_cache.py` asserts the fp32/eager reference: 32/32 no-cache vs
cache, batched prefill and batched decode argmax-identical.  The bf16 row is a
separate measurement because the two greedy paths use different GDN kernels
(no-cache -> chunk, cache decode -> fused-recurrent), and on bf16 they split on
a near tie:

```bash
python3 tests/test_server_cache.py                                # fp32 reference
python3 tests/test_cache_equivalence_bf16.py --dtypes bfloat16     # bf16 shipped path
python3 tests/test_cache_equivalence_bf16.py --dtypes float32,bfloat16
```

Both print the identical-token prefix, the first divergence index, and the
top1-top2 logit margin on each path at that index.  Artifact:
`reports/final/cache_equivalence.json`.

## Concurrency scaling (cap 8 vs 16, c1/c2/c4/8/16)

The cap-selection claim comes from an alternating-order A/B, not from the
single-session `deploy.py --tune` run (that result is retired — see
`reports/experiments/CONC_AB.md`).

```bash
# 4 sessions, alternating start order (16 -> 8 -> 16 -> 8), 5 repeats per point
python3 -I scripts/bench/conc_ab.py --sessions 4 --repeats 5

# first repeat sweep that exposed the flip (2 sessions, cap8 first)
bash scripts/bench/conc_sweep.sh --repeats 3
```

Both need a free `npu:0` and ~10 minutes each; they load and kill
`server.py` themselves. Artifacts: `reports/experiments/conc_ab.json`,
`reports/experiments/conc_sweep.json`.

## Clean-clone check

```bash
git clone https://gitcode.com/GewisLab/bukesiyi-sciforge.git
cd qwen3_5_0.8B_ascend
git lfs install && git lfs pull
bash scripts/bootstrap.sh
WITH_CAPTION=1 bash scripts/fetch_assets.sh
bash scripts/reproduce_quick.sh
```

`reproduce_quick.sh` must print `ALL CLAIMS CONSISTENT` and `PASS`. If the
release download returns 401, authenticate `ag-cli` or use a token with access
to the release assets.

## Notes

- `eval_public.py --workers 8` relies on the server's batch-8 scheduler.
- `eval_coco_official.py` loads the full multimodal model directly (one chip per model).
- `bench_long_batch.py` uses `--max-batch-size 4 --max-prefill-tokens 65536`.
