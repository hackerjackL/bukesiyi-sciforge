# Dataset precision

The competition brief asks for a runnable migration flow **and** precision
validated on the specified dataset. This file is the dataset side; the logit and
operator gates live in `SKILL.md` and `references/acceptance.md`.

## Which dataset

The competition's Ascend track supplies **COCO2017** as the specified dataset.
This project's fine-tuning precision work on it is a **caption SFT**:

| item | value |
|---|---|
| training data | 9,000 captions / 1,799 images, rebuilt byte-for-byte from the official COCO captions by `data/COCO/build_caption_data.py` |
| config | `examples/qwen3_5/qwen3_5_0.8B_coco_caption_sft.yaml` |
| batch | micro 4, global 8 (dp2), bf16 |
| schedule | lr 1e-5 cosine, 1,125 iterations (1 epoch) |
| kernels | GDN / conv1d Triton, `attn_implementation=sdpa`, vision tower frozen |
| final loss | **1.716**, no NaN |
| export | `save_path_coco_caption/hf_export` (474 tensors), `model.safetensors` SHA256 `2ab22199…b59ac7fd` |

The training commands themselves are in the open-source repository
(`bash scripts/train_coco.sh …`); this Skill does not train.

## How precision is measured

`scripts/validate_dataset_precision.py` drives the official COCO caption
evaluation (`assets/repo/evaluation/final/eval_coco_official.py`):

- 200 held-out images from `annotations_val.json`;
- official `captions_train2017.json` references, **5 captions per image**;
- prompt `"Write one short, literal caption for this image."`, greedy, 24 new
  tokens;
- metrics `pycocoevalcap` **BLEU-4 / ROUGE-L / CIDEr**.

The 200 x 5 reference captions are vendored and self-contained at
`assets/repo/data/eval/coco_caption_refs200.json` (68 KB), so the metric side
needs no download.

## Recorded results (the acceptance reference)

| model | BLEU-4 | ROUGE-L | CIDEr | n | elapsed |
|---|---|---|---|---|---|
| base Qwen3.5-0.8B | 0.1277 | 0.4066 | 0.4090 | 200 | 1,153.4 s |
| caption SFT | **0.2037** | **0.4485** | **0.5724** | 200 | 2,260.5 s |

Archived at `reports/final/coco_official_base.json` and
`reports/final/coco_official_caption.json` in the open-source repository.

## The two gates

`validate_dataset_precision.py` applies both and reports each metric against
both references:

1. **improvement** — the fine-tuned checkpoint must not score below the base
   checkpoint on any of the three metrics. This is the scientific claim.
2. **reproduction** — a checkpoint of a given `--tag` must land within `--tol`
   (default 2%) of the recorded value for that tag, so a rerun is checkable.

The recorded numbers are the reference; the script never invents a threshold.

## Running it

```bash
# 1) fetch the 200-image subset (see below) into ./coco200
# 2) point at a checkpoint
python3 scripts/validate_dataset_precision.py \
  --model-path save_path_coco_caption/hf_export \
  --images-dir ./coco200 \
  --device npu:0 --tag caption --compare-tag base \
  --out reports/dataset-precision/run-001
```

Images must be named `<image_id>.jpg`. The script refuses to run with fewer than
`--limit` images rather than silently evaluating a subset.

Output: `DATASET_PRECISION.json` / `.md` plus the raw `coco_eval.json`.

## Getting the 200 images

Not committed anywhere. Two ways:

```bash
# a) the project's own fetcher, which downloads exactly the referenced subset
WITH_CAPTION=1 bash scripts/fetch_assets.sh

# b) manually, from the ID list shipped in the open-source repository
python3 scripts/fetch_coco_images.py \
  --ids data/COCO/IMAGE_IDS.json --out ./coco200
```

`data/COCO/IMAGE_IDS.json` and `scripts/fetch_coco_images.py` live in the
open-source repository, not in this Skill. The official COCO host is
`https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/dataset.rar`.

## What this is not

- **Not the competition's hidden rubric.** The public submission notice does not
  define a COCO caption metric; these `pycocoevalcap` numbers are an
  official-format supplementary evaluation, not a claim about the hidden
  scoring.
- **Not a claim of scientific reasoning.** COCO captioning is general image
  description. The scientific-reasoning work in this project is the SciForge
  evidence-first pipeline, evaluated separately
  (`reports/final/AGENTIC_EVAL.md`, `FULL_BENCHMARKS.md`).
- **Not the training-side precision gate.** The official 100-iteration
  multimodal run (loss 1.925482 → 1.448867 against the official baseline
  1.924621 → 1.448866) is the training precision gate; it needs 2 chips and the
  training stack, so it stays in the open-source repository with its raw log at
  `reports/final/precision_100iter_final.log`.
