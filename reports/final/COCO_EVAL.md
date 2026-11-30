> **Official status**: 附件4 provides the COCO2017 dataset; the official training PDF uses COCO2017 + LLaVA-Instruct-150K. The public submission notice does not define a COCO caption metric. The pycocoevalcap numbers below are an official-format supplementary evaluation, not a claim about the competition's hidden rubric.

# COCO caption SFT — evaluation

## Training

- Data: 9000 captions / 1799 images, rebuilt byte-for-byte from the official
  COCO captions by `data/COCO/build_caption_data.py`.
- Config: `examples/qwen3_5/qwen3_5_0.8B_coco_caption_sft.yaml`; mbs 4, GBS 8
  (dp2), bf16, lr 1e-5 cosine, 1125 iters (1 epoch), GDN/conv1d Triton,
  `attn_implementation=sdpa`, vision tower frozen.
- Loss: **1.716** final; no NaN.
- Export: `save_path_coco_caption/hf_export` (474 tensors). The raw artifact
  `reports/final/coco_official_caption.json` records the pre-rename path
  `save_path_mm_caption_sft/hf_export`; it is the same checkpoint, whose
  `model.safetensors` SHA256 is `2ab22199...b59ac7fd`.

## Official-format caption metrics (200 held-out images)

References: official `captions_train2017.json`, 5 captions/image. Prompt: "Write
one short, literal caption for this image." Greedy, 24 tokens. Metrics:
`pycocoevalcap` BLEU-4 / ROUGE-L / CIDEr.

| model | BLEU-4 | ROUGE-L | CIDEr |
|---|---|---|---|
| base | 0.1277 | 0.4066 | 0.4090 |
| **caption SFT (released)** | **0.2037** | **0.4485** | **0.5724** |

This is a general image-captioning check, not evidence of scientific reasoning.

## Reproduce

```bash
python3 data/COCO/build_caption_data.py --verify-existing
bash scripts/train_coco.sh examples/qwen3_5/qwen3_5_0.8B_coco_caption_sft.yaml
python3 evaluation/final/eval_coco_official.py \
  --model-path save_path_coco_caption/hf_export --tag caption
```

`eval_coco_official.py` reads the frozen 200×5 references by default
(`data/eval/coco_caption_refs200.json`), so the 88 MB official annotations file
is optional.

Raw: `reports/final/coco_official_caption.json` (caption split) and
`reports/final/coco_official_conversation.json` (conversation split); the base-model
reference run is `reports/final/coco_official_base.json`. Caption references are the
frozen `data/eval/coco_caption_refs200.json` (200 images x 5 refs).
