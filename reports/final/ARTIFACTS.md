# Final artifacts

Large weights are kept out of normal git (`save_path_*/` is ignored). The base
model is in LFS; the app-idea SFT and COCO caption exports are release assets
fetched by `bash scripts/fetch_assets.sh`. SHA256 is computed over
`model.safetensors` (not the directory); the tarball SHA is checked by the fetch
script. Earlier internal iterations are not shipped.

| artifact | path | size | SHA256 |
|---|---|---|---|
| base Qwen3.5-0.8B | `models/Qwen3.5-0.8B/model.safetensors` | 1.7 GB | `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696` |
| **app-idea SFT (final app model)** | `save_path_app_idea/hf_export/` | 2.1 GB | `6f77d663887cf201ca964baadbe6542346888e5e6cb355a994f7b91da88e70d7` |
| COCO caption SFT | `save_path_coco_caption/hf_export/` | 2.1 GB | `2ab221997ea29af7a05534fbedecdef5399b29bea93e2b592e8a9d34b59ac7fd` |
| learned verifier head | `data/verifier/verifier.pt` | 1.1 MB | tracked (see `sha256sum`) |

The release tarball for the app model is
`qwen3.5-0.8b-app-idea.tar.gz` with SHA256
`698bb241d1c73c9400998c4d00d61d2dbdff765654c91dcc39f9a44b6bd565fa`.

## Load the final models

```bash
# base (rewrite/anchor/translation) + app-idea SFT (proposals) + UI
bash frontend/bukesiyi-sciforge/start.sh

# or manually
python3 server.py --port 18120 --device npu:0 --model-path models/Qwen3.5-0.8B
python3 server.py --port 18130 --device npu:1 --model-path save_path_app_idea/hf_export

# COCO caption (full model + processor)
python3 evaluation/final/eval_coco_official.py \
  --model-path save_path_coco_caption/hf_export --tag caption
```

## Training runs

| model | data | iters | final loss | command |
|---|---|---|---|---|
| **app-idea SFT (release)** | 10,727 mix (6,257 structured + 3×1,490 app) | 2,640 | 0.901 | `bash scripts/train_agentic.sh scenario/agentic/finetune_app_idea.yaml 2 6002` |
| COCO caption SFT | 9,000 captions (1,799 images) | 1,125 | 1.716 | `bash scripts/train_coco.sh` |

The app-idea data builder, mix builder and exact prompts are in
`scenario/agentic/build_app_idea_data.py`, `build_app_mix.py` and
`reports/experiments/APP_IDEA_SFT.md`.
