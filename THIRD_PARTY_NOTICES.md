# Third-party notices

This repository combines original code with files derived from upstream
projects. The root `LICENSE` (MIT) applies to the original code; the following
components retain their own licenses.

| Component | Origin | License |
|---|---|---|
| `mindspeed_mm/fsdp/models/qwen3_5/*` | HuggingFace transformers Qwen3.5 + MindSpeed-MM | Apache-2.0 |
| `mindspeed_mm/fsdp/ops/gdn/*` | MindSpeed-MM / FLA-style chunk GDN | Apache-2.0 |
| `mindspeed_mm/fsdp/**` (remaining) | MindSpeed-MM 26.1.0 | Apache-2.0 |
| `models/Qwen3.5-0.8B/*` | Qwen3.5-0.8B checkpoint | Apache-2.0 (see `models/Qwen3.5-0.8B/LICENSE`) |
| `frontend/bukesiyi-sciforge/*` | UI adapted from GewisLab SciForge-UI | PolyForm Noncommercial 1.0.0 (see `frontend/bukesiyi-sciforge/LICENSE-SciForge-UI.txt`) |
| `frontend/bukesiyi-sciforge/public/gewislab.png` | GewisLab mark | same as above |
| CANN / torch_npu | Huawei | Huawei Ascend license |

Files copied from Apache-2.0 projects retain their original copyright headers.
If you redistribute this repository, keep this file and the upstream license
texts. The MIT root license does not relicense the Apache-2.0 or PolyForm
components.

The COCO images and the public scientific datasets are data, not code; see
`DATA_LICENSE.md` and `data/COCO/README.md`.