# Bukesiyi SciForge (不可思议sciforge)

> 中文文档见 [README.md](README.md)（AtomGit 主仓库默认中文）。

> Award-winning open-source repository: **Third Prize (National Finals)** of the 9th (2026) China Collegiate Computer Competition — AI Creativity Track & Ascend AI Innovation Competition (C4-AI Ascend).

| Item | Details |
|---|---|
| Team | 不可思议 (Bukesiyi) |
| Work | 不可思议sciforge |
| Track | 2026 China Collegiate Computer Competition — AI Creativity · Ascend AI Innovation (C4-AI Ascend) |
| University | Tianjin University of Commerce |
| Award | 9th (2026) National Finals — **Third Prize** |
| License | Code MIT; Qwen3.5 weights Apache-2.0 (see `MODEL_README.md`) |

## What this project is

Runs **Qwen3.5-0.8B** (24 layers: 18 GatedDeltaNet linear-attention + 6 full-attention) end-to-end on a single **Ascend 910 (64 GB)**, packaged as an auto-migratable and auto-deployable **Agent Skill**:

1. **Full-stack adaptation** — MindSpeed-MM FSDP2 training + KV-cache/batched OpenAI-compatible serving + 250k long context + MTP speculative decoding + COCO multimodal SFT + science-agent post-training.
2. **Triton operator optimization** — GDN chunk/prefill median **10.56×**, decode **5.78×**, all with raw JSON/log evidence.
3. **Core competition Skill** — `.agents/skills/qwen35-ascend-migrate`: one command runs environment gate → NPU load → real inference smoke → HF/NPU logits alignment → 5 strict operator tests → concurrency 1/4/8 benchmark → machine-readable report; plus `validate_dataset_precision.py` validating COCO fine-tuning accuracy (BLEU-4 / ROUGE-L / CIDEr). Non-zero exit on failure, **no CPU fallback, no mock metrics**.

The repository discipline is simple: **only quote numbers that a command in this repo can reproduce.** Older AI-generated reports are not the source of truth; corrected numbers live in `reports/`.

## Quick start

```bash
# 0) Environment: see docs/ENVIRONMENT.md
#    CANN 9.1.0-beta.3 / torch 2.7.1 / torch_npu 2.7.1.post10 /
#    transformers 5.13.1 / triton-ascend 3.2.1 / Python 3.12.13
source /usr/local/Ascend/ascend-toolkit/set_env.sh
pip install -r requirements.txt
pip install -e .        # installs mindspeed_mm* and cann_ops*

# 1) Model weights are not in this repo; prepare a Qwen3.5-0.8B HF checkpoint
#    (config.json + model.safetensors) under models/Qwen3.5-0.8B/
#    or pass --model-path

# 2) Core Skill: auto migration + verification + report
python3 .agents/skills/qwen35-ascend-migrate/scripts/migrate.py \
  --model-path models/Qwen3.5-0.8B \
  --device npu:0 \
  --out reports/migration/run-001

# 3) One-click deployment + real config tuning (c1/c8, keeps the better one resident)
python3 .agents/skills/qwen35-ascend-migrate/scripts/deploy.py \
  --tune --device npu:0 --port 18120 \
  --out reports/deployment/run-001
python3 .agents/skills/qwen35-ascend-migrate/scripts/deploy.py \
  --status --out reports/deployment/run-001
```

## Layout

```text
server.py                     KV-cache + batched OpenAI-compatible serving
mindspeed_mm/                 MindSpeed-MM FSDP2 training + Triton GDN operators
cann_ops/                     CANN native fused operator wrappers
evaluation/final/             HF↔NPU logits alignment, COCO/agentic evaluation
tests/                        Strict operator tests + Triton precision/speed benchmarks
tests/test_npu_operators.py   The 5 strict operator tests run by the Skill
```

See the Chinese [README.md](README.md) for full details.
