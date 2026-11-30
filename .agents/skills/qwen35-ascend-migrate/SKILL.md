---
name: qwen35-ascend-migrate
description: "Automatically migrate a Qwen3.5 Hugging Face checkpoint to Ascend NPU with this repository's inference path: verify CANN/torch_npu/NPU, load the checkpoint on the NPU, run an NPU inference smoke test, align HF/NPU logits, run operator correctness tests, measure HTTP concurrency, and write a machine-readable migration report. Fails loudly on missing NPU/CANN/model; no CPU fallback and no mock metrics."
whenToUse: "Use when the user asks to migrate Qwen3.5 to Ascend NPU, verify that a checkpoint runs on an NPU, benchmark the deployed model, or produce the competition's runnable migration Skill."
---

# Qwen3.5 → Ascend NPU migration Skill

This is the competition-facing **model migration and deployment** Skill. It
orchestrates the repository's real NPU code; it does not reimplement the model
or fabricate a successful run.

## What it does

1. **Environment gate** — checks `npu-smi`, CANN environment, `torch`,
   `torch_npu`, `transformers`, NPU visibility and the checkpoint files.
2. **NPU load** — starts `server.py` with the target checkpoint on the requested
   device and waits for the OpenAI-compatible `/v1/models` endpoint.
3. **Real inference smoke** — sends one chat completion through the NPU server
   and records the actual response and latency.
4. **HF logits alignment** — runs `evaluation/final/align_hf_logits.py`:
   the same checkpoint through this repo's Ascend implementation and the
   upstream HF implementation, with cosine / relative-L2 / top-1 metrics.
5. **Operator correctness** — runs `tests/test_npu_operators.py` (strict
   asserts; 5 tests).
6. **Deployment benchmark** — measures aggregate tokens/s at concurrency
   1 / 4 / 8 with greedy decoding.
6. **Report** — writes `MIGRATION_REPORT.json` and `.md` with every command,
   duration, status and failure tail. A failed step makes the Skill exit
   non-zero; there is no silent CPU fallback.

## Quick start

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

python3 .agents/skills/qwen35-ascend-migrate/scripts/migrate.py \
  --model-path save_path_app_idea/hf_export \
  --device npu:0 \
  --out reports/migration/run-003
```

Model weights are **not** committed to this repository. Download a
Qwen3.5-0.8B HuggingFace checkpoint (`config.json` + `model.safetensors`) and
pass `--model-path`, or place it at `models/Qwen3.5-0.8B/` — that is the first
default the Skill looks for.

### Relocatable

The Skill folder is self-describing about where the repository is: it walks up
from its own location looking for the directory that holds `server.py` **and**
`mindspeed_mm/`. It therefore works unchanged at any of these depths:

```text
<repo>/.agents/skills/qwen35-ascend-migrate/scripts/migrate.py
<repo>/01_official/harness-challenge-2026/<Team>/<Skill>/scripts/migrate.py
```

If it cannot find the repository it fails with the list of directories it
searched, rather than pointing `server.py` at the wrong path. Override with
`--repo-root /path/to/repo` or the `QWEN35_REPO_ROOT` environment variable.

Options:

| flag | meaning |
|---|---|
| `--model-path` | HF checkpoint directory (config.json + safetensors) |
| `--device` | `npu:0`, `npu:1`, … |
| `--out` | report directory |
| `--repo-root` | repository root holding `server.py`/`mindspeed_mm/` (default: auto-discovery) |
| `--max-model-len` | server context limit (default 8192) |
| `--max-batch-size` | server batch limit (default 8) |
| `--skip-tests` | skip operator tests |
| `--skip-align` | skip HF logits alignment |
| `--skip-bench` | skip HTTP concurrency benchmark |
| `--json` | print the full report JSON |

### Dependencies the Skill needs next to it

`migrate.py` drives the repository's own code, so the Skill is only runnable
from a full checkout — it is not a standalone script:

| Needed | Used for |
|---|---|
| `server.py` | the NPU inference server it starts |
| `mindspeed_mm/` | the Qwen3.5 model implementation (vendored in this repo) |
| `evaluation/final/align_hf_logits.py` | the HF↔NPU logits alignment step |
| `tests/test_npu_operators.py` | the 5 strict operator tests |

`cann_ops` is installed by `pip install -e .` (listed in
`[tool.setuptools.packages.find]`), so `import cann_ops` no longer depends on
the current working directory.

**This folder is the archive copy.** The CANN community competition repository
accepts the Skill folder only; the code it drives lives in the award
open-source repository. To run it, clone that repository and use this folder in
place (or point `--repo-root` at the clone):

```bash
git clone https://gitcode.com/GewisLab/bukesiyi-sciforge.git
# then either
python3 bukesiyi-sciforge/.agents/skills/qwen35-ascend-migrate/scripts/migrate.py ...
# or, with this archive copy checked out elsewhere
python3 scripts/migrate.py --repo-root /path/to/bukesiyi-sciforge ...
```

Model weights are not committed anywhere; download a Qwen3.5-0.8B HuggingFace
checkpoint and pass `--model-path` (see the open-source repository's README).

## One-click deployment and tuning

`deploy.py` performs a real configuration sweep and leaves a persistent server:

```bash
python3 .agents/skills/qwen35-ascend-migrate/scripts/deploy.py \
  --tune --device npu:0 --port 18120 \
  --out reports/deployment/run-003

# status / stop
python3 .agents/skills/qwen35-ascend-migrate/scripts/deploy.py \
  --status --out reports/deployment/run-003
python3 .agents/skills/qwen35-ascend-migrate/scripts/deploy.py \
  --stop --out reports/deployment/run-003
```

`deploy.py` accepts the same `--repo-root` override.

It starts the real server configurations the checkpoint supports
(`max_batch_size` 8 / 16; `mtp` is skipped when the export has no `mtp.*`
weights),
measures c1/c8 aggregate tokens/s over HTTP, selects the best measured config,
then starts a persistent server and records PID/port/load time in
`DEPLOYMENT.json`. It does **not** silently tune weights or claim a speedup;
the report only contains measured values. If a config fails, it is marked
`error` and skipped.

## Output

```text
<out>/
  server.log
  MIGRATION_REPORT.json
  MIGRATION_REPORT.md
```

The report includes:

- git commit + skill version + weight SHA256;
- CANN / torch / torch_npu / transformers versions;
- `npu-smi` output and NPU count;
- model architecture, layers, vocab, weight size;
- server load time, model id, smoke response;
- HF logits alignment (cosine / rel_l2 / top-1);
- operator test result;
- concurrency benchmark (real aggregate tok/s).

## Validated run on this host

```text
migrate --model-path save_path_app_idea/hf_export:
  status=ok
  npu_server_start=228.07 s   # cold Triton compile cache; ~34 s warm
  npu_inference_smoke=0.11 s, output='ready'
  hf_logits_alignment: cosine 0.999797, rel_l2 1.32%, top-1 93.5%（top-5 overlap 1.0）
  operator_tests=5 passed
  http_benchmark: c1=33.89 tok/s, c4=124.29 tok/s, c8=241.32 tok/s

deploy --tune (final app-idea SFT):
  # RETIRED single-session result (run-003), not reproducible:
  #   cap8  c1=35.75 c8=249.22   cap16 c1=34.84 c8=237.03
  # Current claim, alternating-order A/B (reports/experiments/conc_ab.json):
  #   c1 33.28/34.91  c2 66.03/65.78  c4 118.25/128.81
  #   c8 237.72/240.55  c16 241.49/424.48   (cap8 / cap16 tok/s)
  #   -> c1-c8 no measurable difference; c16 cap16 far ahead (cap8 queues)
  mtp         skipped (the export has no mtp.* weights)
```

These are measured values from the real host, not illustrative numbers. Re-run
the command above to reproduce them; latency depends on load and prompt length.

## Boundary

- Validated on **Qwen3.5-0.8B** with this repository's `server.py` and
  `mindspeed_mm` model implementation. A different Qwen3.5 size or an unrelated
  architecture requires checking `server.py`'s config/weight-key mapping.
- The Skill does **not** train or fine-tune. Training commands are in
  `examples/qwen3_5/` and `scripts/`; they are separate from migration.
- The Skill does **not** guarantee a speedup. It measures what the current
  eager/Triton recipe actually does and writes the numbers.
- If CANN is not installed, the environment gate fails with an actionable
  error; it does not attempt to install system drivers.
