---
name: qwen35-ascend-migrate
description: "Automatically migrate a Qwen3.5 Hugging Face checkpoint to Ascend NPU: verify CANN/torch_npu/NPU, load the checkpoint on the NPU, run an NPU inference smoke test, align HF/NPU logits, run operator correctness tests, measure HTTP concurrency, validate fine-tuning precision on the COCO dataset, and write machine-readable reports. Fails loudly on missing NPU/CANN/model; no CPU fallback and no mock metrics."
whenToUse: "Use when the user asks to migrate Qwen3.5 to Ascend NPU, verify that a checkpoint runs on an NPU, benchmark the deployed model, validate dataset precision, or produce the competition's runnable migration Skill."
---

# Qwen3.5 → Ascend NPU migration Skill

This is the competition-facing **model migration, deployment and precision
validation** Skill. It orchestrates real NPU code shipped with it; it does not
reimplement the model and never fabricates a successful run.

## Purpose and scope

Use this Skill when you need to:

- bring a Qwen3.5-0.8B HuggingFace checkpoint onto an Ascend 910 and prove it
  actually runs there;
- align the NPU logits against the upstream `transformers` implementation;
- run the strict operator correctness suite on real hardware;
- measure real HTTP throughput at concurrency 1 / 4 / 8;
- validate fine-tuning precision on the COCO dataset (BLEU-4 / ROUGE-L / CIDEr);
- produce a machine-readable migration report you can quote from.

Out of scope: training and fine-tuning (the Skill migrates and validates an
existing checkpoint), and any claim of a speedup.

## Start here

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 1) read-only: can this machine run the migration at all? (~10 s, no model load)
python3 scripts/migrate.py --model-path <checkpoint> --device npu:0 --skip-bench --skip-align --skip-tests --out /tmp/preflight

# 2) once every line says OK: the full migration + validation chain
python3 scripts/migrate.py --model-path <checkpoint> --device npu:0 --out reports/migration/run-001

# 3) one-click deployment with a real configuration sweep
python3 scripts/deploy.py --tune --device npu:0 --port 18120 --out reports/deployment/run-001

# 4) dataset precision gate (COCO caption; needs the 200-image subset, see references/dataset-precision.md)
python3 scripts/validate_dataset_precision.py --model-path <checkpoint> \
  --images-dir ./coco200 --device npu:0 --tag caption --compare-tag base \
  --out reports/dataset-precision/run-001
```

Model weights are **not** committed anywhere. Download a Qwen3.5-0.8B
HuggingFace checkpoint (`config.json` + `model.safetensors`) and pass
`--model-path`; `models/Qwen3.5-0.8B/` is the first default the Skill looks for.

## What it does

1. **Environment gate** — `npu-smi`, CANN environment, `torch` / `torch_npu` /
   `transformers` / `triton`, NPU visibility, and the checkpoint files including
   the weight SHA256.
2. **NPU load** — starts `server.py` with the target checkpoint and waits for
   the OpenAI-compatible `/v1/models` endpoint.
3. **Real inference smoke** — one chat completion; the reply must contain
   `ready`.
4. **HF logits alignment** — `evaluation/final/align_hf_logits.py`: the same
   checkpoint through the Ascend implementation and the upstream HF
   implementation, reporting cosine / relative-L2 / top-1 / top-5.
5. **Operator correctness** — `tests/test_npu_operators.py`, 5 strict-assert
   tests against CPU references.
6. **Deployment benchmark** — aggregate tokens/s at concurrency 1 / 4 / 8 with
   greedy decoding, after a warm-up whose cold-compile cost is recorded
   separately instead of being hidden inside the throughput window.
7. **Dataset precision** — `scripts/validate_dataset_precision.py` drives the
   official COCO caption evaluation. See `references/dataset-precision.md`.
8. **Report** — `MIGRATION_REPORT.json` / `.md` with every command, duration,
   status and failure tail. A failed step makes the Skill exit non-zero; there
   is no silent CPU fallback.

## Layout

```text
qwen35-ascend-migrate/
├── SKILL.md
├── agents/openai.yaml                     # interface metadata
├── scripts/
│   ├── _repo_root.py                      # locates the code the Skill drives
│   ├── check_env.py                       # read-only environment + model gate
│   ├── migrate.py                         # migration + validation chain
│   ├── deploy.py                          # config sweep + persistent server
│   └── validate_dataset_precision.py      # COCO caption precision gate
├── references/
│   ├── acceptance.md                      # the gates and their thresholds
│   ├── evidence.md                        # where every quoted number comes from
│   ├── environment-and-paths.md           # version pins, external deps, paths
│   └── dataset-precision.md               # the COCO dataset gate
├── logs/raw/                              # one preserved, quotable run
└── assets/repo/                           # vendored runtime code closure
    ├── server.py                              (portable copy only — see
    ├── cann_ops/                               "Self-contained" below)
    ├── mindspeed_mm/                          # Qwen3.5 + Triton GDN parts
    ├── evaluation/final/{align_hf_logits,eval_coco_official}.py
    ├── tests/test_npu_operators.py
    └── data/eval/coco_caption_refs200.json
```

`assets/repo/` is present in the portable copy archived in the CANN community
competition repository, and absent in the development copy inside the
open-source repository (which uses the repository's own code at its root).
Everything else is identical in both.

## Self-contained

The **portable copy** of this Skill — the one archived in the CANN community
competition repository — ships `assets/repo/`: the mechanical import closure of
the three entry points the Skill runs, 191 `.py` files, about 3 MB. Every
project-local import resolves inside that tree, and that is checked
mechanically, not by eye. With it the Skill runs from its own folder alone.

The **development copy** inside the open-source repository
(<https://gitcode.com/GewisLab/bukesiyi-sciforge>) deliberately does *not*
duplicate that tree: it uses the repository's own `server.py` and
`mindspeed_mm/` at the repository root, so there is one source of truth and no
chance of the two drifting apart. The resolution order below covers both cases
identically.

What is *not* vendored in either case, and must be installed on the host:

| dependency | needed for |
|---|---|
| `torch`, `torch_npu` | everything (wheels must match CANN/driver) |
| `transformers`, `safetensors`, `tokenizers` | checkpoint loading, HF reference |
| `triton-ascend` | the Triton GDN / conv1d kernels |
| `fastapi`, `uvicorn`, `pydantic` | `server.py` |
| `einops`, `scipy`, `numpy` | model code |
| `mindspeed` | `mindspeed_mm.fsdp.ops` (source install) |
| `megatron-core` | `mindspeed_mm/__init__.py` when `NON_MEGATRON` is unset (source install) |
| `fla`, `fla_npu`, `causal_conv1d` | **optional** — guarded, only for the `ascendc` / GPU-fla arms |

See `references/environment-and-paths.md` for the version pins that bite a
fresh machine.

### Where the code is found

`scripts/_repo_root.py` resolves, in order:

1. `--repo-root` / `QWEN35_REPO_ROOT` (explicit wins);
2. **`assets/repo/`**, when this copy carries it — so the Skill always runs the
   code it shipped with and cannot drift when the surrounding repository moves;
3. the nearest ancestor holding both `server.py` and `mindspeed_mm/` — this is
   what the development copy inside the open-source repository resolves to;
4. an ancestor holding `server.py` alone.

The Skill works unchanged at any depth:

```text
<repo>/.agents/skills/qwen35-ascend-migrate/scripts/migrate.py
<repo>/01_official/harness-challenge-2026/<Team>/<Skill>/scripts/migrate.py
```

If nothing matches it prints the directories it searched and exits non-zero,
rather than pointing `server.py` at the wrong path.

The full open-source repository — training entry points, the SciForge console,
the wider evaluation suites and every raw artifact — is at
<https://gitcode.com/GewisLab/bukesiyi-sciforge>.

## migrate.py options

| flag | meaning |
|---|---|
| `--model-path` | HF checkpoint directory (config.json + safetensors) |
| `--device` | `npu:0`, `npu:1`, … |
| `--out` | report directory |
| `--repo-root` | code root (default: auto-discovery) |
| `--max-model-len` | server context limit (default 8192) |
| `--max-batch-size` | server batch limit (default 8) |
| `--load-timeout` | seconds to wait for `/v1/models` (default 600) |
| `--skip-tests` | skip operator tests |
| `--skip-align` | skip HF logits alignment |
| `--skip-bench` | skip HTTP concurrency benchmark |
| `--json` | print the full report JSON |

## One-click deployment and tuning

```bash
python3 scripts/deploy.py --tune --device npu:0 --port 18120 --out reports/deployment/run-001

# status / stop
python3 scripts/deploy.py --status --out reports/deployment/run-001
python3 scripts/deploy.py --stop --out reports/deployment/run-001
```

It starts the real server configurations the checkpoint supports
(`max_batch_size` 8 / 16; `mtp` is skipped when the export has no `mtp.*`
weights), measures c1/c8 aggregate tokens/s over HTTP, selects the best measured
config, then starts a persistent server and records PID / port / load time in
`DEPLOYMENT.json`. It does **not** silently tune weights or claim a speedup; the
report only contains measured values. A config that fails is marked `error` and
skipped.

## Output

```text
<out>/
  server.log
  MIGRATION_MANIFEST.json
  MIGRATION_REPORT.json
  MIGRATION_REPORT.md
```

The report includes: git commit, Skill version, weight SHA256; CANN / torch /
torch_npu / transformers versions; `npu-smi` output and NPU count; model
architecture, layers, vocab, weight size; server load time, model id, smoke
response; HF logits alignment; operator test result; the concurrency benchmark.

## Evidence rules

- A number is quotable only with the artifact that produced it. `logs/raw/` is
  one such preserved run; `references/evidence.md` maps every quoted number to
  its file.
- Report medians and ranges, never a single best value. Session-to-session
  drift (~7% at c8) is larger than any config effect below c16.
- Record the cold first request separately from the throughput window; do not
  let Triton JIT time hide inside a speedup.
- Never mix two sessions into one comparison. The retired cap-8-vs-cap-16
  number in `references/evidence.md` is exactly that mistake.
- Retired numbers stay in the record **with** their retirement marker, so the
  history is auditable.

## When something fails

| symptom | cause | fix |
|---|---|---|
| `Could not locate the Qwen3.5-Ascend inference code` | no `assets/repo/` and no enclosing checkout | run from a full checkout, or pass `--repo-root` |
| `torch.npu.is_available() is false` | driver / CANN / `torch_npu` mismatch | check `npu-smi info`; `torch_npu` wheel must match CANN |
| `npu-smi info failed` | CANN environment not sourced | `source /usr/local/Ascend/ascend-toolkit/set_env.sh` |
| `no safetensors weight file found` | `--model-path` points at the wrong directory | it must hold `config.json` **and** `model.safetensors` |
| `server exited before health check` | `server.py` died while loading | read `<out>/server.log`; the tail is in the report |
| `smoke response did not contain 'ready'` | model loaded but cannot answer | check `<out>/server.log`; usually a dtype / kernel issue |
| `HF logits alignment failed` | metrics below the thresholds in `references/acceptance.md` | read `hf_alignment.json`; a large delta means a real mismatch, not noise |
| `expected at least 200 .jpg images` | COCO subset not fetched | see `references/dataset-precision.md` |
| a config in `deploy.py --tune` is `error` | that config cannot start on this host | it is skipped and recorded, not silently dropped |

Every failure writes `MIGRATION_REPORT.json` with `status: "error"`, the failing
step, and the log tail — and exits non-zero.

## Common mistakes

- **Pointing `--repo-root` at a directory that only contains `server.py`.**
  The alignment script and operator tests live next to it; a partial tree fails
  later and less clearly.
- **Installing a separate `triton==` pin on top of `triton-ascend`.** It
  replaces the Ascend backend. Trust `triton.__version__` at runtime, not
  `pip list`.
- **Quoting the 10.56x GDN number as an end-to-end training speedup.** It is
  prefill only; the decode step is a different kernel (5.78x over eager).
- **Quoting ~65 tok/s as single-stream.** That is batched HTTP aggregate
  throughput; single-stream HTTP is ~16-19 tok/s.
- **Comparing base and fine-tuned numbers from different runs.** Both sides
  must come from the same artifact.
- **Treating COCO caption metrics as the scientific benchmark.** They are
  general image description; the scientific work is evaluated separately.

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

These are measured values from the real host, not illustrative numbers — see
`logs/raw/` for the preserved run and `references/evidence.md` for the mapping.
Latency depends on host load and prompt length.

## Boundary

- Validated on **Qwen3.5-0.8B** with the `server.py` and `mindspeed_mm`
  implementation shipped in `assets/repo/`. A different Qwen3.5 size or an
  unrelated architecture requires checking `server.py`'s config/weight-key
  mapping.
- The Skill does **not** train or fine-tune. Training commands are in the
  open-source repository (`examples/qwen3_5/`, `scripts/`); the dataset
  precision gate validates an already-trained checkpoint.
- The Skill does **not** guarantee a speedup. It measures what the current
  eager/Triton recipe actually does and writes the numbers.
- If CANN is not installed, the environment gate fails with an actionable
  error; it does not attempt to install system drivers.
