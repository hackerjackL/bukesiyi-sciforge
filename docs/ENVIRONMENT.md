# Environment (verified)

This file records the environment in which the numbers in `reports/final/`
were produced.  It is intentionally stricter than the old README.

## Hardware / OS

| Item | Value |
|---|---|
| NPU | Ascend 910 (2 chips visible), 64 GB HBM each |
| `npu-smi` | 26.1.1 |
| OS | openEuler 24.03 (LTS-SP3), aarch64 |
| CPU / RAM | 640 vCPU / ~2 TB (host); training itself is 2-chip |
| CANN | `/usr/local/Ascend/cann-9.1.0-beta.3` |
| Driver | matching the CANN install |

## Python stack

| Package | Version |
|---|---|
| Python | 3.12.13 |
| torch | 2.7.1+cpu |
| torch_npu | 2.7.1.post10 |
| transformers | 5.13.1 |
| triton | 3.2.0 (runtime version; provided by triton-ascend) |
| triton-ascend | 3.2.1 |
| mindspeed | 0.12.1 (editable, `/opt/MindSpeed-26.1`) |
| megatron-core | 0.12.1 (editable, `/opt/Megatron-LM`) |
| modelscope | 1.40.2 |
| deepspeed | 0.19.8 (optional; not used by FSDP2) |

`mindspeed_mm` is this repository's package (`pip install -e .`), not the
PyPI `mindspeed-mm` package (which does not exist).

## Install

```bash
# 1) Python deps (use the Huawei mirror if the default index is slow)
pip install -r requirements.txt

# 2) MindSpeed / Megatron-LM are already installed editable in the image:
#    /opt/MindSpeed-26.1 and /opt/Megatron-LM
#    If rebuilding, follow the official MindSpeed-MM 26.1 install steps.

# 3) This repo
pip install -e .

# 4) CANN env (already sourced in the image)
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## Verified commands

```bash
# NPU operator tests: 5/5 pass with strict assert thresholds
python3 -m pytest tests/test_npu_operators.py -q

# Triton GDN precision / benchmark (reproduced 2026-10-22)
python3 tests/triton/gdn_eager_vs_triton.py   # rel_l2 4.99e-4
python3 tests/triton/gdn_bench.py             # GDN 10.56x median; conv1d 0.92x (slower)

# Base text server (KV cache + batched decode)
python3 server.py --port 8100 --max-batch-size 8 --max-model-len 32768

# 100-iter multimodal precision run (official COCO/LLaVA config)
torchrun --nproc_per_node 2 mindspeed_mm/fsdp/train/trainer.py \
  examples/qwen3_5/qwen3_5_0.8B_precision_100iter.yaml

# App-idea SFT (final app model): 1,490 app-format samples + 6,257 structured,
# 10,727 mix / 2,640 iter / lr 6e-6
python3 scenario/agentic/build_app_idea_data.py --workers 8
python3 scenario/agentic/build_app_mix.py --repeat 3
bash scripts/train_agentic.sh scenario/agentic/finetune_app_idea.yaml 2 6002

# Official multimodal COCO SFT (1800 train / 200 val, 900 iters)
bash scripts/train_coco.sh examples/qwen3_5/qwen3_5_0.8B_coco_caption_sft.yaml
```

## App-idea data

`scenario/agentic/build_app_idea_data.py` generates the app-format corpus with
the exact `scripts/model_ideas.py` prompts and produces 1,490 bilingual
app-format samples from 597 paper groups. `build_app_mix.py` combines them 3×
with the 6,257 structured samples into the 10,727-sample final mix. Every sample
is checked for two distinct citations, length, unsourced numbers, overclaim
phrases and duplicate responses. Details:
`reports/experiments/APP_IDEA_SFT.md`.

Public datasets used in the multi-task mix are under `/workspace/agentic_data/`
(outside the repo) and listed in `/workspace/agentic_data/MANIFEST.md`:
SciTLDR, QASPER, OpenReview papers+reviews, arXiv research proposals, etc.

**Evaluation is self-contained:** the four held-out slices actually used in the
reports are frozen in `data/eval/*.json` (3.1 MB) with SHA256 in
`data/eval/MANIFEST.json`. Use `eval_public.py --slice data/eval/<file>.json`;
the external `agentic_data` tree is only needed to *regenerate* the slices with
`scripts/freeze_eval_slices.py`.

## Long context

`server.py --max-model-len 262144 --max-prefill-tokens 65536 --max-batch-size 1`
measured 250,216 prompt tokens in **14.84 s (16,860 tok/s)** steady-state, 47.3 GB after run
with bf16 (eager historical: 70.83 s; the first request at each new length on a
fresh server pays a one-time Triton JIT, 18.00 s at 250k).
128k: 35.9 s. Batch >1 at 100k+ was not tested; use batch 1.

## dtype dispatch (bf16 default, fp32 opt-in)

`server.py` picks the GDN implementation at load time from `--dtype`:

| `--dtype` | GDN / conv1d | why |
|---|---|---|
| `bfloat16` (default) | Triton kernels | shipped path |
| `float32` | PyTorch reference (`gdn_implementation=eager`) | upstream fla guard |
| `float32` + `FP32_TRITON=1` | Triton kernels | explicit opt-in |

The Triton GDN kernels are **not** bf16-only. They accept fp32/fp16/bf16; what
normally blocks fp32 is a policy guard copied from upstream fla that raises on
float32 before the kernel runs. `FP32_TRITON=1` lifts that guard for one
explicit opt-in — nothing falls back silently.

Measured trade-off (`reports/experiments/DTYPE_STUDY.md`, `npu:0`):

| | bf16 + Triton | fp32 + Triton |
|---|---|---|
| rel_l2 vs PyTorch reference (prefill) | 5.87e-03 | **2.59e-07** |
| HTTP c1 / c4 / c8 tok/s | 34.73 / 124.38 / 242.57 | **37.36 / 139.55 / 245.01** |
| 234k-token prefill | **22.27 s** | 34.39 s |
| HBM after 234k prefill | **30.5 GB** | 56.2 GB |

fp32 is more accurate and faster at short context, but at long context it costs
54% more prefill time and nearly doubles memory (56.2 GB of 64 GB), so **bf16
stays the default**. Reproduce:

```bash
python3 -I tests/triton/dtype_study.py                       # accuracy + kernel speed
bash scripts/bench/dtype_http.sh                             # c1/c4/c8, three configs
bash scripts/bench/dtype_long_context.sh                     # 32k/131k/262k + HBM
```

## Concurrency-cap scaling (c1/c2/c4/8/16, alternating A/B)

`deploy.py --tune` in `reports/deployment/run-003/` reported cap 8 ahead of cap
16 by 12.19 tok/s (+5.1%) at c8 from **one session, one pass**.  Re-measuring
with alternating session order flipped the sign, so that number is retired.
The current claim is `reports/experiments/conc_ab.json` (4 sessions,
16 -> 8 -> 16 -> 8, 5 repeats per point, `npu:0`, bf16, Triton GDN, sdpa,
MTP off, 27-token prompt, 32 output tokens):

| concurrency | cap 8 | cap 16 | diff (8-16) | cap 8 stdev | verdict |
|---|---:|---:|---:|---:|---|
| c1 | 33.28 | 34.91 | -1.63 | 2.01 | no measurable difference |
| c2 | 66.03 | 65.78 | +0.25 | 3.84 | no measurable difference |
| c4 | 118.25 | 128.81 | -10.56 | 8.88 | within session drift |
| c8 | 237.72 | 240.55 | -2.83 | 17.89 | no measurable difference |
| c16 | 241.49 | 424.48 | -182.99 | 17.18 | **cap 16 far ahead** |

Session-to-session drift (~7% at c8) is larger than any config effect below
c16, so neither cap may be called faster in the c1-c8 range.  At c16 cap 8
queues the surplus: per-request throughput collapses 29.71 -> 15.10 tok/s
while the aggregate stays flat.

```bash
python3 -I scripts/bench/conc_ab.py --sessions 4 --repeats 5
```

## MTP in `server.py` (final, default off)

```bash
python3 server.py --port 8100 --device npu:0 --mtp --max-model-len 262144
python3 tests/test_server_mtp.py
python3 scripts/bench_server_mtp.py
```

Batch-1 greedy only: 64/64 token equivalence, 44.48 tok/s (bf16; historical 32.29-34.81 fp32) vs 31.30
base, TPOT 28.5 -> 19.1 ms, 84.1% acceptance. Batch>1 and sampling fall back.
See `reports/final/SERVER_MTP.md`.

## Fused-operator tuning (2026-10-23)

```bash
python3 tests/triton/gdn_bench.py --repeats 5   # GDN/conv1d, writes reports/final/gdn_bench.json
python3 tests/triton/fused_operator_tuning.py               # RMSNorm/RoPE/SiLU/Flash, reports/final/fused_operator_tuning.json
bash scripts/run_gdn_sweep.sh                   # chunk/BV sweep, reports/final/gdn_sweep.json
python3 tests/triton/gdn_eager_vs_triton.py     # strict rel_l2, reports/final/gdn_precision.json
```

Results (same host, 5 repeats x 50 iterations, median, `npu:0`).

**Triton kernels** (`gdn_bench.py` -> `reports/final/gdn_bench.json`, model
shape `B=1,T=1024,H=16,dk=dv=128` / `B=1,T=1024,D=1024,K=4`):

| op | eager | Triton | speedup |
|---|---|---|---|
| GDN chunk (prefill) | 16.597 ms | **1.572 ms** | **10.56x** |
| causal_conv1d | 0.158 ms | 0.173 ms | 0.92x (slower) |

`conv1d` is a correctness fix only and is **not** counted as a speedup.

**CANN aclnn fused ops** (`fused_operator_tuning.py` ->
`reports/final/fused_operator_tuning.json`; this script lives under
`tests/triton/` but benchmarks `torch_npu` aclnn operators, not Triton):

| op | aclnn op | eager | speedup | max_abs |
|---|---|---|---|---|
| RMSNorm | `npu_rms_norm` | 0.083 ms | 2.67x | 0.0 |
| RoPE | `npu_rotary_mul` | 0.0922 ms | 3.98x | 0.0 |
| SiLU-up | `F.silu` NPU dispatch | 0.0826 ms | 1.11x | 0.0 |
| FlashAttention | `npu_fusion_attention` | 0.0645 ms (SDPA) | 1.09x | **0.0101** (bf16) |

Three of these four are on the **shipped** model path: `npu_rms_norm` +
`F.silu` in `Qwen3_5RMSNormGated.forward`, `npu_rotary_mul` in
`apply_rotary_pos_emb` (chunked at 2048 tokens to stay inside the fused
backward's tiling limit). **FlashAttention is not**: the 6 full-attention
layers run `sdpa` on this CANN build, so the 1.09x is a micro-benchmark plus
the causal-mask bug fix (`npu_fusion_attention` with `sparse_mode=3`
silently degenerated to non-causal, cos 0.518); the value of that fix is
correctness, not throughput. Do not claim the shipped attention path is
1.09x faster.

GDN chunk=16 is ~10% faster than the default 64; the shipped SFT weights were
trained with 64.

## Inference equivalence and HF alignment

```bash
python3 tests/test_server_cache.py          # no-cache/cache + batched prefill/decode
python3 tests/test_server_mtp.py            # MTP token equivalence + rollback
python3 evaluation/final/align_hf_logits.py # repo model vs upstream transformers logits
```

Measured: 32/32 cache tokens, 2x17 batched-decode tokens, 64/64 MTP tokens
identical; HF logits cosine 0.999749 / rel_l2 1.31% / top-1 93.5%（top-5 overlap 1.0） (bf16).

## Long-context quality (NIAH)

```bash
python3 server.py --port 18130 --device npu:0 --max-batch-size 1 \
  --max-model-len 262144 --max-prefill-tokens 65536 &
python3 evaluation/final/bench_niah.py --api-base http://127.0.0.1:18130/v1
```

4/4 hit at 8,165 / 32,742 / 131,048 / 262,103 tokens (50% depth). This is a
single-needle synthetic test, not a claim about all long-document tasks.

## Known deviations / caveats

- `attn_implementation=sdpa`, not the official `flash_attention_2`: on this
  CANN build `aclnnFlashAttentionVarLenScore` tiling fails with 161001.  The
  GDN/conv1d Triton path is unaffected.  Do not claim the 6 full-attention
  layers used flash attention on this machine.
- The current serving path is `server.py` (text-only, custom decode).  It is
  not vLLM.  See `reports/final/` for the measured KV-cache/batching status.
- `causal_conv1d` Triton is currently slower than the eager baseline in
  `tests/triton/gdn_bench.py` (0.83x on 2026-10-22); do not quote 1.85x.
- `opencv-python-headless` is used because the container has no `libGL.so`.
- `/dev/shm` is 16 GB here; older notes about a 64 MB limit apply to the old
  container, not this one.
- `cannsim` appears in `docs/pip-freeze.txt` only because it is part of the
  official CANN toolkit install
  (`/usr/local/Ascend/cann-9.1.0-beta.3/tools/simulator/bin/cannsim-0.1.0-...whl`).
  No code in this repository imports it; every number in `reports/final/` was
  measured on real `npu:0` hardware.
- `pip list` reports `triton 3.9.0` on this image, but the code that actually
  executes is `triton 3.2.0` (`triton/__init__.py: __version__ = '3.2.0'`):
  `triton-ascend 3.2.1` installs its own `triton/` tree (it provides
  `triton/backends/ascend`) over whatever pip had unpacked, and does not
  rewrite the `triton-*.dist-info` metadata. Every number in `reports/final/`
  was produced with `triton.__version__ == 3.2.0` + `triton_ascend 3.2.1`;
  `reports/migration/run-003/MIGRATION_REPORT.json` records `triton = 3.2.0`.
  Do not install a separate `triton==` pin on top of triton-ascend — it
  replaces the Ascend backend.
## Verifier

The verifier head is tracked at `data/verifier/verifier.pt`; it is trained on
frozen base-model hidden states and 12 evidence features. Held-out 25 groups:
pairwise 0.852 vs 0.669, top-3 0.92 vs 0.72. It re-ranks candidates only.
