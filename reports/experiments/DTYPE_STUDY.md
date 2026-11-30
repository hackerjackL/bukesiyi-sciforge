# GDN dtype study -- fp32 vs fp16 vs bf16 on the Triton kernels

Measured on npu:0, Ascend 910, CANN 9.1.0-beta.3, triton-ascend 3.2.1,
torch_npu 2.7.1.post10. Raw JSON: dtype_precision.json, dtype_speed.json,
dtype_http.json, dtype_long_context.json.

## Why this study exists

The repo previously stated the Triton GDN kernels are **bf16-only** and that
float32 must fall back to the eager reference because the AI Core cube unit
takes bf16/fp16 matmul operands. That is wrong. The kernels accept
fp32/fp16/bf16; what blocked fp32 is an explicit policy guard copied from
upstream fla in chunk_gated_delta_rule() and ChunkGatedDeltaRuleFunction,
which raises on float32 before the kernel is ever launched:

    if q.dtype == torch.float32:
        raise ValueError("ChunkGatedDeltaRuleFunction does not support float32.")

Lifting the guard makes all three dtypes run. This file records what that buys
and what it costs.

## 1. Accuracy vs the PyTorch reference

Shape B=1,T=512,H=16,dk=128,dv=128. rel_l2 against torch_chunk_gated_delta_rule /
torch_recurrent_gated_delta_rule, greedy, identical inputs.

| dtype | prefill rel_l2 | prefill cos | prefill state rel_l2 | decode rel_l2 | decode cos | finite |
|---|---:|---:|---:|---:|---:|---|
| float32 | 2.589e-07 | 1.000000 | 2.861e-07 | 2.603e-07 | 1.000000 | True |
| float16 | 7.325e-04 | 1.000000 | 5.230e-04 | 5.061e-04 | 1.000000 | True |
| bfloat16 | 5.870e-03 | 0.999983 | 4.216e-03 | 5.533e-03 | 0.999987 | True |

fp32 is 22672x more accurate than bf16 on prefill and 21254x on decode.
fp32 sits at the fp32 rounding floor (2.6e-7): the Triton kernel and the
reference agree to machine precision.

## 2. Kernel speed

B=1,T=1024,H=16,dk=128,dv=128, 5 repeats x 50 iterations, median.

| dtype | prefill eager ms | prefill Triton ms | speedup | decode eager ms | decode Triton ms | speedup |
|---|---:|---:|---:|---:|---:|---:|
| float32 | 15.721 | 1.337 | 11.76x | 0.576 | 0.086 | 6.71x |
| float16 | 17.791 | 1.337 | 13.31x | 0.648 | 0.086 | 7.55x |
| bfloat16 | 16.741 | 1.291 | 12.96x | 0.636 | 0.085 | 7.47x |

The Triton kernel is nearly dtype-insensitive: fp32 is 3.5% vs bf16 on prefill
and 0.8% on decode. The eager reference is flat too, so the ratio barely moves.

## 3. HTTP concurrency (shipped server, base model)

server.py --max-batch-size 8, 27-token prompt, 64 new tokens, greedy,
3 repeats per concurrency, median.

| config | gdn_impl | c1 tok/s | c4 tok/s | c8 tok/s |
|---|---|---:|---:|---:|
| bf16 (shipped default) | triton | 34.73 | 124.38 | 242.57 |
| fp32 (shipped today) | eager | 33.13 | 120.92 | 226.04 |
| fp32 + Triton (experiment) | triton | 37.36 | 139.55 | 245.01 |

| fp32+Triton vs bf16+Triton | c1 | c4 | c8 |
|---|---:|---:|---:|
| | 7.6% | 12.2% | 1.0% |

fp32 through the Triton kernels is the fastest of the three at every
concurrency level. The mechanism is not established: fp32 moves twice the bytes
of bf16, so a bandwidth-bound kernel should be slower, not faster. Treat this as
a measured result on this host, not as a law.

## 4. Long-context prefill and memory

--max-batch-size 1 --max-model-len 262144 --max-prefill-tokens 262144,
2 decode tokens. hbm_mb_after is an npu-smi sample taken after the request,
not a sampled peak.

| requested | bf16 actual | bf16 secs | bf16 tok/s | bf16 HBM MB | fp32 actual | fp32 secs | fp32 tok/s | fp32 HBM MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32768 | 37842 | 8.96 | 4222.1 | 8760 | 37842 | 6.74 | 5617.1 | 14169 |
| 131072 | 151272 | 15.11 | 10013.6 | 22403 | 151272 | 18.86 | 8019.6 | 37817 |
| 262144 | 234127 | 22.27 | 10512.1 | 30454 | 234127 | 34.39 | 6808.2 | 56177 |

fp32 uses **1.6-1.9x the HBM** of bf16 and crosses over from faster to slower
between 37k and 151k prompt tokens. At 234k tokens fp32 sits at 56.2 GB of the
64 GB on the card (88%), so the 262k case is close to the ceiling; bf16 uses
30.5 GB for the same prompt.

**That is why bf16 stays the shipped default.** The accuracy win (2.6e-7 vs
5.9e-3) is real and free at short context, but at long context fp32 costs 54%
more prefill time and nearly doubles memory. FP32_TRITON=1 exists for
precision-critical, short-context work, not as a replacement default.

## 5. What changed and what did not

Changed:

- server.py: /health reported gdn_impl derived from the dtype string
  ("eager" if dtype == "float32" else "triton"), so it lied whenever fp32 ran
  the Triton kernels. It now reports the value actually configured, and
  reports unknown instead of eager before the model is loaded.
- server.py: the comment claiming the kernels are bf16-only was wrong; it now
  states the real reason (upstream fla policy guard) and the measured fp32
  accuracy.
- server.py gained FP32_TRITON=1, an opt-in flag routing float32 through the
  Triton kernels. Default behaviour is unchanged (float32 -> eager reference).
- evaluation/final/align_hf_logits.py: same wrong claim in the threshold
  comment; corrected.

Not changed:

- The shipped default stays bf16. fp32 doubles the activation/KV footprint,
  which is the binding constraint at 250k context (47.3 GB of 64 GB at bf16).
- The upstream guard stays in place and is honoured unless FP32_TRITON=1.
- No training path was touched; only the forward kernels were measured.

## 6. Reproduce

    # accuracy + kernel speed
    python3 -I tests/triton/dtype_study.py
    # HTTP concurrency + long context (temporarily lifts the guard, restores after)
    bash scripts/bench/dtype_http.sh
    bash scripts/bench/dtype_long_context.sh

