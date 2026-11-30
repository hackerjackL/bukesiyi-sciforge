# Acceptance contract

Every number the Skill reports is judged against this contract. A run that
does not meet it exits non-zero; nothing is silently relaxed.

## Scope

| Item | Value |
|---|---|
| Model | Qwen3.5-0.8B (24 text layers: 18 GatedDeltaNet linear-attention + 6 full-attention) |
| Source | HuggingFace checkpoint (`config.json` + `model.safetensors`) |
| Target device | Ascend 910, single chip (`npu:0`) for the whole Skill |
| dtype | `bfloat16` (server default) |
| GDN implementation | `triton` (the shipped path) |
| Attention implementation | `sdpa` |
| MTP | off (the Skill only offers it when the checkpoint carries `mtp.*` tensors) |

## Gates, in order

1. **Environment gate** — `npu-smi info` succeeds, `torch.npu.is_available()`
   is true, `torch_npu` / `transformers` / `triton` import, and the checkpoint
   directory holds `config.json` plus a safetensors weight file whose SHA256 is
   recorded.
2. **Server start** — `server.py` answers `/v1/models` within `--load-timeout`
   (default 600 s). If the process dies first, the failure is the server log
   tail, not a generic timeout.
3. **Inference smoke** — one greedy chat completion whose reply contains the
   word `ready`. An empty reply or a reply without `ready` fails the run.
4. **HF↔NPU logits alignment** — the same checkpoint through this repo's
   Ascend implementation and the upstream `transformers` implementation, one
   fixed prompt, all positions. Thresholds (from
   `assets/repo/evaluation/final/align_hf_logits.py`):

   | metric | minimum / maximum |
  |---|---|
   | cosine similarity | >= 0.999 |
   | relative L2 | <= 0.02 |
   | top-1 agreement | >= 0.93 |
   | top-5 overlap | == 1.0 |
   | all logits finite | true |

   top-1 is gated at 0.93 rather than higher on purpose: the shipped bf16
   Triton path rounds one intermediate to bf16, which flips a few near-tie
   argmax positions while cosine stays > 0.9997 and top-5 overlap stays 1.0.
   Serving correctness is therefore gated on top-5 == 1.0 plus the greedy
   equivalence suites, not on top-1 alone.
5. **Operator correctness** — `tests/test_npu_operators.py`, 5 strict-assert
   tests (native RMSNorm / RoPE / SiLU-mul / FlashAttention / linear attention),
   each against a CPU reference implementation.
6. **Deployment benchmark** — aggregate tokens/s at concurrency 1 / 4 / 8 with
   greedy decoding, after a warm-up request whose cold-compile cost is recorded
   separately rather than hidden inside the throughput window.

## Evidence

A run is only quotable if it preserves all of:

- the exact command line and every flag;
- `MIGRATION_MANIFEST.json` (source checkpoint, target device, dtype, attention
  and GDN implementation, weight SHA256);
- `MIGRATION_REPORT.json` / `.md` (per-step status, duration, failure tail);
- `server.log` (the raw server output for the whole run);
- `hf_alignment.json` (the alignment metrics and the thresholds applied);
- the git commit of the tree that produced it.

`logs/raw/` in this Skill is one such preserved run. See `references/evidence.md`.

## What is explicitly out of scope

- Training and fine-tuning. The Skill migrates and validates an existing
  checkpoint; it never trains. Dataset-based fine-tuning precision is a
  separate gate — see `references/dataset-precision.md`.
- Any claim of a speedup. The Skill measures what the current recipe does and
  writes the numbers down; it does not assert an improvement.
