# Qwen3.5-0.8B Ascend KV-cache / batching notes

> **Historical record (2026-10-22, eager-GDN path).** The throughput tables
> below were measured before the bf16 + Triton GDN serving switch and are
> superseded for current numbers by `reports/P11_DEPLOYMENT_METRICS.md` and
> `reports/experiments/SERVING_BF16.md`. The engineering content — the two cache
> bugs, the `aclnnCat` 161002 root cause, the batching design and the fallback
> path — is still the description of the code in this repo.

Date: 2026-10-22. Hardware: Ascend 910, 2 visible chips, CANN 9.1.0-beta.3,
torch 2.7.1 + torch_npu 2.7.1.post10, transformers 5.13.1.
All benchmarks below ran on `npu:1` (another job held `npu:0`). Timings are
process-level and the machine was shared, so expect a few percent noise.

## 1. Does cache decoding work?

Yes. `use_cache=True` prefill + incremental decode runs, and 64/64 greedy token
ids match the original `use_cache=False` path exactly (no NaN).

Measured (29-token prompt, 64 new tokens, greedy, in-process):

| config | prefill / TTFT | decode tok/s | e2e tok/s | peak HBM |
|---|---|---|---|---|
| no-cache, batch 1 (baseline) | 239 ms | 4.13 | 4.13 | 2.83 GB |
| cache, batch 1 | 234 ms | 26.14 | 23.78 | 2.94 GB |
| cache, batch 4 | 278 ms | 94.1 aggregate (23.5/req) | 85.2 | 3.08 GB |
| cache, batch 8 | 328 ms | 198.1 aggregate (24.8/req) | 175.3 | 3.36 GB |

Cache gives ~6.3x decode speedup at batch 1 and ~7.6x aggregate at batch 8
(95% CI not measured; one run each). `logits_to_keep=1` was also used for
prefill/decode, which removed a 32768 x 248320 logits tensor on long prompts.

## 2. Root cause of the `aclnnCat ... 161002` error

Two independent cache bugs, both fixed in
`mindspeed_mm/fsdp/models/qwen3_5/modeling_qwen3_5.py`:

1. **`Qwen3_5DynamicCache.get_mask_sizes` assumed a tensor.** transformers 5.13
   calls `get_mask_sizes(q_length, layer_idx)` with a plain Python int
   (`transformers/masking_utils.py`). The old code did
   `cache_position.shape[0]` -> `AttributeError`. It now accepts int or tensor.

2. **The decode branch passed a channels-last tensor to a channels-first conv
   update.** In `Qwen3_5GatedDeltaNet.forward`, prefill stores
   `conv_state` as `(batch, channels, kernel)` (channels-first), and
   `torch_causal_conv1d_update` / fla's `causal_conv1d_update` both expect
   `hidden_states` as `(batch, channels, seq)`. The decode path passed
   `mixed_qkv` as `(batch, seq, channels)`, so `torch.cat([conv_state,
   hidden_states], dim=-1)` hit `torch.Size([1])` vs `torch.Size([6144])`
   -> `aclnnCat` error 161002. The fix transposes in and out:
   `self.causal_conv1d_update(mixed_qkv.transpose(1, 2), ...).transpose(1, 2)`.
   No linear-attention layer was wrongly going through the KV `update()` path;
   the failing cat was the causal-conv state update inside GDN.

## 3. Long context (`--max-model-len`)

`--max-model-len` is enforced for prompt + generation. Prompts are prefilled
with cache and only 2 decode steps were timed (not full generation):

| prompt tokens | prefill time | prefill tok/s | decode/step | peak HBM |
|---|---|---|---|---|
| 2,048 | 0.50 s | ~4,100 | 39 ms | 3.28 GB |
| 8,192 | 2.44 s | ~3,360 | 42 ms | 4.22 GB |
| 32,768 | 9.18 s | ~3,570 | 51 ms | 8.13 GB |

32k was the largest tested **at the time** and the default `--max-model-len`
then. Later runs went to 262,144 prompt tokens at batch 1 (14.84 s / 47.3 GB,
see `reports/experiments/long_context_prefill_bf16.json`); the S x S mask is
still why batch > 1 above 100k was not tested. `--max-prefill-tokens` (default 65536) splits
combined prefill batches so several long prompts cannot blow up memory at once.

## 4. Batching status: partial but real

Implemented in `server.py` as a single background scheduler thread (the NPU
forward is inherently serialized):

- Bounded request queue (`--max-queue-size`, default 64).
- Batched prefill with left padding; **different prompt lengths are supported**
  and validated to match per-request prefill + decode exactly.
- Batched decode with per-request KV caches merged by left-padding full-attention
  K/V and a per-row 4D mask; GDN conv/recurrent states are concatenated on the
  batch dimension. Requests of different lengths can decode together.
- Continuous admission: new requests are prefilled and added while an existing
  batch is decoding, if room exists (`--max-batch-size`, default 8).
- 15 ms batching window (`--batch-window-ms`) so simultaneously-arriving
  requests share a prefill.

Through FastAPI `/v1/chat/completions`, 29-token prompt, 64 new tokens:

| concurrent requests | wall | aggregate tok/s | avg decode batch | TTFT (avg) | TPOT |
|---|---|---|---|---|---|
| 1 | 3.96 s | 16.2 | 1.0 | 524 ms | 61.6 ms |
| 4 | 4.23 s | 60.5 | 4.0 | 492 ms | 61.4 ms |
| 8 | 4.40 s | 116.4 | 8.0 | 453 ms | 62.5 ms |

HTTP per-request throughput is lower than the in-process number (16 vs 26 tok/s)
because of scheduler/sampling/HTTP overhead; aggregate scaling is ~7.2x at
batch 8.

**Limitations (not solved):**
- Prefill and decode share one forward stream; a long prefill blocks one decode
  step of the running batch. There is no chunked prefill or prefill/decode
  overlap.
- KV caches are physically re-merged/split every decode step. This costs
  allocations/copies that grow with batch size and sequence length; batch 8 is
  still ~7x faster than batch 1, but this is not a paged/continuous-batching
  implementation.
- One process = one NPU. No tensor parallel / multi-chip.
- A streaming client that disconnects does not cancel its request; it continues
  to completion in the background.
- Left padding means prefill compute is proportional to the longest prompt in
  the batch.

## 5. Fallback

`Qwen35InferenceEngine.cache_ok` is switched off permanently if any cache
prefill/decode raises; affected requests are regenerated (from their current
token ids) through the old `use_cache=False` loop, and later requests use the
slow path. `/metrics` exposes `cache.enabled` / `cache.failure_reason`.

Fault injection was tested at scheduler level: raising once in `decode_batch`
and once in `prefill_batch` both completed the requests in no-cache mode
(`cache_ok=False`), with no crash. `--no-cache` also runs the whole server in
the baseline path.

## 6. Files changed

- `server.py` — rewritten inference engine + scheduler:
  KV-cache batched prefill/decode, continuous admission, bounded queue,
  `--max-model-len`, `--max-batch-size`, `--max-queue-size`,
  `--max-prefill-tokens`, `--batch-window-ms`, `--no-cache`, `/metrics`,
  real `usage` token counts, runtime no-cache fallback, `torch.npu.set_device`,
  free HCCL port selection.
- `mindspeed_mm/fsdp/models/qwen3_5/modeling_qwen3_5.py` — two cache fixes
  (`get_mask_sizes` int handling; conv-state transpose in the GDN decode branch).
- `reports/final/kv_cache_benchmark.json` — all raw numbers.
- `reports/final/kv_cache_notes.md` — this file.

No training configs, data, docs, or PDFs were touched.

## 7. Reproduce

Server:

```bash
cd /workspace/qwen3_5_0.8B_ascend
python server.py --port 8200 --device npu:1 \
  --max-model-len 32768 --max-batch-size 8
curl -s http://127.0.0.1:8200/health
curl -s http://127.0.0.1:8200/metrics
curl -s -X POST http://127.0.0.1:8200/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-0.8b","messages":[{"role":"user","content":"Write the numbers 1 through 40 in English words, one per line."}],"max_tokens":64,"temperature":0}'
```

Cache-vs-no-cache correctness (64 greedy ids):

```python
# in-process: same engine code as server.py
import sys; sys.argv=['x','--device','npu:1']; sys.path.insert(0,'/workspace/qwen3_5_0.8B_ascend')
import server as srv
e = srv.Qwen35InferenceEngine(device='npu:1'); e.load()
p = e.encode_chat([{"role":"user","content":"What is 2+2? Answer briefly."}])
c, lg = e.prefill_batch([p])
# compare e.decode_batch(...) greedy ids with e.no_cache_logits(...) over 64 tokens
```

The full benchmark driver used for the JSON was run in-process against the same
engine class (warmup, then no-cache / cache b1 / b4 / b8 / mixed-length b4 /
2k-8k-32k prefill), followed by an HTTP client run for the scheduler numbers.

## 8. Unresolved / caveats

- Batching is batched prefill + batched decode with continuous admission, not
  paged continuous batching; the per-step cache merge is the main remaining
  overhead.
- Long prompts above 32k were not exercised end-to-end; memory scales with the
  S x S attention mask and with prompt length.
- Throughput numbers were taken on a shared machine with another server on
  `npu:0` and background CPU jobs, and right before a 2-chip SFT run started;
  absolute values may shift under a quiet or fully loaded machine.