# Optimization backlog — next controlled experiments

Main is the single source of truth. This file lists *candidate* work; only
measured, adopted results belong in `reports/`.

## Serving / deployment

1. **Prefix cache** for repeated system prompts and local-corpus prefixes.
   Target: lower TTFT on repeated paper sets; no change to output tokens.
2. **Chunked prefill** for 100k+ prompts, with prefill/decode overlap.
   Target: lower TTFT and stable 100k batch 2/4.
3. **Paged KV cache** only after prefix cache/chunked prefill measurements.
   Target: remove per-step merge/split copy, improve c8 and long-context
   concurrency; validate against the current bf16 baseline.
4. **MTP batch>1** (per-slot draft/verify state); fallback to non-MTP for
   sampling and unsupported batches. Validate 64/64 token equivalence.
5. **KV/activation quantization** (int8/W8A8) with precision and NIAH checks;
   keep bf16 as the reference path.
6. **Multi-chip serving** only if single-chip c8 becomes the bottleneck.

## Training / post-training

1. **Context-robust data mixing** with curriculum and quote-heavy sampling;
   evaluate on both the 4-paper and 8-paper held-out groups before adoption.
2. **Rejection-sampling fine-tuning**: generate candidates with the SFT model,
   score with citation/quote/schema rules, retrain on selected outputs.
3. **DPO / preference optimization** using generated or human preference pairs;
   require held-out pairwise and top-3 verifier checks.
4. **Verifier refresh** only with new held-out groups; do not train on the
   evaluation set.
5. **FSDP2 overlap**: current released plan is 1/1; any future change needs a
   100-iter loss/step-time comparison before adoption.

## Workflow / application

1. **Evidence graph** across papers (agreement, contradiction, method chains)
   instead of pairwise matches only.
2. **Multi-round proposal refinement**: generate 6–8, critique, revise, rerank
   to 1–3; all model-written and evidence-validated.
3. **Semantic prior-art/novelty check** using embeddings or a reranker; replace
   TF-IDF for the prior-art field.
4. **Chunk-level local PDF retrieval** (section-aware) instead of first 8k chars.
5. **Bilingual evaluation set**: 50–100 cross-domain questions with retrieval
   relevance, proposal validity, exact evidence and critic PASS as metrics.

## Gates

- Serving: real c1/c8 + 32k/100k/250k, HBM, token correctness; no extrapolation.
- Training: 100-iter loss parity plus step-time; no adoption on one short run.
- Workflow: fixed held-out prompts; exact-span checks; human review remains
  mandatory.
