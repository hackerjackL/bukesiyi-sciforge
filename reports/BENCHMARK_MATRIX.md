# Benchmark matrix — what is measured and where

| Area | Benchmark / check | n | Result | Raw artifact |
|---|---|---|---|---|
| Precision | official 100-iter COCO/LLaVA run | 100 it | loss 1.925482→1.448867; official 1.924621→1.448866 | `final/precision_100iter_final.*` |
| Precision | operator correctness (RMSNorm/RoPE/SiLU/Flash/linear/GDN) | 6 checks | 5/5 pytest + GDN rel_l2 4.99e-4 | `final/gdn_precision.json`, pytest |
| Precision | HF logits, base | 31 tokens | cos 0.999749, rel_l2 1.31%, top-1 96.8% (eager reference run) | `final/hf_alignment.json` |
| Precision | HF logits, final app model (**shipped Triton path**) | 31 tokens | cos **0.999797**, rel_l2 **1.32%**, top-1 **93.5%**, top-5 **1.0** | `migration/run-003/hf_alignment.json` |
| Precision | cache/batch equivalence, **fp32** (eager reference) | 32/2×17 | token-identical | `final/cache_equivalence.json` |
| Precision | cache equivalence, **bf16** (shipped Triton path) | 32 | 27/32 identical, then a bf16 near-tie (top-2 logit margin 0.0) flips argmax at index 27 — bitwise NOT claimed | `final/cache_equivalence.json` |
| Precision | MTP equivalence, **bf16** (same path both sides) | 64 | 64/64 token-identical + fault-injection rollback | `final/mtp_equivalence.json` |
| Public | SciTLDR test | 618 | ROUGE-L .1936→**.2137** | `final/scitldr_test618_base.json`, `scitldr_test618_appidea.json` |
| Public | QASPER val | 661 | ROUGE-L .0403→**.1311** | `final/qasper_val661_base.json`, `qasper_val661_appidea.json` |
| Public | arXiv proposals | 190 | ROUGE-L .1304→**.1408** | `final/proposals_190_base.json`, `proposals_190_appidea.json` |
| Public | OpenReview | 95 | ROUGE-L .1218→**.1507** | `final/openreview_95_base.json`, `openreview_95_appidea.json` |
| Agentic | 25 held-out groups | 25 | survey F1 .269→**.491**; critic .792→**.833** | `final/agentic25_base.json`, `agentic25_appidea.json` |
| Decision | learned verifier | 25 groups / 170 cand | pairwise .852 vs .669; top-3 .92 vs .72 | `experiments/verifier_heldout_metrics.json` |
| COCO | official caption, 200 images × 5 refs | 200 | BLEU-4 .2037 / ROUGE-L .4485 / CIDEr .5724 | `final/coco_official_caption.json` |
| Operator speed | GDN Triton vs eager | model shape | 10.56x median; rel_l2 4.99e-4 | `final/gdn_bench.json` |
| Operator speed | causal_conv1d | D=1024,K=4 | 0.92x (slower; correctness fix) | `final/gdn_bench.json` |
| Operator speed | **GDN fused-recurrent (decode)** | B=1,H=16,dk=dv=128 | **5.78x** @1 token, 9.38x @2, 12.78x @4; out cos 0.99999 | `final/fused_recurrent_bench.json` |
| Training | end-to-end Triton vs eager recipe | 60 it | 912 vs 4788 ms; 5.25x | `experiments/training_gdn_triton_vs_eager.json` |
| Serving | HTTP short prompt c1/c8, bf16 | 27-token prompt, 64 out | 22.4 / 166.2 tok/s (historical fp32 22.6 / 156.3) | `experiments/SERVING_BF16.md` |
| Serving | HTTP concurrency c1/c4/c8, bf16 + Triton | 27-token prompt, 32 out | 33.89 / 124.29 / 241.32 tok/s | `migration/run-003/MIGRATION_REPORT.json` |
| Serving | concurrency scaling cap 8 vs 16, c1–c16, 4 alternating sessions | 27-token prompt | c1–c8 no measurable difference; c16 cap 16 424.48 vs cap 8 241.49 tok/s | `experiments/conc_ab.json` |
| Serving | long context prefill, bf16, steady state | 31k–250k | 0.80→**14.84 s** (39k→16.9k tok/s); 47.3 GB after 250k (eager historical 70.83 s; first request per length pays a one-time JIT) | `experiments/long_context_prefill_bf16.json` |
| Serving | NIAH | 8k–262k | 4/4 hit | `final/niah.json` |
| Serving | MTP batch-1 | 862-token prompt | 31.30→44.48 tok/s; TPOT 28.5→19.1 ms; 84.1% acceptance | `final/server_mtp.json` |
| Retrieval | arXiv query → DOI-tagged papers (live) | 8 | real papers, DOI from arXiv API, query/timestamp provenance | per-run `.runs/retrieval/*.json` |
| Bilingual app | random 20-question set seed42 (10 EN + 10 ZH), live arXiv | 20 | 20/20 ok; 54 proposals, 54/54 unique titles, 108/108 verbatim spans, 20/20 critic PASS; 25 guarded ZH translations | `experiments/random_bilingual_seed42.json`, `experiments/random_bilingual_eval.md` |
| **App-idea SFT** (shipped Triton path) | same-papers A/B, 20 new questions (seed44), base vs SFT | 20 | 19/20 vs 19/20 critic PASS (one shared failure); 58 vs 55 proposals; 1 vs 1 bad spans (that shared failure); 0 vs 0 empty runs; local 0.8B verifier 8–7–4 (parity) | `experiments/appidea_ab_seed44_triton.json`, `appidea_ab_seed44_verifier.json`, `APP_IDEA_SFT.md` |
| App-idea SFT (earlier eager-path run) | same A/B before the Triton switch | 20 | 20/20 vs 18/20 critic PASS; 57 vs 51 proposals; different live paper set | `experiments/appidea_ab_seed44_eager.json` |
| App-idea SFT retention | SciTLDR/QASPER/proposals/OpenReview, 50 each | 200×2 | ROUGE-L .1941→.2167 / .0257→.1363 / .1295→.1407 / .1239→.1524 | `experiments/ret_*50.json` |
| Migration | `qwen35-ascend-migrate` v1.1 full run, final model | 1 | load 228.1 s (cold compile cache; 34.0 s warm); smoke 0.11 s; HF cos .999797 / rel_l2 1.32% / top-1 93.5%（top-5 overlap 1.0）; 5 operator tests; c1/c4/c8 33.89/124.29/241.32 tok/s | `reports/migration/run-003/MIGRATION_REPORT.json` |
| Deploy/tune | final app-idea SFT, 2 configs × c1/c2/c4/c8/c16 HTTP, bf16, 4 alternating sessions × 5 repeats | 40 | c1–c8 两档无可测差别；c16: cap16 424.48 / cap8 241.49 tok/s | `reports/experiments/conc_ab.json` |

No line here is a mock. `scripts/check_claims.py` re-validates the key ones.
