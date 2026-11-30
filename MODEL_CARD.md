# Model card — Qwen3.5-0.8B on Ascend (scientific-idea app)

## Models

| model | path | SHA256 (`model.safetensors`) | purpose |
|---|---|---|---|
| base Qwen3.5-0.8B | `models/Qwen3.5-0.8B` | `04b1c301...fe4696` | rewrite / anchor / Chinese translation |
| **app-idea SFT (final app model)** | `save_path_app_idea/hf_export` | `6f77d663...e70d7` | `IDEA / PROPOSAL / CITE` generation |
| COCO caption SFT | `save_path_coco_caption/hf_export` | `2ab22199...b59ac7fd` | COCO caption replay (multimodal) |

The 2.1 GB SFT exports are AtomGit release assets, fetched by
`scripts/fetch_assets.sh`; the base is git LFS. Full hashes and sizes:
`reports/final/ARTIFACTS.md`. The app model's release tarball
`qwen3.5-0.8b-app-idea.tar.gz` has SHA256 `698bb241...bd565fa`.

## Architecture

- Qwen3.5-0.8B: 24 text layers = 18 GatedDeltaNet linear attention + 6 full
  attention (indices 3/7/11/15/19/23); hidden 1024; 8 Q / 2 KV heads, head_dim
  256; GDN 16 K + 16 V heads, dk = dv = 128, conv kernel 4; intermediate 3584;
  vocab 248,320; tied embeddings; one MTP layer (`mtp.*` tensors, unused by the
  app model because the SFT export does not carry them).
- On this stack the GDN path is Triton (chunk prefill + fused-recurrent decode),
  full attention is `sdpa`, RMSNorm/RoPE use the CANN aclnn fused ops. See
  `docs/ENVIRONMENT.md`.

## Training

- Base: Qwen3.5-0.8B.
- App-idea SFT (the shipped model): 1,490 bilingual app-format samples built
  from 597 paper groups with the exact application prompts, mixed 3× with 6,257
  structured/public samples = **10,727 samples**; 2,640 iterations, lr 6e-6
  cosine, warmup 0.05, mbs 4 / gbs 8 / dp 2, seed 42, bf16, FSDP2, 2 × 910.
  Final iteration loss **0.901**. Config:
  `scenario/agentic/finetune_app_idea.yaml`.
- COCO caption SFT: 9,000 captions / 1,799 images, 1,125 iterations, final loss
  1.716. Config: `examples/qwen3_5/qwen3_5_0.8B_coco_caption_sft.yaml`.
- The 100-iteration reference run (`examples/qwen3_5/qwen3_5_0.8B_precision_100iter.yaml`)
  is a precision validation against the official log, not the shipped model.
- Data builders: `scenario/agentic/build_app_idea_data.py`,
  `scenario/agentic/build_app_mix.py`; details in
  `reports/experiments/APP_IDEA_SFT.md`.

## Intended use

Offline, citation-bound extraction and structuring of scientific abstracts:
literature notes → gap report → candidate ideas → mechanical critique, with a
learned re-ranker that only reorders candidates. Suitable for a local/private
lab or research group that cannot send data to a cloud API.

## Out of scope

- Autonomous scientific discovery or claims of novelty.
- Clinical decision support, diagnosis, or any high-stakes medical use.
- Long-document multi-hop reasoning (262k NIAH is a single-needle test only).
- Unattended operation: a human must review every proposal.

## Evaluation

| benchmark | base | app-idea SFT |
|---|---|---|
| Agentic survey ref-F1 (25 groups) | 0.269 | **0.491** |
| Agentic critic verdict match | 0.792 | **0.833** |
| SciTLDR ROUGE-L (618) | 0.1936 | **0.2137** |
| QASPER ROUGE-L (661) | 0.0403 | **0.1311** |
| arXiv proposals ROUGE-L (190) | 0.1304 | **0.1408** |
| OpenReview ROUGE-L (95) | 0.1218 | **0.1507** |
| COCO caption BLEU-4 / ROUGE-L / CIDEr | .1277 / .4090 | **.2037 / .4485 / .5724** |

Reference labels, not human gold; see `reports/PRECISION_REPORT.md` and
`reports/final/COCO_EVAL.md`. COCO is a multimodal replay, not a
scientific-reasoning benchmark.

## Limitations

0.8B cannot reliably generate novel ideas; the pipeline labels idea novelty
`low` and the critic is mechanical. All benchmark references are dataset
references. The model inherits base-model biases and may still hallucinate;
the citation/overclaim validators reduce but do not eliminate this. On the
local 20-question same-papers A/B the learned verifier is at parity with the
base (8–7–4), so the reason for adopting the SFT model is reliability
(58 vs 55 proposals at one bad verbatim span each, 0 empty runs) and retained
capability, not pairwise quality superiority.

## License

Qwen3.5-0.8B is Apache-2.0; the SFT exports are distributed under the same
terms. Code license: MIT (original) / Apache-2.0 (upstream files) / PolyForm
(UI); see `THIRD_PARTY_NOTICES.md`.
