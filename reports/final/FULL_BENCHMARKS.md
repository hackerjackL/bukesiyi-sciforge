# Full held-out public benchmarks — final app-idea SFT

Model: `save_path_app_idea/hf_export` (final app model).
Base: `models/Qwen3.5-0.8B`.
Decoding: greedy, `server.py` with KV cache + batch 8; 8 concurrent clients.
Slices: SciTLDR test 618, QASPER validation 661, held-out arXiv proposals 190,
held-out OpenReview 95. None of these evaluation rows is in the training mix.

| dataset | n | metric | base | app-idea SFT | Δ |
|---|---:|---|---:|---:|---:|
| SciTLDR test | 618 | ROUGE-L | 0.1936 | **0.2137** | +10.4% |
| SciTLDR test | 618 | token-F1 | **0.2931** | 0.2919 | -0.4% |
| QASPER val | 661 | ROUGE-L | 0.0403 | **0.1311** | +225% |
| QASPER val | 661 | token-F1 | 0.0497 | **0.1557** | +213% |
| arXiv proposals | 190 | ROUGE-L | 0.1304 | **0.1408** | +8.0% |
| arXiv proposals | 190 | token-F1 | 0.3263 | **0.3516** | +7.8% |
| OpenReview | 95 | ROUGE-L | 0.1218 | **0.1507** | +23.7% |
| OpenReview | 95 | token-F1 | 0.2019 | **0.2510** | +24.3% |

Raw: `scitldr_test618_base.json` / `scitldr_test618_appidea.json`,
`qasper_val661_base.json` / `qasper_val661_appidea.json`,
`proposals_190_base.json` / `proposals_190_appidea.json`,
`openreview_95_base.json` / `openreview_95_appidea.json`.

The app-idea SFT improves ROUGE-L on all four held-out sets; SciTLDR token-F1 is
essentially flat (-0.4%). QASPER moves from near-zero abstractive overlap to a
usable extractive score.
