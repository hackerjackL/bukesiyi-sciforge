# Ascend deployment — app-idea SFT on npu:0

Status: **stopped** (`DEPLOYMENT.json` records `stopped_at`; the persistent
server was shut down after the run). Restart with
`.agents/skills/qwen35-ascend-migrate/scripts/deploy.py --status`.

- model: `save_path_app_idea/hf_export` (SHA256 `6f77d663...e70d7`)
- device / dtype: npu:0 / bf16
- GDN: Triton (chunk prefill + fused-recurrent decode); attention: `sdpa`
- MTP: off (this export carries no `mtp.*` weights)

## Concurrency-cap selection

`deploy.py --tune` started one ephemeral server per candidate, measured real
HTTP c1/c8 aggregate throughput on the same 27-token prompt, kept the best, then
started the persistent server with it. The only difference between candidates
is the scheduler's maximum concurrent batch size:

| candidate | max batch | c1 tok/s | c8 tok/s | selected |
|---|---|---:|---:|---|
| **batch-8 cap** | 8 | **35.75** | **249.22** | **yes** |
| batch-16 cap | 16 | 34.84 | 237.03 | no |
| batch-8 + MTP | 8 | — | — | not offered (no `mtp.*` in the export) |

> **Retired single-session result — do not cite.** One pass, no alternation of
> start order; the c8 ordering did not survive re-measurement. The current
> cap-selection claim is in `reports/experiments/conc_ab.json`. This file is
> kept only as provenance of what the tuning round recorded.

Load time is cache-dependent, not config-dependent: 222.06 s / 136.02 s in the
tuning round (cold Triton JIT) vs 46.01 s for the warm persistent start — the
same cap-8 config, 4.8× apart purely on cache warmth.

Raw: `reports/deployment/run-003/DEPLOYMENT.json` (retired) ·
`reports/experiments/conc_ab.json` (current).
