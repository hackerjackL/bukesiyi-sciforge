# Ascend NPU migration report

- status: **ok**
- model: `/workspace/qwen3_5_0.8B_ascend/save_path_app_idea/hf_export`
- device: `npu:0`
- generated: 2026-11-06T18:59:17+00:00
- duration: 354.68 s

| Step | Status | Time | Detail |
|------|--------|------|--------|
| environment_and_model | ok | 9.61 s | qwen3_5 · 2.21 GB · sha 6f77d663887c |
| migration_manifest | ok | 0.0 s |  |
| npu_server_start | ok | 228.07 s | port 36131 · model qwen3.5-0.8b |
| npu_inference_smoke | ok | 0.11 s | latency 0.11 s · output 'ready' |
| hf_logits_alignment | ok | 99.34 s | cos 0.9997972846031189 · rel_l2 0.013174762018024921 · top1 0.9354838728904724 |
| operator_tests | ok | 9.94 s | 5 passed in 6.26s |
| http_benchmark | ok | — s | c1=33.89 tok/s · c4=124.29 tok/s · c8=241.32 tok/s |
