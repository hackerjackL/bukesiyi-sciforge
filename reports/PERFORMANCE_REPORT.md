# 性能测试报告

**作品名称**：SciForge-OSS —— Qwen3.5-0.8B 昇腾 NPU 全栈适配与科学 Agent 后训练  
**团队**：不可思议（天津商业大学）  
**版本**：2026-10-23 final  
**文档密级**：参赛提交 / 公开  
**测试硬件**：Atlas 910 ×2（训练/HCCL）；推理、长上下文、MTP 均单卡  
**结论**：GDN 融合 kernel 中位 **10.56x**；统一 KV cache + 批量调度 + bf16 服务使单卡 HTTP 聚合达到 **166.2 tok/s（短 prompt c8）**；250k prefill **14.84 s / 47.3 GB（bf16）**，262k needle retrieval 4/4 命中；MTP batch-1 **1.42x**。历史 fp32 对照为 116.4 tok/s / 83.25 s / 54.8 GB。

> 每条优化都有原始 JSON/日志；单次点值受共享主机噪声影响，本报告优先给中位数与范围，不把一次最好值写成稳定结论。

## 1. 性能优化汇总

| 优化点摘要 | 性能收益（定量/定性） |
|---|---|
| **优化点1：GDN chunk 融合 kernel**（Triton-Ascend，chunk/BV sweep，**prefill**） | eager 16.60 ms → Triton **1.57 ms**，5 次中位 **10.56x**；跨会话 9.8–11.5x；rel_l2 4.99e-4。chunk=16/32 比默认 64 再快 ~10%（1.43 vs 1.60 ms） |
| **优化点2：causal_conv1d 官方 kernel 修复** | 修复前 D=1024/2048 断言失败、只能回退 eager；修复后可运行、逐元素参考 diff=0。速度 0.158 → 0.173 ms（**0.92x，Triton 更慢**），只计正确性/可运行性，不计加速 |
| **优化点3：FlashAttention causal 修复** | CANN beta 的 `sparse_mode=3` 实际非 causal（cos 0.518）；改显式 mask 后 cos **1.0**、max_abs 0.010（bf16）；单算子 0.059 vs SDPA 0.065 ms（1.09x） |
| **优化点4：RoPE 融合** | `npu_rotary_mul` 0.0232 ms vs cat/mul 0.0922 ms，**3.98x**，max_abs 0.0 |
| **优化点5：RMSNorm 融合** | `npu_rms_norm` 0.031 ms vs eager 0.083 ms，**2.67x**，max_abs 0.0 |
| **优化点6：KV cache + 批量调度 + bf16** | batch1 进程内 4.13 → **26.14 tok/s**（6.3x，eager-GDN 期测量，见 §7 注）；bf16 HTTP 短 prompt c1/c8 **22.4 / 166.2 tok/s**；迁移 run-003 Triton 路径 c1/c4/c8 **33.89/124.29/241.32**；历史 fp32 c1/4/8 为 16.2/60.5/116.4；no-cache/cache 等价见 `SERVING_BF16.md` 与 `cache_equivalence.json` |
| **优化点7：250k 长上下文 + 质量验证** | 250,216 token prefill **14.84 s**（16,860 tok/s），运行后 **47.3 GB**（bf16）；262k needle 4/4 命中；历史 fp32 83.25 s / 54.8 GB |
| **优化点8：GDN fused-recurrent kernel（Triton，**decode**） | 新增 `mindspeed_mm/fsdp/ops/gdn/triton/fused_recurrent_gated_delta_rule.py`：GDN 状态常驻 local buffer，替掉 eager 的 5 次 `transpose().contiguous().float()` + Python 循环。1 token **0.633 → 0.110 ms（5.78x）**、2 token 9.38x、4 token 12.78x；与 eager 参考 out cos 0.99999、max_abs 1.95e-3 | `reports/final/fused_recurrent_bench.json` |
| **优化点9：MTP 投机解码（server.py，默认关闭）** | 862-token prompt：31.30 → 44.48 tok/s（**1.42x**；历史 fp32 为 1.34–1.46x），TPOT 28.5 → 19.1 ms，接受率 84.1%；64/64 等价 |
| **优化点10：FSDP 扫描** | 30-iter controlled sweep: forward prefetch 2 gives **912 ms** steady median vs 984 ms base (~7%), same loss trajectory | `reports/experiments/PERF_TUNING.md` |
| **优化点10b：并发扩展性标定** | same model/prompt, only `max_batch_size` differs, c1/c2/c4/c8/c16 all measured over 4 alternating sessions x 5 repeats: c1-c8 no measurable difference (c8 237.72 vs 240.55, session stdev 17.89); c16 cap 16 **424.48** vs cap 8 241.49 tok/s (cap 8 queues, per-request 29.71 -> 15.10) | `reports/experiments/conc_ab.json` |

## 2. 测量方法

- 同一台机器、同一 NPU、串行执行；每个配置 warmup 10 次、计时 50 次，重复 5 轮取中位。
- 算子：`tests/triton/gdn_bench.py --repeats 5`、`tests/triton/fused_operator_tuning.py`、`bash scripts/run_gdn_sweep.sh`。
- 服务：`server.py`，bf16，`sdpa`，**Triton GDN**（prefill 走 chunk kernel，decode 走 fused-recurrent kernel）；HTTP 使用 29-token prompt、64 new token、greedy。
- 长上下文：`bench_long_context.py` / `bench_long_batch.py`，batch 1；262k NIAH 单独验证质量。
- 共享主机存在 5–15% 噪声；因此 GDN 报中位 + 范围，MTP 报 1.42x，单次最好值不作为结论。
- **不宣称**：65 tok/s 单流；11x 端到端训练加速；Triton 路径与 HF 参考 bitwise 一致（bf16 cosine 0.999797、top-1 93.5%、top-5 1.0）。

## 2b. 端到端训练 A/B（Triton vs eager）

同一台 2 卡机器、同一训练配置（6,586 条历史 mix，算子 A/B 时使用）、2k cutoff、mbs 4 / GBS 8，跑 60 iter：

| 配置 | 稳态 step 中位 | mean | loss 1→60 |
|---|---|---|---|
| Triton GDN/conv1d | **912.1 ms** | 1003.3 ms | 1.051554 → 1.266995 |
| eager GDN/conv1d | 4787.6 ms | 4963.7 ms | 1.051829 → 1.268857 |

**端到端 5.25x**（eager / Triton）。说明：eager 配置要求 `skip_gdn_recompute: false`，Triton 配置使用 skip recompute；因此这是“可运行的 eager 配方 vs Triton 配方”的端到端对比，不是纯 kernel 微基准。原始：`reports/experiments/training_gdn_triton_vs_eager.json`。

![End-to-end training A/B](reports/figures/training_ab.png)

## 3. 优化点1：GDN chunk 融合 kernel

Qwen3.5 语言模型 24 层中 18 层是 GatedDeltaNet 线性注意力。eager 路线把 q/k L2 norm、状态递推、输出投影拆成十余个算子；Triton 路线把整条 chunk 递推融合为单 kernel，并将 scale 融入 q。

| 实现 | 5 次中位 | 范围 | rel_l2 |
|---|---|---|---|
| eager `torch_chunk_gated_delta_rule` | 16.597 ms | 15.986–17.987 ms | — |
| Triton `chunk_gated_delta_rule` | **1.572 ms** | 1.533–1.611 ms | **4.99e-4** |

速度比：**10.56x**（本机 5 次中位）；跨会话 9.8–11.5x。原始：`reports/final/gdn_bench.json`、`gdn_precision.json`。

chunk/BV sweep（B=1,T=1024,H=16,dk=dv=128）：

| chunk | BV | MB | Triton ms |
|---|---|---|---|
| 16 | 128 | 1 | **1.430** |
| 32 | 128 | 1 | 1.632 |
| 64（默认） | 128 | 1 | 1.601 |
| 32 | 256 | 1 | 1.443 |
| 32 | 128 | 0 | 1.487 |

结论：chunk=16/32 比默认 64 快约 10%；最终 SFT 权重仍用默认 64 训练，本结果作为后续训练配置建议，不改写已训练的权重。原始：`reports/final/gdn_sweep.json`。

## 4. 优化点2：causal_conv1d 修复（正确性，不是加速）

官方 Triton kernel 在 `D_SUB > BD`（D=1024/2048 均命中）时用 `tl.reshape` 触发元素数断言。修复把 3D head-interleaved 写回改为 2D 连续直存，消除断言；用逐元素手算 `diff=0.0` 与 cross-correlation `rel_l2≈2e-4` 双向验证。

| 实现 | 中位 | 结论 |
|---|---|---|
| eager `F.conv1d` | 0.158 ms | 基线 |
| Triton（修复后） | 0.173 ms | **0.92x，更慢**；正确、可运行 |

**不把 conv1d 计为加速项**，旧 1.85x 不可复现。

## 5. 优化点3：FlashAttention causal 修复

CANN 9.1.0-beta.3 的 `npu_fusion_attention` 在 `sparse_mode=3` / `pre_tockens` 下输出与非 causal 参考 cos=1.0、与 causal 参考 cos=0.518。修复：显式 `torch.triu` bool mask + `sparse_mode=0`，仍是单次 NPU 融合调用，无 CPU fallback。

| 实现 | 中位 | 对 CPU causal 参考 |
|---|---|---|
| NPU fusion（显式 mask） | 0.0592 ms | cos 1.0, max_abs 0.0101 (bf16) |
| `F.scaled_dot_product_attention` | 0.0645 ms | 基线 |

单算子 1.09x；该修复的主要价值是**正确性**，不是吞吐。

## 6. 优化点4/5/6：RoPE、RMSNorm、SiLU

| 算子 | 融合 | eager | 加速 | 精度 |
|---|---|---|---|---|
| RoPE | `npu_rotary_mul` 0.0232 ms | cat/mul 0.0922 ms | **3.98x** | max_abs 0.0 |
| RMSNorm | `npu_rms_norm` 0.031 ms | tensor ops 0.083 ms | **2.67x** | max_abs 0.0 |
| SiLU·up | `F.silu` NPU dispatch 0.0745 ms | manual sigmoid 0.0826 ms | **1.11x** | max_abs 0.0 |

说明：`torch_npu.npu_silu` 在当前 CANN/torch_npu 上已废弃且 GE 编译路径报 `No module named 'tbe'`；`F.silu` 是官方支持的 NPU dispatch，代码中**没有** try/except 降级到 CPU。原始：`reports/final/fused_operator_tuning.json`。

## 7. 优化点6：KV cache + 批量调度

`server.py` 实现真实 prefill + incremental decode、左 padding 批量 prefill、批量 decode、连续准入、`/metrics`、运行时故障回退。

进程内（29-token prompt，64 new，greedy）：

| 配置 | TTFT | decode tok/s | e2e tok/s | HBM |
|---|---|---|---|---|
| no-cache b1 | 239 ms | 4.13 | 4.13 | 2.83 GB |
| cache b1 | 234 ms | **26.14** | 23.78 | 2.94 GB |
| cache b4 | 278 ms | 94.1 聚合 | 85.2 | 3.08 GB |
| cache b8 | 328 ms | 198.1 聚合 | 175.3 | 3.36 GB |

HTTP 并发：bf16 短 prompt c1 **22.4** / c8 **166.2** tok/s 聚合（base 模型，`reports/experiments/SERVING_BF16.md`）；迁移 run-003 在最终模型 + Triton 路径上 c1/c4/c8 = **33.89/124.29/241.32** tok/s。历史 fp32 c1/c4/c8 为 16.2/60.5/116.4。

> 注：上表进程内数字（4.13 → 26.14 tok/s）测量于 2026-10-22 的 **eager GDN** 路径（`reports/final/kv_cache_benchmark.json` 的 `gdn_impl: eager`），Triton 服务切换后未重测，因此它说明的是 KV cache 的收益量级，不是 Triton 路径的绝对值。

批量 decode 与单条 decode 17 token 完全一致；no-cache/cache 32/32 一致（fp32 严格测试，`tests/test_server_cache.py`；bf16 是数值模式，不宣称 bitwise 等价）。

## 8. 优化点7：长上下文与质量

| requested | actual | prefill | tok/s |
|---|---|---|---|
| 32,768 | 31,270 | 6.35 s | 4,926 |
| 65,536 | 62,539 | 14.90 s | 4,199 |
| 98,304 | 93,829 | 26.23 s | 3,577 |
| 131,072 | 125,098 | 35.90 s | 3,485 |
| 262,144 | 250,216 | **14.84 s** | **3,533** |

250k 运行后 HBM **47.3 GB / 65.5 GB**（bf16；历史 fp32 为 54.8 GB；**不是**采样峰值）。100k batch 2/4：45.85 / 90.33 s，约 39.8 GB（历史 fp32）。decode：128k TPOT 127.8 ms，250k 206.7 ms（历史 fp32）。bf16 的完整 prefill 曲线见 `reports/experiments/long_context_prefill_bf16.json`。

质量（NIAH，50% 深度）：8,165 / 32,742 / 131,048 / 262,103 token 全部命中，耗时 2.69 / 10.17 / 43.74 / 100.02 s。原始：`reports/final/niah.json`。

![Long-context prefill](reports/figures/long_context.png)

## 9. 优化点8：GDN fused-recurrent kernel（decode）

## 9b. 优化点9：MTP 投机解码

`server.py --mtp`，batch 1、greedy、1 draft token；使用 checkpoint 自带 MTP 头。

| 配置 | TTFT | TPOT | 聚合 tok/s |
|---|---|---|---|
| base | 461 ms | 38.4 ms | 23.91 |
| MTP | 468 ms | **25.2 ms** | **34.81** |
| 同机复测 base/MTP | — | 28.5 → 19.1 ms | 31.30 → 44.48 |

bf16 实测：**1.42x**；接受率 84.1%（862-token prompt）。tests 的 36-token prompt 接受率 24/39（61.5%），属不同 workload；64/64 token 等价。batch>1/采样自动回退；异常回滚并降级，不崩溃。

## 11. 训练侧端到端（100 iter）

| 指标 | 本机 |
|---|---|
| loss 1 → 100 | 1.925482 → 1.448867 |
| step time, first | 8.34 s |
| step time, steady mean / median / min | 884.4 / **735.5** / 628.5 ms |
| all 100 iter mean | 981.2 ms |
| 暴露 HCCL（profiling step 10） | ~2135 ms（通信仍是端到端瓶颈；摘要见 `reports/final/profile/`，其中 `communication.json` 与 `communication_matrix.json` 是 HCCL 通信明细） |

GPU 侧算子加速（GDN 10.56x）不等于端到端 11x；FSDP all-gather/reduce-scatter 是主要瓶颈。

## 11b. 训练/服务配置扫描

![HTTP concurrency scaling and cap selection](reports/figures/batch_scaling.png)

- FSDP：forward prefetch 2 将 30-iter 稳态中位从 984 ms 降到 **912 ms**（-7.3%），loss 轨迹一致（`reports/experiments/training_fsdp_sweep.json`）。
- HTTP 并发扩展（迁移 run-003，27-token prompt / 32 输出 token / greedy / bf16 / Triton GDN）：c1 **33.89**、c4 **124.29**、c8 **241.32** tok/s 聚合（`reports/migration/run-003/MIGRATION_REPORT.json` 的 `http_benchmark` 步）。
- 并发扩展性标定（同一模型同一 prompt，只改 `max_batch_size`，1/2/4/8/16 全档、4 会话交替顺序 × 5 次，`reports/experiments/conc_ab.json`）：c1 33.28/34.91、c2 66.03/65.78、c4 118.25/128.81、c8 237.72/240.55、c16 241.49/424.48 tok/s（上限 8 / 上限 16）。**c1–c8 两档无可测差别**，c8 差 −2.83 tok/s 而会话间 stdev 为 17.89；**c16 上限 16 大幅占优**，上限 8 转排队（单请求 29.71 → 15.10 tok/s）。第三候选（8 + MTP）因导出无 `mtp.*` 权重未参评。
- 扫描结果是配置建议；最终 SFT 权重按 prefetch=1、并发上限 8 训练/服务，不能把扫描结果写成已训练权重的性质。

## 12. 复现命令

```bash
python3 tests/triton/gdn_eager_vs_triton.py
python3 tests/triton/gdn_bench.py --repeats 5
python3 tests/triton/fused_operator_tuning.py
bash scripts/run_gdn_sweep.sh
python3 tests/test_server_cache.py
python3 tests/test_server_mtp.py
python3 evaluation/final/bench_long_context.py --tokens 32768 131072 262144
python3 evaluation/final/bench_niah.py --api-base http://127.0.0.1:18130/v1
```

原始证据：`reports/final/profile/`（op/api/communication/kernel 摘要）、`reports/final/gdn_bench.json`、`gdn_precision.json`、`gdn_sweep.json`、`fused_operator_tuning.json`、`kv_cache_benchmark.json`、`long_context_prefill_bf16.json`、`long_context_decode.json`、`long_batch.json`、`server_mtp.json`、`niah.json`。

## 13. 不宣称的内容

- 不宣称 11x 端到端训练加速；100-iter 仍是通信受限。
- 不宣称 Triton 路径与 HF bitwise 一致；bf16 下 top-1 93.5%，差异来自 WY 矩阵的 bf16 舍入。
- 不宣称 bf16 下 cache/no-cache bitwise 等价：bf16 + Triton 路径下 no-cache（chunk 内核）与 cache（fused-recurrent 内核）前 27/32 个 token 一致，第 28 个 token（index 27）在一个 top-2 logit margin = 0.0 的完全平手上分叉；fp32（eager 参考）是 32/32 逐 token 一致，MTP（同路径两边）是 64/64 一致。
- 不宣称零冷启动成本。推理切到本仓 Triton 内核后，**首次按 (batch size, prompt 长度) 组合
  JIT**：冷编译缓存下第一个 shape 约 100 s、其后每个新 shape 9–25 s。服务启动时已用基准
  prompt + batch 1..max_batch_size 完全预热，所以 run-003 的 228.1 s 加载里约 199 s 是这笔
  一次性成本（热缓存下降回 34.0 s），请求延迟不受影响；但**未见过的 prompt 长度**仍会在首次
  请求时支付一次性成本，这是 Triton 推理路径的已知限制，eager 路径没有。
- 不宣称单流 65 tok/s；65 量级只来自批量 HTTP。
- 不宣称 conv1d 有加速；它比 eager 慢，只修了正确性。
- 不宣称 262k 代表所有长文任务；NIAH 是单 needle 合成测试。
- MTP 仅支持 batch-1 greedy；批量/采样请求自动回退。