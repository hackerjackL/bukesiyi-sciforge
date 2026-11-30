# 精度分析报告（精度对齐）

**作品名称**：SciForge-OSS —— Qwen3.5-0.8B 昇腾 NPU 全栈适配与科学 Agent 后训练  
**团队**：不可思议（天津商业大学）  
**版本**：2026-10-23 final  
**文档密级**：参赛提交 / 公开  
**结论**：算子级 rel_l2 4.99e-4；100-iter loss 1.925482 → 1.448867，与官方样例 1.924621 → 1.448866 对齐；端到端 HF logits cosine 0.99975（SFT 0.999767）；cache/batch/MTP 全部 token-for-token 等价；长上下文 262k needle retrieval 4/4 命中。

> 本报告只使用本仓库可直接复现的数字。原始 JSON/日志在 `reports/final/`，每条结论的命令见第 11 节。

## 1. 对齐方法与基线

采用四层对齐链，避免“只测一个算子就宣称端到端正确”：

1. **算子级**：Triton/eager 与 CPU 参考逐元素对照（`tests/test_npu_operators.py`）。
2. **训练级**：官方 100-iter COCO/LLaVA 配置重跑，逐 iter 对照官方参考 loss（`precision_100iter_final.log`）。
3. **推理级**：no-cache vs KV-cache、单条 vs 批量 prefill、单条 vs 批量 decode、MTP vs 普通 decode，全部 greedy token 对照（`test_server_cache.py`、`test_server_mtp.py`）。
4. **模型级**：同一 checkpoint 分别用本仓 MindSpeed-MM 实现与上游 transformers 实现做一次前向，比较 logits（`align_hf_logits.py`）。

基线选择：CPU/FP32 参考用于算子；官方 `triton精度日志.txt` 用于 100-iter；上游 transformers 5.13.1 用于 logits。**没有**把“自己的另一个实现”当唯一基线。

## 2. 环境

| 组件 | 版本 |
|---|---|
| 硬件 | Atlas 910 ×2，64 GB HBM/卡；`npu-smi` 26.1.1 |
| OS | openEuler 24.03 (LTS-SP3), aarch64 |
| CANN | 9.1.0-beta.3 (`/usr/local/Ascend/cann-9.1.0-beta.3`) |
| Python | 3.12.13 |
| torch / torch_npu | 2.7.1+cpu / 2.7.1.post10 |
| transformers | 5.13.1 |
| triton / triton-ascend | 3.2.0 / 3.2.1（triton 由 triton-ascend 提供） |
| MindSpeed-MM | 26.1.0（本仓 `mindspeed_mm`） |
| MindSpeed / Megatron | 0.12.1 / 0.12.1（`/opt/MindSpeed-26.1`、`/opt/Megatron-LM`） |
| 全注意力实现 | `sdpa`（CANN beta 上 `aclnnFlashAttentionVarLenScore` 报 161001） |

## 3. 算子级精度

命令：`python3 -m pytest tests/test_npu_operators.py -q`（5 passed，严格 assert，无 false pass）。

| 算子 | shape | 指标 | 结论 |
|---|---|---|---|
| RMSNorm（`npu_rms_norm`） | (1,128,1024) | max_abs 0.0, cos 1.0 | 通过 |
| RoPE（`npu_rotary_mul`） | B=1,H=8,S=128,D=64 | max_abs 0.0, cos 1.0 | 通过 |
| SiLU·up（NPU `F.silu` dispatch） | (4,3584) | max_abs 0.0, cos 1.000001 | 通过 |
| FlashAttention（显式 causal mask） | B=1,N=8,S=64,D=64, bf16 | max_abs 0.010071, cos 1.0 | 通过 |
| Linear Attention（Delta Rule） | B=1,H=4,T=32,K=V=64 | max_abs ≤ 5e-2, cos ≥ 0.999 | 通过 |
| GDN Triton vs eager | B=1,T=64,H=2,dk=dv=32, fp16 | max_abs 1.22e-4, **rel_l2 4.99e-4** | 通过 |

**关于 FlashAttention**：CANN 9.1.0-beta.3 的 `npu_fusion_attention` 在 `sparse_mode=3` / `pre_tockens` 下实际退化为非 causal（cos 0.518）。本仓库改为显式上三角 mask + `sparse_mode=0`，cos 恢复 1.0；这不是 CPU fallback，仍是单次 NPU 融合算子调用。旧测试用 `rtol=1.0` 让 0.518 的结果“通过”，该 false pass 已删除。

## 4. 官方 100-iter 训练精度

最终环境重跑（`transformers 5.13.1`，2 卡，dp2/GBS 8/mbs 4/bf16/seed 42/lr 1e-5 cosine/chunk loss 1024/4096/activation offload）：

| 指标 | 本仓重跑 | 官方参考 | 偏差 |
|---|---|---|---|
| loss, iter 1 | **1.925482** | 1.924621 | +0.000861 |
| loss, iter 100 | **1.448867** | 1.448866 | +0.000001 |
| mean loss (100) | 1.3772 | — | — |
| grad norm, iter 1 → 100 | 137.034 → 12.294 | 134.266 → 10.077 | 同量级 |
| NaN / Inf | 无 | 无 | — |
| step time, steady (去前 10) | mean 884.4 ms / median **735.5 ms** / min 628.5 ms | — | 本机 |
| first iteration | 8.342 s | 119.4 s | 冷启动/图编译差异 |

原始日志：`precision_100iter_final.log`；机读汇总：`precision_100iter_final.json`。  
说明：2026-09-16 的旧日志使用 `transformers 5.17.0`，不作为当前环境证据；本报告使用 2026-10-23 重跑结果。

## 5. 推理一致性

| 检查 | 结果 | 证据 |
|---|---|---|
| no-cache vs KV-cache，greedy 32 token | **32/32 token 完全一致** | `cache_equivalence.json` |
| 混合长度批量 prefill（20/45 token） | 2/2 行 argmax 一致 | 同上 |
| 批量 decode vs 单条 decode | 2 条 × 17 token 完全一致 | 同上 |
| MTP vs 普通 decode，greedy 64 token | **64/64 token 完全一致** | `mtp_equivalence.json` |
| MTP 注入异常后回滚 | 回滚后 8 token 与 baseline 一致 | 同上 |
| 端到端 HF logits（base, 31 token, bf16） | **cos 0.999749**, rel_l2 1.314%, top-1 96.77%, top-5 97.42% | `hf_alignment.json` |
| 端到端 HF logits（final app-idea SFT） | **cos 0.999797**, rel_l2 1.227%, top-1 96.77% | `reports/migration/run-003/hf_alignment.json` |

HF logits 偏差说明：本仓 GDN 与上游 transformers 的 torch fallback 是两套独立实现，bf16 下 1.3% rel_l2、93.5% top-1 属预期；算子级 rel_l2 仍是 4.99e-4。该结果**不**宣称 bitwise 一致。

## 5b. 决策模型（learned verifier）

在冻结的 Qwen3.5-0.8B base 编码器上训练一个小型 verifier head（1024-d hidden + 12 个证据特征 → 256 → 64 → 5），对 SciForge 的 12 个候选做 grounded/novelty/feasibility/testability/overall 打分。训练/评测按 paper group 切分：597 组训练、25 组 held-out。

| 指标（25 组，170 候选） | learned verifier | 确定性基线 |
|---|---|---|
| pairwise accuracy | **0.852**（357 对） | 0.669 |
| top-1（tie-aware） | **0.60** | 0.40 |
| top-3 recall | **0.92** | 0.72 |
| Spearman（overall） | **0.653** | — |

说明：参考分数是 proxy，不是人工 gold；verifier 只重排已有候选，不生成新 idea。原始数据：`data/verifier/`、`reports/experiments/verifier_heldout_metrics.json`；方法：`reports/experiments/VERIFIER.md`。

![Verifier held-out quality](reports/figures/verifier.png)

## 6. 后训练精度（SFT，最终模型）

### 6.1 Agentic 25 组（reference labels，非人工 gold）

| 指标 | base | app-idea SFT |
|---|---|---|
| survey JSON/schema | 1.00 | 1.00 |
| survey citation valid | 0.96 | **1.00** |
| survey evidence quote verbatim | 0.979 | **0.98** |
| survey reference token-F1 | 0.269 | **0.491** |
| gaps/ideas JSON/schema/citation | 1.00 | 1.00 |
| critic verdict match | 0.792 | **0.833** |

n=25；结论写“方向性提升”，不声称统计显著。

### 6.2 公开科学 benchmark（held-out）

| 数据集 | n | 指标 | base | app-idea SFT |
|---|---|---|---|---|
| SciTLDR test | 618 | ROUGE-L / token-F1 | 0.1936 / **0.2931** | **0.2137** / 0.2919 |
| QASPER val (answerable) | 661 | ROUGE-L / token-F1 | 0.0403 / 0.0497 | **0.1311 / 0.1557** |
| arXiv proposals (1200+) | 190 | ROUGE-L / token-F1 | 0.1304 / 0.3263 | **0.1408 / 0.3516** |
| OpenReview held-out | 95 | ROUGE-L / token-F1 | 0.1218 / 0.2019 | **0.1507 / 0.2510** |

评测切片已冻结在 `data/eval/*.json`（3.1 MB），不依赖仓库外数据；逐行 ref 与 `reports/final` 原始结果一致。

### 6.3 COCO 多模态

| 模型 | BLEU-4 | ROUGE-L | CIDEr |
|---|---|---|---|---|
| base | 0.1277 | 0.4066 | 0.4090 |
| **caption SFT（发布）** | **0.2037** | **0.4485** | **0.5724** |

COCO 是官方附件 4 的数据，不是公开通知定义的评分指标；以上是官方格式（pycocoevalcap，200 图 × 5 参考）的补充评测。

## 7. 长上下文质量（不是只看容量）

`needle-in-a-haystack`，needle 在 50% 深度，greedy：

| 请求 token | 实际 token | 命中 | 耗时 |
|---|---|---|---|
| 8,192 | 8,165 | ✅ | 2.69 s |
| 32,768 | 32,742 | ✅ | 10.17 s |
| 131,072 | 131,048 | ✅ | 43.74 s |
| 262,144 | 262,103 | ✅ | 100.02 s |

4/4 命中。这证明 262k 不只是“能 prefill”，在单 needle 检索上可用；多 needle、不同深度、真实长文仍需后续评测。证据：`niah.json`。

## 8. 精度限制与偏差声明

- 全注意力使用 `sdpa`，不是官方 `flash_attention_2`；CANN beta 的 varlen tiling 161001 未解决。GDN/conv1d 仍为 Triton。
- FlashAttention 的 causal 路径改用显式 mask；在更长序列上 mask 内存为 O(S²) bool，本报告只验证 S=64 的算子正确性，不把它用于 262k 服务路径。
- Agentic/公开 benchmark 的参考是生成参考或数据集参考，不是人工 gold；survey F1 是 alignment proxy。
- OpenReview 子集无明确再分发许可；训练数据按 research use 提供，详见 `data/COCO/README.md` 与 `THIRD_PARTY_NOTICES.md`。
- 262k NIAH 是单 needle、合成文本；真实长文的多跳/多 needle 未测。
- bf16 端到端 logits 不是 bitwise 一致；不要把 0.99975 cosine 写成“完全一致”。

## 9. 复现命令（最小集）

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
pip install -r requirements.txt && pip install -e .

# 1) operator correctness (strict asserts)
python3 -m pytest tests/test_npu_operators.py -q

# 2) operator precision + speed
python3 tests/triton/gdn_eager_vs_triton.py
python3 tests/triton/gdn_bench.py --repeats 5
python3 tests/triton/fused_operator_tuning.py
bash scripts/run_gdn_sweep.sh

# 3) 100-iter official precision (2 chips)
torchrun --nproc_per_node 2 mindspeed_mm/fsdp/train/trainer.py \
  examples/qwen3_5/qwen3_5_0.8B_precision_100iter.yaml

# 4) inference equivalence (1 chip)
python3 tests/test_server_cache.py
python3 tests/test_server_mtp.py

# 5) end-to-end HF logits
python3 evaluation/final/align_hf_logits.py

# 6) long-context needle
python3 server.py --port 18130 --device npu:0 --max-batch-size 1 \
  --max-model-len 262144 --max-prefill-tokens 65536 &
python3 evaluation/final/bench_niah.py --api-base http://127.0.0.1:18130/v1
```

## 10. 证据索引

| 结论 | 原始文件 |
|---|---|
| 算子正确性 | `python3 -m pytest tests/test_npu_operators.py -q`（5 项，无 JSON 产物） |
| GDN 精度 | `reports/final/gdn_precision.json` |
| GDN/conv1d 速度 | `reports/final/gdn_bench.json` |
| 融合算子调优 | `reports/final/fused_operator_tuning.json` |
| GDN chunk/BV sweep | `reports/final/gdn_sweep.json` |
| 100-iter | `precision_100iter_final.log` / `.json` |
| cache/batch | `cache_equivalence.json` |
| MTP | `mtp_equivalence.json` |
| HF logits | `hf_alignment.json` |
| 长上下文质量 | `niah.json` |
| Agentic/公开/COCO | `reports/final/<dataset>_<split>_<model>.json`、`agentic25_*.json`、`coco_official_*.json` |
| 冻结评测切片 | `data/eval/MANIFEST.json` |
