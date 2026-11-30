# 不可思议sciforge · Qwen3.5-0.8B on Ascend 910

**2026 C4-AI 昇腾赛道 · 最终版报告**  
代码：`main` · 权重：AtomGit Release 附件（SHA256 校验） · 演示：`demo/bukesiyi-sciforge-demo.mp4`（2:25，1920×1080）

## 摘要

本项目在 2×Ascend 910 上完成 Qwen3.5-0.8B 的迁移、算子优化、部署与后训练，
并把它做成一个真实可用的科研创意台：中文问题先由基座模型改写为英文 arXiv
查询，实时检索论文；确定性引擎抽取逐字证据、缺口与限制×机制匹配；应用格式
后训练的 **app-idea SFT** 写 1–3 条 `IDEA / PROPOSAL / CITE`；机械 critic 与
本地 0.8B verifier 做校验/重排；人做最终选择。所有数字来自仓库内 raw JSON，
无 mock 检索、无预制 DOI、无模板提案。

## 1. 最终系统

```text
base Qwen3.5-0.8B  :18120 / npu:0   中文→英文改写、问题锚定、中文译述
app-idea SFT       :18130 / npu:1   IDEA / PROPOSAL / CITE
确定性引擎                          证据、缺口、匹配、critic
verifier           npu:1            冻结 0.8B 编码器 + verifier.pt，只重排
UI                 :18121           结果 / 提案 / 产物
```

启动：`bash frontend/bukesiyi-sciforge/start.sh`。模型离线或校验失败时直接失败，
不用确定性提案回填。

## 2. 迁移与算子

自动迁移 Skill `qwen35-ascend-migrate` v1.1（最终模型、无其他 NPU 进程）：

| 项目 | 结果 |
|---|---|
| NPU 冷加载 | **228.07 s**（含 Triton 一次性编译） |
| smoke | **0.11 s**，输出 `ready` |
| HF logits 对齐 | cosine **0.999797**，rel_l2 **1.32%**，top-1 **93.5%** |
| 算子测试 | **5 passed** |
| HTTP c1/c4/c8 | **33.89 / 124.29 / 241.32 tok/s** |
| 报告 | 权重 SHA256、git commit、每步命令/耗时、server 已停止 |

算子（5 次中位数）：GDN Triton **10.56x**（16.60→1.57 ms，rel_l2 4.99e-4）、
RoPE 3.98x、RMSNorm 2.67x、SiLU 1.11x、FlashAttention 1.09x；`causal_conv1d`
0.92x 更慢，仅保留 correctness。

服务：base c8 **166.2 tok/s**（bf16）；250k prefill **14.84 s / 47.3 GB**；
262k NIAH **4/4**；MTP batch-1 **44.48 tok/s / TPOT 19.1 ms / 1.42x**，64/64
token 等价。最终模型部署按并发扩展性标定（`reports/experiments/conc_ab.json`，1/2/4/8/16 全档、4 会话交替顺序）：8 路并发聚合吞吐 237.72 tok/s（上限 8）/ 240.55 tok/s（上限 16），两档在 c1–c8 无可测差别；16 路上限 16 为 424.48 tok/s、上限 8 为 241.49 tok/s（转为排队）。run-003 那次单会话报的「上限 8 高 12.19 tok/s（+5.1%）」已作废 —— 交替顺序重测后符号反转。

## 3. 后训练

- 597 个论文组；用**应用真实 prompt 格式**生成
  **1,490 条**中英双语样本（abstracts→提案、两段 span→3 句提案）。
- 每条校验：两个不同论文引用、最小长度、无摘要外数字、无 overclaim、无重复。
- 训练 mix：6,257 条结构化/公开数据 + 3×1,490 应用样本 = **10,727 条**；
  2×910，bf16，**2,640 iter**，最终 iter loss **0.901**。
- 权重：`save_path_app_idea/hf_export`，model.safetensors SHA256
  `6f77d663...e70d7`；release tarball SHA256 `698bb241...bd565fa`。

## 4. 同论文 A/B（20 道新问题）

检索一次、确定性 workspace 一次，复制后只换提案模型；159 篇唯一论文，
**0/159** 与训练集论文标题重合。

| 指标 | base | app-idea SFT |
|---|---:|---:|
| critic PASS（Triton 路径） | 19/20 | **19/20** |
| 提案数 | 51 | **57** |
| 坏逐字 span | 2 | **0** |
| 空跑 | 1 | **0** |
| 唯一标题 | 51/51 | 57/57 |
| 本地 0.8B verifier top-1 | 7 胜 | 8 胜 / 4 平 |

本地盲评基本持平（8–7–4）；采用理由是**可靠性 + 保留能力**，不宣称 pairwise
质量碾压。base 的两次失败分别是伪造 span 和 0 提案。

## 5. 保留能力（完整 held-out）

| benchmark | n | base ROUGE-L / F1 | app-idea SFT |
|---|---:|---|---|
| SciTLDR | 618 | .1936 / .2931 | **.2137 / .2919** |
| QASPER | 661 | .0403 / .0497 | **.1311 / .1557** |
| arXiv proposals | 190 | .1304 / .3263 | **.1408 / .3516** |
| OpenReview | 95 | .1218 / .2019 | **.1507 / .2510** |

中文结构化 25 组 held-out：survey ref-F1 **.269 → .491**，critic verdict
**.792 → .833**，quote .98，gaps/ideas schema/citation 1.0。

## 6. 应用与双语

- 随机 20 题（10 中/10 英）全部执行：**20/20 ok**、54 提案、54/54 唯一标题、
  **108/108** 逐字证据、**20/20** critic PASS、25 条受控中文译述。
- 中文问题检索英文证据时：英文提案是唯一 grounded 文本；中文译述单独折叠，
  必须为中文、数字与 `[P#]` 引用与英文提案完全一致，否则不显示。
- 每条提案带两段逐字 span 和 DOI；UI 可下载 22 个原始产物（IDEA_DAG、
  FINAL_PROPOSAL、CRITIC_AUDIT、证据表、检索记录等）。
- 演示视频：`demo/bukesiyi-sciforge-demo.mp4`，2:25，1920×1080，真实 UI 录制。

## 7. 复现

```bash
git clone https://gitcode.com/GewisLab/bukesiyi-sciforge.git
cd qwen3_5_0.8B_ascend
git lfs install && git lfs pull
bash scripts/bootstrap.sh          # base LFS + app-idea SFT release asset
bash frontend/bukesiyi-sciforge/start.sh
```

迁移/评测：

```bash
python3 .agents/skills/qwen35-ascend-migrate/scripts/migrate.py \
  --model-path save_path_app_idea/hf_export --device npu:0 \
  --out reports/migration/run-003
python3 scripts/eval/ab_idea_models.py \
  --queries tests/fixtures/random_queries_seed44.json \
  --out reports/experiments/appidea_ab_seed44_eager.json
python3 scripts/eval/verify_ab_runs.py \
  --work reports/ab_idea_runs --out reports/experiments/appidea_ab_seed44_verifier.json
```

## 8. 边界

- 0.8B 是“有依据的提案撰写器”，不是自主科学家；novelty 仍需人工复核。
- 本地 verifier 与 base 基本持平（8–7–4）；可靠性/保留能力才是采用依据。
- 中文译述是模型翻译，不是证据；英文原文与 DOI 才参与 critic 校验。
- MTP 仅 batch-1 greedy；无 paged KV / chunked prefill / TP；长上下文 NIAH
  是单 needle 合成测试。
- COCO 是多模态回放，不是科学推理 benchmark。

## 9. 交付清单

- 代码与文档：`main`
- 最终权重：`qwen3.5-0.8b-app-idea.tar.gz`（release 附件，SHA256 校验）
- 视频：`demo/bukesiyi-sciforge-demo.mp4`
- PPT：`docs/ppt/bukesiyi-sciforge_C4AI_2026.pptx`
- 报告：`reports/FINAL_REPORT_2026.pdf`
- 关键 raw JSON：`reports/final/<dataset>_<split>_<model>.json`、`reports/experiments/appidea_ab_seed44_*.json`、
  `reports/migration/run-003/`、`reports/deployment/run-003/`