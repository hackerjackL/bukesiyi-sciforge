# 不可思议sciforge

> 所获得第九届（2026）"中国高校计算机大赛—人工智能创意赛"暨昇腾 AI 创新大赛 **全国总决赛三等奖** 获奖作品开源仓库。

| 项 | 内容 |
|---|---|
| **赛队名称** | 不可思议 |
| **作品名称** | 不可思议sciforge |
| **参赛赛道** | 2026 中国高校计算机大赛—人工智能创意赛 · 昇腾 AI 创新大赛（C4-AI Ascend） |
| **参赛学校** | 天津商业大学 |
| **获奖等级** | 第九届（2026）全国总决赛 **三等奖** |
| **代码仓库** | <https://gitcode.com/GewisLab/bukesiyi-sciforge> |
| **开发 / 归档仓** | <https://ai.gitcode.com/GewisLab/qwen3_5_0.8B_ascend> |
| **CANN 社区竞赛仓 PR** | <https://gitcode.com/cann/cann-ops-competitions/merge_requests/3620> |
| **许可证** | 代码 MIT；Qwen3.5 权重 Apache-2.0（见 `MODEL_README.md`） |

> **命名说明**：按赛事要求，获奖作品开源代码以「赛队名 + 作品名」命名。GitCode 仓库路径（slug）不允许出现 `+`，故显示名为 `不可思议sciforge`、URL slug 为 `bukesiyi-sciforge`。

---

## 这个作品是什么

在单张 Ascend 910（64 GB）上，把 **Qwen3.5-0.8B**（24 层：18 层 GatedDeltaNet 线性注意力 + 6 层全注意力）完整跑通，并做成一个**可自动迁移、可自动部署调优的 Agent Skill**：

1. **全栈适配** —— MindSpeed-MM FSDP2 训练 + KV cache/批量调度的 OpenAI 兼容服务 + 250k 长上下文 + MTP 投机解码 + COCO 多模态 SFT + 科学 Agent 后训练。
2. **Triton 算子深度优化** —— GDN chunk/prefill 中位 **10.56x**、decode **5.78x**，全部带原始 JSON/日志。
3. **赛题核心 Skill** —— `.agents/skills/qwen35-ascend-migrate`：一条命令完成「环境门禁 → NPU 加载 → 真实推理 smoke → HF/NPU logits 对齐 → 5 项严格算子测试 → 并发 1/4/8 实测 → 机器可读报告」，另有 `validate_dataset_precision.py` 在 COCO 数据集上验证微调精度（BLEU-4 / ROUGE-L / CIDEr）。失败即非零退出，**没有 CPU 回退，没有 mock 指标**。

本仓库的纪律只有一条：**只引用本仓库某条命令能复现的数字**。旧的 AI 生成报告不是事实来源，修正后的数字在 `reports/`。

## 快速开始

```bash
# 0) 环境：见 docs/ENVIRONMENT.md
#    CANN 9.1.0-beta.3 / torch 2.7.1 / torch_npu 2.7.1.post10 /
#    transformers 5.13.1 / triton-ascend 3.2.1 / Python 3.12.13
source /usr/local/Ascend/ascend-toolkit/set_env.sh
pip install -r requirements.txt
pip install -e .        # 同时安装 mindspeed_mm* 和 cann_ops*

# 1) 模型权重不在本仓库，先准备一个 Qwen3.5-0.8B HF checkpoint：
#    （config.json + model.safetensors），放到 models/Qwen3.5-0.8B/
#    或用 --model-path 指定

# 2) 赛题核心 Skill：自动迁移 + 验证 + 报告
python3 .agents/skills/qwen35-ascend-migrate/scripts/migrate.py \
  --model-path models/Qwen3.5-0.8B \
  --device npu:0 \
  --out reports/migration/run-001

# 3) 一键部署 + 真实配置调优（实测 c1/c8，保留较优者常驻）
python3 .agents/skills/qwen35-ascend-migrate/scripts/deploy.py \
  --tune --device npu:0 --port 18120 \
  --out reports/deployment/run-001
python3 .agents/skills/qwen35-ascend-migrate/scripts/deploy.py \
  --status --out reports/deployment/run-001
```

### Skill 可重定位

Skill 不依赖固定目录深度，解析顺序为：`--repo-root` / `QWEN35_REPO_ROOT`（显式优先）→ 便携副本自带的 `assets/repo/` → 向上查找持有 `server.py` 且含 `mindspeed_mm/` 的目录。因此以下放置方式都能直接跑：

```text
<repo>/.agents/skills/qwen35-ascend-migrate/scripts/migrate.py
<repo>/01_official/harness-challenge-2026/<Team>/<Skill>/scripts/migrate.py
```

找不到时会列出搜索过的目录并退出，而不是把 `server.py` 指到错误路径。

本仓内的这份是**开发副本**：不带 `assets/repo/`，直接用仓根的 `server.py` 与 `mindspeed_mm/`，单一事实来源、不会出现双份拷贝漂移。提交到 CANN 社区竞赛仓的那份是**便携副本**，带 `assets/repo/`（三个入口的机械 import 闭包，191 个 `.py`），可单独检出运行。除 `assets/repo/` 外两份完全一致。

## 目录结构

```text
server.py                     KV cache + 批量调度的 OpenAI 兼容服务（赛题核心代码）
mindspeed_mm/                 MindSpeed-MM FSDP2 训练代码 + Triton GDN 算子
cann_ops/                     CANN 原生融合算子封装（npu_rms_norm / npu_rotary_mul / ...）
evaluation/final/             HF↔NPU logits 对齐、COCO/agentic 评测
tests/                        严格算子测试 + Triton 精度/速度基准
tests/test_npu_operators.py   Skill 跑的 5 项严格算子测试
scenario/agentic/             app-idea 数据生成与训练配置
scripts/                      复现、评测、检索、知识库脚本
hydra_configs/                训练配置
examples/                     MindSpeed-MM 示例与训练 yaml
.agents/skills/qwen35-ascend-migrate/   【赛题核心】自动迁移/部署/精度验证 Skill
  ├── scripts/                          migrate / deploy / validate_dataset_precision / check_env / _repo_root
  ├── references/                       验收阈值 / 数字来源 / 环境与路径 / 数据集精度门
  ├── agents/openai.yaml                接口元数据
  └── logs/raw/                         一次保留的、可引用的真实运行
.agents/skills/sciforge-*/              精简版 SciForge idea-stage skills
.agents/skills/_sciforge_common/        确定性 SciForge 引擎
frontend/bukesiyi-sciforge/   证据优先控制台（Qwen 提案 + critic + verifier）
data/eval/                   冻结的公开 held-out 切片（3.1 MB，含 MANIFEST.json）
data/COCO/                   COCO 图片 ID 清单 + caption 数据构建脚本（图片本身未收录）
reports/                      修正后的指标；reports/final/ 是原始结果
docs/ENVIRONMENT.md           确切版本、安装步骤、已知偏差
submission/                   赛事交付 PDF（README/精度/性能/创意书/技术总结）
```

## 本仓库未包含的内容

以下大件按赛事规范不进入代码仓库，需要时按下述方式获取：

| 内容 | 大小 | 获取方式 |
|---|---|---|
| `models/Qwen3.5-0.8B/` 模型权重 | ~1.6 GB | 从 HuggingFace `Qwen/Qwen3.5-0.8B` 下载，放到 `models/Qwen3.5-0.8B/` |
| `data/COCO/dataset/` COCO 图片与标注 | ~322 MB | `WITH_CAPTION=1 bash scripts/fetch_assets.sh`，或按 `data/COCO/IMAGE_IDS.json` + `scripts/fetch_coco_images.py` 从官方源重下（ID 清单与构建脚本已在仓内） |
| `data/agentic/` 生成的 SFT 数据 | ~55 MB | `python3 scenario/agentic/build_app_idea_data.py --workers 8` 重新生成 |
| `data/verifier/` verifier 权重 | ~31 MB | 由 `scripts/verifier/train_verifier.py` 训练 |
| 决赛演示视频 | — | 未收录；`frontend/bukesiyi-sciforge/` 可在本地起服务复现界面 |

### 重新生成 `submission/` 下的 PDF

`submission/` 里的 5 个 PDF 由 Markdown/LaTeX 源构建，改动源文件后重新生成：

```bash
bash scripts/build_deliverables.sh     # 需 pandoc + xelatex
python3 scripts/check_claims.py        # 文档声明与原始产物一致性核对（189 项）
```

`build_deliverables.sh` 默认用 TeX Live 自带的 `FandolSong`。某些 TeX 安装
（如 macOS 的 TinyTeX）无法按名字解析 kpathsea 字体，此时指定一个本机可用的
CJK 字体即可：`CJK_MAINFONT="Songti SC" bash scripts/build_deliverables.sh`。
脚本里的仓库地址从 `git remote origin` 派生，因此在开发仓与开源仓都能得到正确结果。

## 已验证结果（2026-10-23，Ascend 910）

| 项目 | 结果 | 证据 |
|---|---|---|
| Triton GDN vs eager（prefill） | **10.56x** 中位（16.60 → 1.57 ms，B=1,T=1024,H=16,dk=dv=128），rel_l2 4.99e-4 | `tests/triton/gdn_bench.py`、`reports/final/gdn_bench.json` |
| Triton GDN decode vs eager | **5.78x** @1 token（0.633 → 0.110 ms）、9.38x @2、12.78x @4；out cos 0.99999 | `tests/triton/fused_recurrent_bench.py` |
| Triton causal_conv1d vs eager | **0.92x（更慢）**，仅为正确性修复，不计入加速 | `reports/final/gdn_bench.json` |
| 融合 RMSNorm / RoPE / SiLU | **2.67x / 3.98x / 1.11x**，对 CPU 参考 max_abs 全为 0.0 | `reports/final/fused_operator_tuning.json` |
| FlashAttention 因果性修复 | cos 1.0（`sparse_mode=3` 时为 0.518），对 SDPA 1.09x | `reports/final/fused_operator_tuning.json` |
| KV cache，batch 1，进程内 | 4.13 → **26.14 tok/s** decode（6.3x） | `reports/final/kv_cache_benchmark.json` |
| KV cache，HTTP batch 1 / 8 | bf16 短 prompt 聚合 **22.4 / 166.2 tok/s** | `reports/experiments/SERVING_BF16.md` |
| 长上下文 | **250k prompt** prefill **14.84 s**（16,860 tok/s）稳态，bf16 跑完 47.3 GB；262k NIAH 4/4 | `reports/final/long_context_prefill_bf16.json`、`niah.json` |
| 官方 100-iter 多模态 | loss **1.925482 → 1.448867**，稳态中位 735.5 ms | `reports/final/precision_100iter_final.log` |
| 端到端 HF logits | cosine **0.999797**，rel_l2 **1.32%**，top-1 **93.5%**，top-5 **1.0**（bf16） | `reports/migration/run-003/hf_alignment.json` |
| COCO 官方 caption（200 张） | base → caption SFT：BLEU-4 **0.1277 → 0.2037**，ROUGE-L 0.4066 → 0.4485，CIDEr 0.4090 → 0.5724 | `reports/final/COCO_EVAL.md` |
| HTTP 并发扩展（bf16/Triton） | c1 / c4 / c8 = **33.89 / 124.29 / 241.32 tok/s** 聚合 | `reports/migration/run-003/MIGRATION_REPORT.json` |
| 并发上限 c16 | cap 16 **424.48** vs cap 8 241.49 tok/s（cap 8 排队） | `reports/experiments/conc_ab.json` |
| `server.py --mtp`（batch 1） | 31.30 → **44.48 tok/s**，TPOT 28.5 → 19.1 ms，接受率 84.1%，64/64 token 等价 | `reports/final/SERVER_MTP.md` |
| **迁移 Skill 实测** | 加载 228.07 s（冷编译缓存）+ smoke 0.11 s + HF cos 0.999797 / rel_l2 1.32% / top-1 93.5% / top-5 1.0 + 算子 5 passed + c1/c4/c8 33.89/124.29/241.32 tok/s | `reports/migration/run-003/MIGRATION_REPORT.json` |

**我们不声称的**：

- 没有 11x 端到端训练加速。100-iter 跑的是通信瓶颈（每步暴露 HCCL ~2135 ms vs 器件计算 ~1083 ms）。
- 10.56x 是 **prefill** 的 chunk kernel；decode 用的是另一个 fused-recurrent kernel（对 eager 参考 5.78x）。两者都是 Triton，且都跑在现在的 `server.py` 里。
- 没有 65 tok/s 单流。65 附近只在**批量 HTTP 聚合**下成立。
- 不声称 0.8B 能自主产出新颖研究想法。Skill 把它当作"基于逐字证据的提案撰写/抽取器"，critic 是机械式的。

## 复现

```bash
bash scripts/reproduce_quick.sh      # 无需 NPU：指标、SciForge dry-run、文档声明核对
bash scripts/reproduce_npu.sh all    # 算子 / 100-iter / 评测 / COCO / 长上下文 / MTP
```

每个数字对应一条命令，详见 `docs/REPRODUCE.md`。

## 已知限制

- 0.8B 是基于证据的提案撰写器，不是自主科学家；新颖性仍需人工/专家筛查。
- `causal_conv1d` Triton 在本基线上比 eager 慢；旧的 1.85x 说法不可复现。
- 官方 100-iter 用 `sdpa`，不是 `flash_attention_2`（CANN beta 的 `aclnnFlashAttentionVarLenScore` tiling 报 161001）。
- 未实现 paged KV cache、chunked prefill、tensor parallel。MTP **已**实现在 `server.py --mtp`（batch-1 greedy）。
- COCO 是通用图像描述，不是科学基准。
- 本地知识库只读文本层 PDF/DOCX/MD/TXT；无文本层的扫描件会拒绝。
- 不可思议sciforge 的提案阶段需要本地 Qwen 服务，没有确定性/离线回退；Qwen 挂了会可见地失败。
- 中文问题 + 英文证据会产出英文提案加模型自写的中文展示翻译；翻译不是证据，英文片段保持逐字，UI 明确标注。
- app-idea SFT 专精提案、丢失中文→英文 query 改写，因此应用保留 base 模型做改写/anchor/翻译，SFT 只用于 `IDEA / PROPOSAL / CITE`。
- verifier 在参考标签上训练，不在人工 gold 上；它只重排确定性候选，不能创造新想法。
- batch 16/32 是单卡聚合吞吐；单流 HTTP 仍在 ~16-19 tok/s。

## 许可

代码 MIT（`LICENSE`）。Qwen3.5 模型权重 Apache-2.0（`MODEL_README.md`）。CANN 组件保留华为许可。第三方声明见 `THIRD_PARTY_NOTICES.md`，数据许可见 `DATA_LICENSE.md`。
