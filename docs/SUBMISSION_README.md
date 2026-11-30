# 2026 C4-AI 昇腾赛道 · 作品 README

**作品名称**：不可思议sciforge —— Qwen3.5-0.8B 昇腾 NPU 全栈适配、科学 Agent 后训练与可审计创意筛选台  
**团队名称**：不可思议（天津商业大学）  
**仓库**：https://gitcode.com/GewisLab/bukesiyi-sciforge  
**文档版本**：2026-10-24 final

## 1. 环境版本

| 组件 | 版本 |
|---|---|
| 硬件 | Atlas 910 ×2（64 GB HBM/卡，HCCL）；推理/长上下文单卡 |
| OS | openEuler 24.03 (LTS-SP3), aarch64 |
| CANN | **9.1.0-beta.3**（`/usr/local/Ascend/cann-9.1.0-beta.3`） |
| Python | 3.12.13 |
| torch | 2.7.1+cpu |
| **torch_npu** | **2.7.1.post10** |
| transformers | 5.13.1 |
| triton / triton-ascend | 3.2.0 / 3.2.1（triton 由 triton-ascend 提供） |
| MindSpeed-MM | 26.1.0（本仓 `mindspeed_mm`，`pip install -e .`） |
| MindSpeed / Megatron | 0.12.1 / 0.12.1（`/opt/MindSpeed-26.1`、`/opt/Megatron-LM`） |

镜像说明：本仓库在昇腾官方镜像的等价环境中验证；没有自建 Docker 镜像。重建步骤：

```bash
# 基座: 官方 CANN 9.1.0-beta.3 + Python 3.12.13 镜像
source /usr/local/Ascend/ascend-toolkit/set_env.sh
pip install -r requirements.txt
pip install -e .
```

`mindspeed` / `megatron-core` 为源码安装（提交号见 `docs/ENVIRONMENT.md`），不在 PyPI。完整 `pip freeze` 见 `docs/pip-freeze.txt`。

## 1b. 自动迁移 Skill（赛题核心）

`.agents/skills/qwen35-ascend-migrate` 是可运行的 Agent Skill：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 .agents/skills/qwen35-ascend-migrate/scripts/migrate.py \
  --model-path save_path_app_idea/hf_export \
  --device npu:0 --out reports/migration/run-003
```

它依次执行：`npu-smi`/CANN/`torch_npu` 检查 → NPU 加载 Qwen3.5 → 真实 HTTP 推理
smoke → 5 项严格算子测试 → 并发 1/4/8 HTTP 吞吐 → 写 `MIGRATION_REPORT.json/.md`。
本机实测（app-idea SFT）：加载 228.1 s（冷编译缓存；热缓存 34.0 s）、smoke 0.11 s、HF logits cosine 0.999797 / rel_l2 1.32% / top-1 93.5% / top-5 1.0、5 passed、c1/c4/c8 = 33.89/124.29/241.32 tok/s (bf16)。
缺少 NPU/CANN/权重时直接失败，不回退 CPU，不伪造数字。

持久化一键部署/调优：

```bash
python3 .agents/skills/qwen35-ascend-migrate/scripts/deploy.py \
  --tune --device npu:0 --port 18120 --model-path save_path_app_idea/hf_export --out reports/deployment/run-003
```

对 2 个真实配置做 HTTP 实测并保留较优者常驻启动，`--status` / `--stop` 管理。并发选型结论以 `reports/experiments/conc_ab.json`（交替顺序 A/B）为准，run-003 那次单会话结果不作为结论引用。

## 2. 运行启动脚本

```bash
# 0) 一键检查 + 安装 + 拉取权重（SFT 走 AtomGit Release）
bash scripts/bootstrap.sh
# COCO caption 权重（需要时）
WITH_CAPTION=1 bash scripts/fetch_assets.sh

# 1) 快速自检（无 NPU，约 1 分钟）
bash scripts/reproduce_quick.sh

# 2) 全量 NPU 复现（按需选择）
bash scripts/reproduce_npu.sh operators
bash scripts/reproduce_npu.sh precision
bash scripts/reproduce_npu.sh eval
bash scripts/reproduce_npu.sh coco
bash scripts/reproduce_npu.sh long
bash scripts/reproduce_npu.sh mtp

# 3) 服务：base 做改写/锚定/译述，app-idea SFT 做提案（两个昇腾进程）
python3 server.py --port 18120 --device npu:0 --max-batch-size 8 \
  --max-model-len 32768 --model-path models/Qwen3.5-0.8B
python3 server.py --port 18130 --device npu:1 --max-batch-size 8 \
  --max-model-len 32768 --model-path save_path_app_idea/hf_export
curl -s http://127.0.0.1:18120/health; curl -s http://127.0.0.1:18130/health

# 4) 决赛演示台（自动起上面两个模型）
cd frontend/bukesiyi-sciforge && bash start.sh   # base :18120, idea :18130, UI :18121
```

## 3. 代码结构说明

```
models/Qwen3.5-0.8B/          HF 基座权重（git LFS）
mindspeed_mm/                 MindSpeed-MM FSDP2 训练 + Triton GDN/conv1d
server.py                     KV cache / 批量调度 / MTP 的 OpenAI 兼容服务
scenario/agentic/             数据生成、SFT 训练配置、10,727 条 mix + app-idea 语料构建
examples/qwen3_5/             COCO / caption / 100-iter 训练配置
evaluation/final/             公开 benchmark、COCO、HF 对齐、长上下文 NIAH
data/eval/                    冻结的评测切片（3.1 MB，评测自包含）
data/agentic/                 合成 + 公开数据 mix、app_ideas/（1,490 条应用格式）、25 组 held-out benchmark
data/COCO/                    2000 图 / 1800+200 对话 / 9000 caption + 重建脚本
tests/                        严格算子测试、cache/MTP 等价、评测指标测试
reports/                      PRECISION_REPORT.md / PERFORMANCE_REPORT.md / 原始 JSON
docs/                         SUBMISSION_README / ENVIRONMENT / REPRODUCE / 创意书
frontend/bukesiyi-sciforge/    Qwen 提案 + 逐字证据 + critic + verifier（React + Express）
scripts/                      bootstrap / fetch / reproduce / check_claims / build_pdf
submission/                   三份提交 PDF + SHA256SUMS
```

不可思议sciforge 有三种工作模式，共用同一套证据引擎与 critic：

- `科研选题`：实时 arXiv 检索，DOI 由接口返回；
- `实验室知识库`：上传 PDF/DOCX/MD/TXT，`scripts/kb/ingest.py` 在本地解析并生成
  `papers.json` / `KB_MANIFEST.json`，不上传云端；
- `教学 / 学位论文`：同样检索真实论文，Qwen 输出论文选题、可行范围与阅读/实验路径。

中文问题检索到英文论文时，提案按证据语言用英文写并逐字保留英文证据；页面同时给出
带确定性校验（数字与 `[P#]` 引用必须原样保留）的中文译述，并明确标注“模型翻译、非逐字证据”。

## 4. 复现步骤（从零）

```bash
git clone https://gitcode.com/GewisLab/bukesiyi-sciforge.git
cd qwen3_5_0.8B_ascend
git lfs install && git lfs pull
bash scripts/bootstrap.sh
WITH_CAPTION=1 bash scripts/fetch_assets.sh   # COCO caption export
bash scripts/reproduce_quick.sh
bash scripts/reproduce_npu.sh all
```

- 基座权重：git LFS（`git lfs install && git lfs pull`）。
- 最终应用权重：app-idea SFT 由 `scripts/fetch_assets.sh` 从 AtomGit Release `latest`（仅附件容器，非版本 tag）下载并校验 SHA256；COCO 权重需 `WITH_CAPTION=1`。
- 公开评测：`data/eval/*.json` 已冻结，不再依赖仓库外的 `/workspace/agentic_data`。
- COCO：2000 张图随仓库提供；如不随仓库分发，`scripts/fetch_coco_images.py` 按
  `data/COCO/IMAGE_IDS.json` 从官方 COCO 下载页重新下载（链接见 `data/COCO/README.md`）。
- 评测命令必须带 `--slice`，例如：

```bash
python3 evaluation/final/eval_public.py \
  --dataset qasper --slice data/eval/qasper_val661.json --limit 661 \
  --api-base http://127.0.0.1:8100/v1 --tag repro
```

## 5. 关键结果与证据

| 结论 | 数值 | 原始文件 |
|---|---|---|
| GDN Triton（prefill）vs eager | **10.56x**（16.60→1.57 ms），rel_l2 4.99e-4 | `reports/final/gdn_bench.json` |
| GDN Triton（decode）vs eager | **5.78x**（0.633→0.110 ms @1 token）；@2 token 9.38x、@4 token 12.78x；out cos 0.99999 | `reports/final/fused_recurrent_bench.json` |
| RMSNorm / RoPE / SiLU | 2.67x / 3.98x / 1.11x，max_abs 0 | `reports/final/fused_operator_tuning.json` |
| FlashAttention causal | cos 1.0（旧 sparse_mode=3 为 0.518） | 同上 |
| 100-iter loss | 1.925482 → 1.448867（官方 1.924621 → 1.448866） | `precision_100iter_final.log` |
| 首次推理冷启动 | Triton JIT 一次性编译约 **47 s**（进程内之后不再出现） | `reports/migration/run-003/MIGRATION_REPORT.json` `smoke.duration_s` |
| HF logits（交付的 Triton 路径） | cosine **0.999797** / rel_l2 **1.32%** / top-1 **93.5%** / top-5 **1.0** | `reports/migration/run-003/hf_alignment.json` |
| cache/batch 等价（fp32，eager 参考） | 32/32、2×17 token 等价 | `cache_equivalence.json` |
| cache 等价（bf16，交付的 Triton 路径） | 前 27/32 个 token 一致，第 28 个（index 27）在一个 top-2 logit margin = 0.0 的完全平手上翻转，**不宣称 bitwise 等价** | `cache_equivalence.json` |
| MTP 等价（bf16，同路径两边） | 64/64 token 等价 + 异常回滚 | `mtp_equivalence.json` |
| 250k prefill（bf16，稳态） | **14.84 s / 16,860 tok/s** / 47.3 GB（运行后） | `experiments/long_context_prefill_bf16.json` |
| 262k NIAH | 4/4 命中（8k/32k/131k/262k） | `niah.json` |
| 公开 benchmark（完整 held-out） | app-idea SFT：SciTLDR .1936→**.2137**、QASPER .0403→**.1311**、proposals .1304→**.1408**、OpenReview .1218→**.1507**（ROUGE-L） | `data/eval/`、`reports/final/FULL_BENCHMARKS.md` |
| COCO caption | BLEU-4 .2037 / ROUGE-L .4485 / CIDEr .5724 | `coco_official_caption.json` |
| 不可思议sciforge | 实时 arXiv 或本地 PDF → Qwen 1–3 提案 → critic PASS；verifier 在 NPU 上约 53 s | `frontend/demo/out/RUN_SUMMARY.json` |
| 随机双语端到端（seed42） | 20 题（10 中/10 英）全部完成：20/20 ok、54 提案、54/54 唯一标题、108/108 逐字证据、20/20 critic PASS、25 条受控中文译述 | `reports/experiments/random_bilingual_seed42.json` |
| **应用后训练模型（app-idea SFT）** | 20 题同论文 A/B（**交付的 Triton 推理路径**）：critic PASS **19/20 vs 19/20**（唯一失败两侧同因）、**58 vs 55** 提案、坏引文 **1 vs 1**（即那道同因失败的题）、空跑 **0 vs 0**；本地 0.8B verifier **8–7–4（持平）**；四个公开集保持/提升 | `reports/experiments/APP_IDEA_SFT.md`、`appidea_ab_seed44_triton.json` |
| Learned verifier（decision） | pairwise 0.852 vs 0.669；top-3 0.92 vs 0.72（25 held-out） | `reports/experiments/VERIFIER.md` |
| HTTP 并发扩展（迁移 run-003，27-token prompt / 32 输出 / bf16+Triton） | c1/c4/c8 = 33.89 / 124.29 / 241.32 tok/s 聚合 | `reports/migration/run-003/MIGRATION_REPORT.json` |
| 自动迁移 Skill（v1.1，含 HF 对齐） | 加载 228.1 s（冷编译缓存；热缓存 34.0 s）；smoke 0.11 s；HF cosine 0.999797 / rel_l2 1.32% / top-1 93.5% / top-5 1.0；5 算子测试；c1/c4/c8 33.89/124.29/241.32 tok/s (bf16)；权重 SHA256 记录在报告中 | `reports/migration/run-003/MIGRATION_REPORT.json` |
| 一键部署/调优（最终模型） | 并发扩展性标定，同模型同 prompt 只改 `max_batch_size`，1/2/4/8/16 全档实测：c1–c8 两档无可测差别（c8 差 −2.83 tok/s，会话间 stdev 17.89）；c16 上限 16 为 424.48、上限 8 为 241.49 tok/s（上限 8 转为排队）；第三候选（8+MTP）因导出无 `mtp.*` 权重未参评 | `reports/experiments/conc_ab.json` |

- 后训练模型（app-idea SFT）：用 597 组论文、1,490 条应用格式双语样本训练（引用/长度/数字/去重校验），UI 的创意链路**实际加载它**（`:18130`）；base 只负责中文→英文改写、问题锚定和中文译述（SFT 会丢中文改写能力）。同论文 20 题 A/B（Triton 路径）：critic PASS 19/20 vs 19/20（唯一失败两侧同因）、58 vs 55 提案、坏引文 1 vs 1（即那道同因失败的题）、本地 0.8B verifier 8–7–4（持平）；四个公开集 50 样本保持或提升（SciTLDR .1941→.2167、QASPER .0257→.1363、proposals .1295→.1407、OpenReview .1239→.1524 ROUGE-L）。
- app-idea SFT 在完整 25 组中文结构化保留测试上：survey ref-F1 **.269→.491**、critic verdict **.792→.833**；两个模型（base + app-idea SFT）都通过同一 `server.py` 在昇腾上本地运行。
- 在线检索：`scripts/retrieval/fetch_arxiv.py` 以 arXiv API 检索最多 8 篇论文，返回真实 DOI（`10.48550/arXiv.<id>`），结果写入带 query/时间戳的本地 JSON；UI 的“联网检索”即此路径。中文问题先由本地 Qwen 改写为一条英文 arXiv 检索词（无硬编码术语表），再按覆盖度过滤。输出语言跟随证据语言：中文问题检索到英文论文时提案用英文写，避免跨语言改写引入未被原文支持的措辞；证据引文始终逐字保留。中文用户可展开模型中文译述，该译述须通过数字与引用一致性校验，且页面明确标注它不是逐字证据。
- 证据链：`literature/EVIDENCE_TABLE.json` 逐句抽取限制/机制/设置，`literature/MATCHES.json` 做限制×机制匹配；每条提案必须引用两段逐字原文，critic 校验 substring、数字来源、模板重复与语言一致性。

决赛演示视频：`demo/bukesiyi-sciforge-demo.mp4`（2:25，1920×1080 真实 UI 录制；含完整检索/推演/证据/提案/选择流程，无模拟指标）。

最终答辩 PPT：`docs/ppt/bukesiyi-sciforge_C4AI_2026.pptx`（13 页，1920×1080，白底；同目录有 PDF 预览）。

完整分析见：

- `reports/PRECISION_REPORT.md`
- `reports/PERFORMANCE_REPORT.md`
- `reports/final/EVIDENCE_INDEX.md`（每条数字的命令）

## 6. 仓库发布

https://gitcode.com/GewisLab/bukesiyi-sciforge （`main` 分支；无待合并 PR）

`main` 内含最终交付件、冻结评测、复现脚本与文档。

## 7. 数据与许可证

- 代码 MIT；`mindspeed_mm/` 中来自 MindSpeed-MM / transformers 的文件保留 Apache-2.0，
  见 `THIRD_PARTY_NOTICES.md`。
- 基座与 SFT 权重按 Qwen3.5 的 Apache-2.0 发布；CANN 组件保留华为许可。
- COCO：标注 CC BY 4.0；图像为 Flickr 原图，版权归各作者，仓库中的 2000 张仅用于
  赛事附件 4 的离线复现；官方下载见 `data/COCO/README.md`。
- SciTLDR / QASPER / OpenReview / arXiv proposals 来自各自公开数据集；训练 mix 是
  派生切片，按 research use 提供，OpenReview 子集无明确再分发许可，详见
  `DATA_LICENSE.md`。

## 8. 限制（必须在答辩中说明）

- 0.8B 是“有依据的提案撰写器/抽取器”，不是自主科学家；idea 新颖度低，必须人工复核。
- idea 候选把“限制原文”和“机制原文”做词面/主题匹配，能保证引用真实，但不能保证
  机制在科学上一定适配；跨学科输出同样需要领域专家筛选。
- DOI 不预制：科研/教学选题必须先实时调用 arXiv；实验室知识库可离线解析本地文档，但不生成 DOI。
- 本地知识库只读取有文本层的 PDF/DOCX/MD/TXT；扫描版图片 PDF 会被拒绝。
- 中文问题检索到英文证据时，提案按证据语言用英文写；页面明确提示，英文原文逐字保留。中文译述由模型生成，仅用于阅读，不是证据，也不参与 critic 的原文校验。
- Qwen 提案阶段必须连接本地 :18120；模型离线时 run 直接失败，不做确定性提案回退。
- 决策模型只保留一个已发布版本；不在仓库中并列展示多个重训版本或选择性指标。
- 自动迁移 Skill 在 Qwen3.5-0.8B 上验证；其他 Qwen3.5 规模需先核对 `server.py` 的
  权重键映射与配置。
- 全注意力用 `sdpa`，不是官方 `flash_attention_2`（CANN beta 的 161001）。
- 262k NIAH 是单 needle 合成测试；真实长文多跳未测。
- MTP 仅 batch-1 greedy；批量/采样请求自动回退。
- 无 paged KV cache / chunked prefill / tensor parallel。
- HF logits 是 bf16 cosine 0.99975，不是 bitwise 一致。