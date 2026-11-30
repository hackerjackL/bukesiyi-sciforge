# Random bilingual idea evaluation — no prefab ideas, no fixed paper set

Machine-readable summary of the same run:
`reports/experiments/random_bilingual_seed42_summary.md`.

## What this tests

The claim under test is: the 不可思议sciforge idea stage is not replaying a canned
demo. Each query must trigger a **live arXiv retrieval**, the local
Qwen3.5-0.8B must write new proposals from **that run's abstracts**, every quote
must be a verbatim substring of the retrieved abstract, and the result must be
recorded even when the run fails.

One 20-question set is used:

- `tests/fixtures/random_queries_seed42.json` — 10 English + 10 Chinese questions

All 20 questions are distinct. Questions are only inputs; no papers, DOI, gap,
proposal or title is stored with them. The set was written before the run and all
20 rows are executed; no row is dropped or replaced after seeing the result.

## Protocol

For every row:

1. `POST /api/retrieve` → the local Qwen rewrites a Chinese question into one
   English arXiv query (no hardcoded glossary), then the real arXiv API is called
   (up to 8 papers, DOI `10.48550/arXiv.<id>`).
2. `POST /api/runs` → deterministic evidence extraction and limitation ×
   mechanism matching, then Qwen proposals.
3. The run is polled to completion; proposals, evidence spans, critic verdict and
   timing are written to the result JSON.

No prompt, paper list or output is supplied by the harness. The only fixed inputs
are the 20 question strings.

Server: base `models/Qwen3.5-0.8B`, bf16, `server.py`, one Ascend 910, greedy
defaults. UI: `frontend/bukesiyi-sciforge`.

## Seed 42 — result

- rows: **20/20 executed**, **20 ok**
- proposals: **54** (2.70 per run)
- critic: **20 PASS / 0 FAIL**
- titles: **54/54 unique**; duplicate title groups: **0**
- repeated sentences across proposals: **0**
- evidence spans: **108/108 verbatim** substrings of the run's fetched abstract;
  spans missing DOI: **0**
- Chinese display translations: **25** (all 25 Chinese, all preserve numbers and
  `[P#]` citations)
- resolved queries: **20/20 unique**
- wall time: mean **90.7 s**, median **91.6 s**
- language split: English half **29 proposals / 58 spans**; Chinese half **25
  proposals / 50 spans**, all 25 with a guarded Chinese translation

| # | question | resolved arXiv query | papers | proposals | zh | critic | spans | bad | s |
|---:|---|---|---:|---:|---:|---|---:|---:|---:|
| 1 | sparse attention for long-context scientific document retrieval | passthrough (en) | 4 | 3 | 0 | PASS | 6 | 0 | 82.6 |
| 2 | uncertainty-aware protein-ligand binding affinity prediction | passthrough (en) | 8 | 2 | 0 | PASS | 4 | 0 | 101.8 |
| 3 | graph neural networks for crystal structure generation | passthrough (en) | 8 | 3 | 0 | PASS | 6 | 0 | 87.9 |
| 4 | causal inference for single-cell perturbation screens | passthrough (en) | 7 | 3 | 0 | PASS | 6 | 0 | 85.6 |
| 5 | retrieval-augmented legal reasoning with verifiable citations | passthrough (en) | 8 | 3 | 0 | PASS | 6 | 0 | 82.0 |
| 6 | efficient diffusion sampling for remote sensing segmentation | passthrough (en) | 8 | 3 | 0 | PASS | 6 | 0 | 94.2 |
| 7 | multimodal agents for laboratory protocol execution | passthrough (en) | 6 | 3 | 0 | PASS | 6 | 0 | 97.0 |
| 8 | federated learning under non-IID clinical data | passthrough (en) | 8 | 3 | 0 | PASS | 6 | 0 | 81.9 |
| 9 | mechanistic interpretability of in-context learning | passthrough (en) | 7 | 3 | 0 | PASS | 6 | 0 | 82.5 |
| 10 | neural operators for turbulent flow forecasting | passthrough (en) | 8 | 3 | 0 | PASS | 6 | 0 | 77.6 |
| 11 | 面向持久内存的图神经网络训练 | long-term memory graph neural network training | 8 | 3 | 3 | PASS | 6 | 0 | 95.3 |
| 12 | 多模态大模型在医学影像报告生成中的不确定性 | multimodal large model uncertainty in medical image report | 8 | 2 | 2 | PASS | 4 | 0 | 95.1 |
| 13 | 低资源语言的语音识别持续学习 | low-resource language speech recognition continual learning | 8 | 1 | 1 | PASS | 2 | 0 | 94.5 |
| 14 | 气候极端事件的可解释预测 | climate extreme event explainable prediction | 8 | 3 | 3 | PASS | 6 | 0 | 109.5 |
| 15 | 蛋白质动态构象的生成式建模 | protein dynamic conformation generative modeling | 8 | 2 | 2 | PASS | 4 | 0 | 88.7 |
| 16 | 数学定理证明中的检索增强推理 | mathematical theorem proof retrieval augmented reasoning | 8 | 3 | 3 | PASS | 6 | 0 | 91.6 |
| 17 | 城市交通信号的多智能体强化学习 | multi-agent reinforcement learning for urban traffic signals | 8 | 3 | 3 | PASS | 6 | 0 | 87.1 |
| 18 | 古代文献的跨语言实体对齐 | cross-lingual entity alignment in ancient texts | 6 | 3 | 3 | PASS | 6 | 0 | 95.0 |
| 19 | 量子化学反应的机器学习势函数 | quantum chemical machine learning potential functions | 8 | 3 | 3 | PASS | 6 | 0 | 91.8 |
| 20 | 教育场景中的知识追踪与可解释反馈 | educational context knowledge tracking and explainable feedback | 4 | 2 | 2 | PASS | 4 | 0 | 91.6 |

Row 20 retrieved only 4 papers and had no limitation × mechanism match. The
single-idea fallback (two different papers, no digits) produced two valid,
quoted proposals instead of a template; no hardcoded idea was substituted.

### Example trace (row 11, Chinese question)

- question: `面向持久内存的图神经网络训练`
- local rewrite: `long-term memory graph neural network training` (`local-llm`)
- papers: 8 real arXiv records; DOI shown below
- proposal: `MDGNN Prediction-Correction with Temporal Memory`
- English proposal (excerpt):

> Based on the analysis, we propose PRES, an iterative prediction-correction
> scheme combined with a memory coherence learning objective to mitigate the
> effect of temporal discontinuity. This design enables MDGNNs to be trained
> with significantly larger temporal batches without sacrificing generalization
> performance.

- verbatim evidence:
  - limitation `P5`: “Reinforcement learning under partial observability requires
    deciding what information to retain, yet most memory-based approaches do not
    explicitly model short-term-to-long-term transfer of symbolic observations.”
    — DOI `10.48550/arXiv.2605.22142`
  - mechanism `P1`: “Based on the analysis, we propose PRES, an iterative
    prediction-correction scheme combined with a memory coherence learning
    objective…” — DOI `10.48550/arXiv.2402.04284`
- Chinese display translation (guarded, marked as a translation):

> 基于分析，我们提出PRES，一种结合记忆一致性学习目标的迭代预测 - 修正方案，以缓解时间不连续性效应。

## What this rules out

- **Fixed question list?** 20 unique questions, 20 unique resolved queries, no
  repeated row.
- **Fixed papers/DOI?** Every run fetches its own papers; all 108 spans were
  re-checked against that run's `verified_papers.json`, and all 108 are exact
  substrings.
- **Fixed proposals?** 54 proposals, 54 unique titles, zero duplicate titles and
  zero sentences repeated across proposals. The number of proposals varies with
  the evidence (1–3); a low-evidence query produced two single-idea fallbacks
  rather than a canned template.
- **Only English?** 10 Chinese questions are rewritten by the local Qwen and
  produce grounded English proposals plus guarded Chinese translations.

## Limitations

- The critic is a **mechanical grounding audit** (quotes, numbers, citations,
  structure), not a novelty or feasibility judgment. Human review is required.
- 0.8B proposals are often “paper mechanism + minimal experiment”; novelty is
  limited. The value is a real, auditable trace, not an autonomous scientist.
- A Chinese question over English evidence yields an English proposal; the
  Chinese text is a display translation and is not evidence.
- arXiv can rate-limit (HTTP 429) or time out; the client retries with backoff
  and a failed retrieval is recorded as a failed row, never replaced by a mock.

## Reproduce

```bash
python3 server.py --port 18120 --device npu:0 --max-batch-size 8 \
  --max-model-len 32768 --model-path models/Qwen3.5-0.8B
cd frontend/bukesiyi-sciforge && bash start.sh ui

python3 scripts/eval/random_bilingual_eval.py \
  --queries tests/fixtures/random_queries_seed42.json \
  --tag random20_seed42 --output reports/experiments/random_bilingual_seed42.json
python3 scripts/eval/summarize_random_eval.py \
  reports/experiments/random_bilingual_seed42.json
```

The run dirs under `frontend/bukesiyi-sciforge/.runs/RUN-*` contain
`literature/verified_papers.json`, `EVIDENCE_TABLE.json`, `MATCHES.json`,
`refine-logs/IDEA_DAG.json`, `CRITIC_AUDIT.json` and `FINAL_PROPOSAL.md` for each
row.