# 不可思议sciforge — evidence-first idea console

A local, non-SaaS console that turns one research question into 1–3 grounded,
human-selectable idea-stage proposals. Qwen3.5-0.8B on Ascend NPU writes the
proposals; deterministic code supplies verbatim evidence, citation/number checks,
a mechanical critic and a learned verifier. There is no template proposal and no
offline proposal fallback: if the local model is unavailable, the run fails
visibly.

```
问题锚定 → 文献/本地语料 → 逐句证据 → 缺口 → 限制×机制匹配
        → Qwen 提案（1–3）→ critic → learned verifier → 人工选择
```

It stops at proposals plus verdicts. It does not run experiments, draw plots,
design a full method, write a paper, or do rebuttal.

## Three work modes

| Mode | Evidence source | Notes |
|---|---|---|
| 科研选题 | live arXiv API (up to 8 papers) | DOI returned by arXiv; query/time cached per run |
| 实验室知识库 | local PDF / DOCX / MD / TXT upload | parsed on-device; no cloud upload; DOI only if present in the file |
| 教学 / 学位论文 | live arXiv API | Qwen writes a thesis/course-project topic with scope and reading path |

Non-English questions are rewritten into one English arXiv query by the local
Qwen model (four examples + strict output format); if the model is unavailable
the retrieval fails loudly instead of silently dropping terms. If a Chinese
question retrieves English evidence, the proposal is written in English and the
UI says so; the exact English spans stay verbatim instead of being paraphrased.
Chinese local documents use CJK bigram grounding.

## Quick start

```bash
cd /workspace/qwen3_5_0.8B_ascend/frontend/bukesiyi-sciforge
bash start.sh      # base Qwen :18120 (npu:0) + app-idea SFT :18130 (npu:1) + UI :18121
# open http://127.0.0.1:18121
```

Two model servers, two jobs: the **base** model does Chinese→English query
rewrite, question anchoring and the Chinese display translation; the
**app-idea SFT** writes the `IDEA / PROPOSAL / CITE` proposals. The learned
verifier runs on `npu:1` at the end of a run and only re-ranks.

Other commands:

```bash
bash start.sh ui       # UI only; runs still need healthy models on :18120 and :18130
bash start.sh model    # both model servers (base :18120, app-idea SFT :18130)
bash start.sh build    # force npm install + vite build
bash start.sh status
bash stop.sh
```

`start.sh` does not edit `server.py`, training code, or weights. It logs to
`.run/ui.log` and `.run/model.log`.

## Configuration

Copy `.env.example` to `.env.local`; no cloud keys are used.

```dotenv
SCIFORGE_LLM_BASE_URL=http://127.0.0.1:18120/v1
SCIFORGE_LLM_MODEL=qwen3.5-0.8b
SCIFORGE_LLM_API_KEY=local-placeholder
SCIFORGE_LLM_ENABLED=1
SCIFORGE_MODEL_TIMEOUT_MS=15000
SCIFORGE_IDEA_BASE_URL=http://127.0.0.1:18130/v1   # app-idea SFT writes the proposals
SCIFORGE_IDEA_MODEL=qwen3.5-0.8b
SCIFORGE_ENGINE=../../.agents/skills/_sciforge_common/sciforge.py
SCIFORGE_RUNS_DIR=.runs
SCIFORGE_VERIFIER=1
SCIFORGE_VERIFIER_DEVICE=npu:1
```

`SCIFORGE_PACE_MS` only changes presentation pacing between deterministic
stages; it does not change artifacts. The idea stage always calls
`scripts/model_ideas.py` and requires the local Qwen server.

## Truthfulness contract

1. The deterministic stages run `python3 sciforge.py <stage>` as separate
   subprocesses, so the UI can show real per-stage durations.
2. The idea stage calls the local Qwen3.5-0.8B server. Accepted prose must pass
   grounding, source-number, overclaim and duplicate checks; exact evidence
   spans are attached from the cited abstracts/local documents.
3. The critic mechanically audits artifact presence, ids, citations, DAG shape,
   number provenance, verbatim spans and language consistency. It does **not**
   judge truth, novelty or feasibility.
4. The verifier re-ranks candidates using a frozen learned head; its reference
   labels are reference scores, not human gold.
5. If Qwen is unreachable, the run fails before generating proposals. If Qwen
   output fails validation, the proposal is omitted; there is no hardcoded
   proposal fallback.

## API

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | UI, engine, model health |
| GET | `/api/config` | public config (no key) |
| GET | `/api/runs` | last 12 runs |
| POST | `/api/retrieve` | `{query}` → live arXiv papers + provenance |
| POST | `/api/kb/upload` | `{files:[{name,data_b64}]}` → local `papers.json` |
| POST | `/api/runs` | `{direction,papers_path,mode}` → `202 {run}` |
| GET | `/api/runs/:id` | status, stages, logs, parsed result |
| GET | `/api/runs/:id/artifacts` | whitelisted artifact metadata |
| GET | `/api/runs/:id/artifact?path=...` | raw artifact |
| POST | `/api/runs/:id/select` | `{idea_id}` → `SELECTED_IDEA.json`, `RESEARCH_BRIEF.md` |
| GET | `/api/runs/:id/download` | JSON bundle with raw artifacts + SHA256 |

`mode` is `research`, `lab` or `teaching`. Lab runs require a `papers_path`
under `.runs/kb/`; research/teaching runs require one under `.runs/retrieval/`.
Artifact paths are whitelisted and path traversal is rejected.

## File tree

```
frontend/bukesiyi-sciforge/
  package.json / package-lock.json
  vite.config.js / index.html
  .env.example / .env.local (local, gitignored)
  start.sh / stop.sh / status.sh
  LICENSE-SciForge-UI.txt
  public/{gewislab.png,favicon.svg}
  server/
    index.mjs      Express API, run orchestrator, static/dev serving
    engine.mjs     sciforge.py subprocesses, anchor validation, artifact parsing
    env.mjs        dotenv-free config loader
  src/
    main.jsx / App.jsx / api.js / format.js / styles.css
    components/
      ui.jsx Markdown.jsx Header.jsx InputPanel.jsx PipelinePanel.jsx
      Overview.jsx IdeaSection.jsx ArtifactBrowser.jsx
  dist/            production build (gitignored)
  .runs/           run records + local corpora (gitignored)
```

## Verified locally

Environment: Node v22.20.0, Python 3.12.13, Ascend 910, local Qwen3.5-0.8B.

| Check | Result |
|---|---|
| `npm run build` | success, Vite production build |
| `python3 -m pytest -q tests` (CPU subset) | 22 passed |
| `bash scripts/reproduce_quick.sh` | PASS; `check_claims.py` ALL CONSISTENT |
| Research run (`RUN-20261106-193146-484D`) | real run record: verifier scoring logged on `npu:1` |
| Demo | `demo/bukesiyi-sciforge-demo.mp4`, 2:25, real UI recording |

The run IDs are local `.runs/` records (gitignored); rerun the same inputs to
reproduce. Qwen proposal count varies with validation (1–3; a run with no
validated output fails rather than inventing one).

## Limitations

- Qwen3.5-0.8B is a grounded proposal writer, not an autonomous scientist.
  Proposals are low-novelty screening material; human review is required.
- The pre-screen is a fixed 6-axis mechanical score, not a novelty or truth
  score. Novelty is never marked PASS.
- The critic is mechanical; it does not verify scientific correctness.
- The verifier is trained on reference labels, not human gold.
- Local PDFs need a text layer. Scanned image-only PDFs are rejected.
- DOI is not fabricated: research/teaching runs require live arXiv; local files
  may have no DOI, and the UI shows that.
- No auth, multi-user quota, or database. History is a directory scan.

## Attribution & license

- Visual language (glass surfaces, blue/slate palette, stepper, artifact viewer)
  is adapted from **GewisLab SciForge-UI / sciforge-ui** (PolyForm
  Noncommercial 1.0.0); license text is in `LICENSE-SciForge-UI.txt`.
- The SciForge-UI cloud app was read only; nothing was committed or pushed to it.
- No teacher/distillation model is used anywhere in this pipeline; the proposal
  model is the app-idea SFT of the same Qwen3.5-0.8B base.
- This directory's glue code follows the repository's MIT license. The
  `sciforge.py` engine, evidence policy and critic are the repository's own.
