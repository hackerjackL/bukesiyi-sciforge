# Changelog

## 2026-10-25 — SciForge-OSS final

Single released artifact for the 2026 C4-AI Ascend track.

- **SciForge-OSS** is the single application.
- Qwen3.5-0.8B writes 1–3 proposals from verbatim limitation/mechanism spans;
  the critic rejects unsupported citations, numbers, overclaims, duplicate
  titles and non-verbatim evidence. No template proposal fallback.
- Research/teaching runs use live arXiv retrieval with per-run query/resolved-query/
  timestamp provenance; lab runs use uploaded local documents. No committed DOI
  corpus and no prefab paper default.
- Local laboratory knowledge base: PDF/DOCX/MD/TXT are parsed on-device by
  `scripts/kb/ingest.py`; `papers.json` and `KB_MANIFEST.json` stay under the
  run directory and never leave the machine. Chinese corpora use CJK character-
  bigram grounding when whitespace tokenization is not meaningful.
- Teaching/thesis mode: same evidence engine, Qwen writes a topic, feasible
  scope and reading/experiment path. When a Chinese question retrieves English
  evidence, proposals follow the evidence language and the UI says so.
- Backend has 8 auditable stages; the UI groups them into 3 real phases
  (证据准备 / Qwen 提案 / 评审与验证) with backend durations.
- One-click deployment/tuning (`qwen35-ascend-migrate/deploy.py`): real c1/c8
  HTTP per candidate, the best measured config is started persistently, with
  start/status/stop. Candidates differ only in the scheduler's max batch size
  (8 vs 16); a third candidate (batch 8 + MTP) is offered only when the
  checkpoint carries `mtp.*` tensors, which the app-idea SFT export does not.
- Automated migration Skill (`qwen35-ascend-migrate`): env gate, NPU load,
  smoke, 5 operator tests, benchmark and report.
- Scenario audit: CS, protein, graph, coral, urban-climate, ancient-DNA and
  education queries ran end-to-end; Qwen output is 1–3 proposals depending on
  validation.
- One released verifier and one metrics record; retrained/alternate heads and
  old screenshots/version labels were removed.
- Frozen 3.1 MB evaluation slices; COCO caption model and official COCO links.
- Submission PDFs (README / precision / performance / proposal / summary).

No internal version numbers, ablation weights, or unreleased checkpoints are
part of this release.
