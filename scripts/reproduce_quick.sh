#!/usr/bin/env bash
# CPU-only smoke test: no NPU, no network, no external datasets.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
OUT="${OUT:-/tmp/sciforge_quick_$$}"
log() { printf '[quick] %s\n' "$*"; }

log "python imports"
python3 - <<'PY'
import torch, transformers
print(f"torch={torch.__version__} transformers={transformers.__version__}")
PY

log "evaluation metric + frozen-slice tests"
python3 -m pytest -q tests/test_eval_metrics.py tests/test_kb_ingest.py tests/test_retrieval_query.py tests/test_grounding_zh.py

log "SciForge deterministic pipeline (dry-run)"
rm -rf "$OUT"
python3 -I .agents/skills/_sciforge_common/sciforge.py pipeline \
  --papers tests/fixtures/papers_demo.json --out "$OUT" --dry-run >/dev/null
python3 - "$OUT" <<'PY'
import json, sys
d = json.load(open(sys.argv[1] + "/RUN_SUMMARY.json"))
idea = d["stages"]["idea"]
print(f"roots={idea['roots']} promoted={idea['promoted']} final={idea['final']} "
      f"critic={d['stages']['critic']['verdict']}")
assert idea["final"] in (1, 2, 3)
assert d["stages"]["evidence"]["limitations"] > 0
assert d["stages"]["matches"]["matches"] > 0
assert d["stages"]["critic"]["verdict"] == "PASS"
dag = json.load(open(sys.argv[1] + "/refine-logs/IDEA_DAG.json"))
assert dag["language"] == "en"
for node in dag["idea_dag"]["nodes"]:
    assert len(node.get("evidence_spans", [])) >= 2
PY

log "bilingual deterministic pipeline (Chinese)"
OUT_ZH="${OUT}_zh"
rm -rf "$OUT_ZH"
python3 -I .agents/skills/_sciforge_common/sciforge.py pipeline \
  --papers tests/fixtures/papers_demo.json --out "$OUT_ZH" --dry-run \
  --direction "面向长上下文线性注意力的高效推理与状态稳定性" >/dev/null
python3 - "$OUT_ZH" <<'PY'
import json, sys
d = json.load(open(sys.argv[1] + "/refine-logs/IDEA_DAG.json"))
assert d["language"] == "zh"
idea = d["stages"]["idea"] if "stages" in d else None
nodes = d["idea_dag"]["nodes"]
assert any(n.get("localized", {}).get("idea_title") for n in nodes)
print("language=zh localized=ok")
PY

log "claim consistency"
python3 -I scripts/check_claims.py

log "PASS (CPU-only)"
echo "artifacts: $OUT"