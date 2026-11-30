#!/usr/bin/env bash
# Build the submission PDFs from the canonical Markdown sources.
# Requires xelatex + pypandoc-binary (or a pandoc on PATH).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
OUT="$ROOT/submission"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$OUT"

PANDOC=${PANDOC:-}
if [ -z "$PANDOC" ]; then
  if command -v pandoc >/dev/null 2>&1; then
    PANDOC=$(command -v pandoc)
  else
    PANDOC=$(python3 -I -c "import pypandoc;print(pypandoc.get_pandoc_path())")
  fi
fi

render() { # src dst
  local src=$1
  local dst=$2
  local tmp="$TMP/$(basename "$src")"
  # Fandol lacks U+6607 (昇); use "Ascend" in the PDF rendering only.  Keep the
  # Markdown sources untouched so the repo text remains Chinese.
  sed -e 's/昇腾/Ascend/g' -e 's/昇/Ascend/g' \
      -e 's/≥/>=/g' -e 's/≤/<=/g' -e 's/≈/~/g' -e 's/✅/[OK]/g' \
      "$src" > "$tmp"
  "$PANDOC" "$tmp" -o "$dst" \
    --pdf-engine=xelatex \
    -V CJKmainfont=FandolSong \
    -V geometry:margin=1.8cm \
    -V colorlinks=true \
    --columns=110
  echo "[pdf] $dst"
}

render docs/SUBMISSION_README.md "$OUT/README.pdf"
render reports/PRECISION_REPORT.md "$OUT/precision_report.pdf"
render reports/PERFORMANCE_REPORT.md "$OUT/performance_report.pdf"
cp docs/proposal/proposal.pdf "$OUT/proposal.pdf"
cp reports/final/FINAL_REPORT.pdf "$OUT/technical_summary.pdf"

cat > "$OUT/CHECKLIST.md" <<'EOF'
# Submission checklist

| Official item | File | Status |
|---|---|---|
| README（环境/启动/结构/仓库） | README.pdf | built |
| 精度分析报告（精度对齐） | precision_report.pdf | built |
| 性能测试报告（优化点+收益） | performance_report.pdf | built |
| 项目创意书 | proposal.pdf | built |
| 技术总结（可选） | technical_summary.pdf | built |
| 代码/模型/数据 | repo + Release `latest` (main weights) | see docs/REPRODUCE.md; COCO: `WITH_CAPTION=1 bash scripts/fetch_assets.sh` |
| 仓库 | https://atomgit.com/GewisLab/qwen3_5_0.8B_ascend | main |

Verify: `bash scripts/build_deliverables.sh && python3 scripts/check_claims.py`.
EOF

( cd "$OUT" && sha256sum *.pdf > SHA256SUMS )
echo "[pdf] $OUT/CHECKLIST.md"
cat "$OUT/SHA256SUMS"