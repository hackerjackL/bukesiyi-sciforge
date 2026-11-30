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
