# Repository publication

Two publications exist and serve different purposes:

| Publication | URL | Purpose |
|---|---|---|
| **This repository (award open-source)** | <https://gitcode.com/GewisLab/bukesiyi-sciforge> | 获奖作品开源，按「赛队名 + 作品名」命名。代码 + Skill + 复现脚本 + 原始指标。模型权重与大数据集不进入仓库。 |
| Development repository | <https://atomgit.com/GewisLab/qwen3_5_0.8B_ascend> | 开发与归档仓，`main` 为可审计的最终交付。 |

Branch: `main` on both.

The `main` branch is the auditable, versionless publication.

## Open-source submission to the CANN community repo

The competition Skill is also archived in the CANN community competition
repository:

- Target: `gitcode.com/cann/cann-ops-competitions`
- Path: `01_official/harness-challenge-2026/{TeamName}/{SkillName}/`
- That repository accepts **only the Skill folder** (`SKILL.md` + the scripts
  and references it needs); model weights and datasets are documented, not
  committed. `.agents/skills/qwen35-ascend-migrate/` is relocatable, so it can
  be copied there unchanged.
