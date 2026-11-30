#!/usr/bin/env python3
"""Merge the per-config concurrency sweeps into one artifact + markdown report.

Reads  reports/experiments/_conc_cap8.json  and  _conc_cap16.json
Writes reports/experiments/conc_sweep.json
       reports/experiments/CONC_SWEEP.md
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/experiments"


def load(label: str) -> dict:
    """Parse the sweep output.

    Older runs printed progress lines to stdout before the JSON; strip anything
    before the first '{' so both layouts load.
    """
    raw = (OUT / f"_conc_{label}.json").read_text(encoding="utf-8")
    return json.loads(raw[raw.index("{"):])


def main() -> int:
    cap8, cap16 = load("cap8"), load("cap16")
    rows = {}
    for cfg in (cap8, cap16):
        for r in cfg["rows"]:
            rows.setdefault(r["concurrency"], {})[cfg["label"]] = {
                "aggregate_tok_s_median": r["aggregate_tok_s_median"],
                "aggregate_tok_s_runs": r["aggregate_tok_s_runs"],
                "min": r["aggregate_tok_s_min"],
                "max": r["aggregate_tok_s_max"],
                "failed_total": r["failed_total"],
            }

    artifact = {
        "schema_version": "1.0",
        "experiment": "http concurrency sweep 1/2/4/8/16",
        "model": "save_path_app_idea/hf_export",
        "device": "npu:0",
        "method": cap8["method"],
        "prompt_tokens": cap8["prompt_tokens"],
        "max_tokens": cap8["max_tokens"],
        "repeats": cap8["repeats"],
        "prompt": cap8["prompt"],
        "server_health": {"cap8": cap8["server_health"],
                          "cap16": cap16["server_health"]},
        "points": {str(k): v for k, v in sorted(rows.items())},
        "raw": {"cap8": cap8, "cap16": cap16},
    }
    (OUT / "conc_sweep.json").write_text(
        json.dumps(artifact, indent=1, ensure_ascii=False), encoding="utf-8")

    h8 = cap8["server_health"]
    L = []
    A = L.append
    A("# HTTP 并发扩展性实测（1 / 2 / 4 / 8 / 16）\n")
    A(f"模型 `save_path_app_idea/hf_export`，`{h8['dtype']}`，GDN "
      f"`{h8['gdn_impl']}`，conv1d `{h8['conv_impl']}`，attn sdpa，MTP off，"
      f"单卡 `npu:0`。\n")
    A(f"口径与部署选型一致：prompt {cap8['prompt_tokens']} token"
      f"（含 chat template，raw 15）、{cap8['max_tokens']} 输出 token、"
      f"temperature 0、每档先发一次不计时预热请求再计时，"
      f"共 {cap8['repeats']} 轮取中位数。"
      f"方法取自 `.agents/skills/qwen35-ascend-migrate/scripts/deploy.py` 的 "
      f"`bench()`，仅新增并发档位与多轮中位数。\n")
    A("| 并发 | 并发上限 8（选用） | 并发上限 16（未选用） | 差值 |")
    A("|---:|---:|---:|---:|")
    for c in sorted(rows):
        a = rows[c]["cap8"]["aggregate_tok_s_median"]
        b = rows[c]["cap16"]["aggregate_tok_s_median"]
        A(f"| c{c} | {a:.2f} | {b:.2f} | {a - b:+.2f} |")
    A("")
    A("单位 tok/s，HTTP 聚合吞吐。复现：\n")
    A("```bash")
    A("bash scripts/bench/conc_sweep.sh --repeats 3")
    A("```\n")
    A("## 读法\n")
    A("- c1/c2/c4/c8/c16 全部实测，无插值。")
    A("- **并发上限 8 在 c8 及以下每一档都不低于并发上限 16**；"
      "评测客户端最多只发 8 路，更宽的 admission 窗口在 c8 用不上。")
    A("- c16 一档：上限 8 的服务端会把多出的请求排队，上限 16 才能真正同时跑 16 路。"
      "两列在这一档不可直接当同一实验比较，PPT 上要么只画到 c8，要么把 c16 标注为"
      "「排队 vs 真并发」。")
    A("- 机理（为什么更宽的窗口反而更慢）**未单独验证**，不作普遍结论。\n")
    A("## 与既有产物的一致性\n")
    A("`reports/deployment/run-003/DEPLOYMENT.json` 的选型跑法是单轮、无中位数，"
      "本轮为 3 轮中位数，c1/c8 应在运行间噪声范围内一致。")
    A("`reports/migration/run-003/MIGRATION_REPORT.json` 的 `http_benchmark` "
      "是同一 prompt 同一输出长度，但只到 c8。\n")
    (OUT / "CONC_SWEEP.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote reports/experiments/conc_sweep.json")
    print("wrote reports/experiments/CONC_SWEEP.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
