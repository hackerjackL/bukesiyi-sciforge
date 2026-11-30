#!/usr/bin/env python3
"""Generate the small evidence charts embedded in the submission PDFs."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 160})

# 1. End-to-end training A/B
d = json.loads((ROOT / "reports/experiments/training_gdn_triton_vs_eager.json").read_text())["rows"]
t = next(x for x in d if x["name"] == "triton")
e = next(x for x in d if x["name"] == "eager")
def main() -> None:
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ax.bar(["Triton GDN", "eager GDN"], [t["step_ms_median"], e["step_ms_median"]],
           color=["#34d399", "#94a3b8"])
    for i, v in enumerate([t["step_ms_median"], e["step_ms_median"]]):
        ax.text(i, v * 1.02, f"{v:.0f} ms", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("steady step median (ms)")
    ax.set_title(f"End-to-end training A/B: {e['step_ms_median']/t['step_ms_median']:.2f}x")
    fig.tight_layout(); fig.savefig(OUT / "training_ab.png"); plt.close(fig)

    # 2. HTTP concurrency scaling + concurrency-cap selection.
    # Both panels come from reproducible runs: migration run-003 (client
    # concurrency 1/4/8 on one server) and deployment run-003 (the
    # max_batch_size selection sweep).
    mig = json.loads((ROOT / "reports/migration/run-003/MIGRATION_REPORT.json").read_text())
    rows = next(s for s in mig["steps"] if s["name"] == "http_benchmark")["results"]
    dep = json.loads((ROOT / "reports/deployment/run-003/DEPLOYMENT.json").read_text())
    caps = {r["config"]["max_batch_size"]: r for r in dep["tuning"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 2.9))
    xs = [r["concurrency"] for r in rows]; ys = [r["aggregate_tok_s"] for r in rows]
    ax1.plot(xs, ys, marker="o", color="#60a5fa")
    for x, y in zip(xs, ys):
        ax1.text(x, y + 8, f"{y:.0f}", ha="center", fontsize=8)
    ax1.set_xscale("log", base=2); ax1.set_xticks(xs); ax1.set_xticklabels(xs)
    ax1.set_xlabel("concurrent requests"); ax1.set_ylabel("aggregate output tok/s")
    ax1.set_title("server.py HTTP scaling (migration run-003, bf16/Triton)")

    labels = [f"cap={c}" for c in (8, 16)]
    c1 = [caps[c]["bench_c1"]["aggregate_tok_s"] for c in (8, 16)]
    c8 = [caps[c]["bench_c8"]["aggregate_tok_s"] for c in (8, 16)]
    w = 0.36
    ax2.bar([i - w/2 for i in range(2)], c1, w, label="1 request", color="#93c5fd")
    ax2.bar([i + w/2 for i in range(2)], c8, w, label="8 requests", color="#2563eb")
    for i, v in enumerate(c1):
        ax2.text(i - w/2, v + 5, f"{v:.0f}", ha="center", fontsize=8)
    for i, v in enumerate(c8):
        ax2.text(i + w/2, v + 5, f"{v:.0f}", ha="center", fontsize=8)
    ax2.set_xticks(range(2)); ax2.set_xticklabels(labels)
    ax2.set_ylabel("aggregate output tok/s"); ax2.legend(frameon=False, fontsize=8)
    ax2.set_title("concurrency-cap selection (deployment run-003)")
    fig.tight_layout(); fig.savefig(OUT / "batch_scaling.png"); plt.close(fig)

    # 3. Verifier held-out quality
    m = json.loads((ROOT / "reports/experiments/verifier_heldout_metrics.json").read_text())
    b = m["mechanical_baseline"]
    labels = ["pairwise", "top-1 (tie)", "top-3"]
    learned = [m["pairwise_acc"], m["top1_tie_acc"], m["top3_recall"]]
    mech = [b["pairwise_acc"], b["top1_tie_acc"], b["top3_recall"]]
    x = range(len(labels)); w = 0.36
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ax.bar([i - w/2 for i in x], learned, w, label="learned verifier", color="#34d399")
    ax.bar([i + w/2 for i in x], mech, w, label="mechanical", color="#94a3b8")
    for i, v in enumerate(learned):
        ax.text(i - w/2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    for i, v in enumerate(mech):
        ax.text(i + w/2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(list(x)); ax.set_xticklabels(labels); ax.set_ylim(0, 1.12)
    ax.set_ylabel("score"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Decision model, 25 held-out groups")
    fig.tight_layout(); fig.savefig(OUT / "verifier.png"); plt.close(fig)

    # 4. Long-context prefill
    # steady_state rows: the first sweep at each length pays a one-time JIT
    lc = json.loads((ROOT / "reports/experiments/long_context_prefill_bf16.json")
                    .read_text())["steady_state"]
    xs = [r["actual_tokens"] for r in lc]; ts = [r["secs"] for r in lc]
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ax.plot(xs, ts, marker="o", color="#a78bfa")
    for x, y in zip(xs, ts):
        ax.text(x, y + 1.5, f"{y:.1f}s", ha="center", fontsize=8)
    ax.set_xlabel("actual prompt tokens"); ax.set_ylabel("prefill time (s)")
    ax.set_title("250k prompt prefill on one Ascend 910")
    fig.tight_layout(); fig.savefig(OUT / "long_context.png"); plt.close(fig)
    print("wrote", OUT)



if __name__ == "__main__":
    main()