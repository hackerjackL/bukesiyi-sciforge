#!/usr/bin/env python3
"""Small controlled sweep of FSDP2 / batch settings.

Each config is a 30-iteration run on the SFT mix; the script records the steady
step time (drop first 5), loss, and peak reserved HBM.  It does not change the
base config on disk; temp YAMLs live under /tmp.

Usage:
    python3 scripts/bench/sweep_train.py [--iters 30] [--nproc 2]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "scenario/agentic/finetune_agentic.yaml"
OUT = ROOT / "reports/experiments/training_fsdp_sweep.json"


def set_yaml(s: str, key: str, value: str) -> str:
    # only replace an existing scalar line, preserving indentation
    pat = re.compile(rf"^(\s*){re.escape(key)}:\s*.*$", re.M)
    if not pat.search(s):
        raise KeyError(key)
    return pat.sub(rf"\g<1>{key}: {value}", s, count=1)


def run_cfg(name, edits, iters, nproc):
    s = BASE.read_text(encoding="utf-8")
    s = set_yaml(s, "train_iters", str(iters))
    s = set_yaml(s, "save_interval", "1000")
    s = set_yaml(s, "max_samples", "256")
    s = set_yaml(s, "save", f"./save_path_sweep_{name}")
    s = set_yaml(s, "cache_dir", f"./cache_dir_sweep_{name}/")
    for k, v in edits.items():
        s = set_yaml(s, k, str(v))
    tmp = Path(tempfile.mkdtemp(prefix=f"sweep_{name}_")) / "cfg.yaml"
    tmp.write_text(s, encoding="utf-8")
    log = ROOT / f"logs/sweep_{name}.log"
    cmd = ["torchrun", "--nproc_per_node", str(nproc), "--master_port", "6020",
           "mindspeed_mm/fsdp/train/trainer.py", str(tmp)]
    print(f"[sweep] {name}: {edits}", flush=True)
    with log.open("w") as f:
        subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                       check=False, timeout=1800)
    text = log.read_text(encoding="utf-8", errors="ignore")
    ts = [float(x) for x in re.findall(
        r"iteration\s+\d+/\s+\d+.*?elapsed time per iteration \(ms\):\s*([0-9.]+)", text)]
    losses = [float(x) for x in re.findall(
        r"iteration\s+\d+/\s+\d+.*?loss:\s*([0-9.]+)", text)]
    mem = re.findall(r"max reserved:\s*([0-9.]+)", text)
    steady = ts[5:] if len(ts) > 5 else ts
    return {"name": name, "edits": edits, "iters": len(ts),
            "step_ms_mean": round(statistics.mean(steady), 1) if steady else None,
            "step_ms_median": round(statistics.median(steady), 1) if steady else None,
            "loss_first": losses[0] if losses else None,
            "loss_last": losses[-1] if losses else None,
            "max_reserved_mb": float(mem[-1]) if mem else None,
            "log": str(log)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--nproc", type=int, default=2)
    args = ap.parse_args()
    configs = [
        ("base", {}),
        ("mbs8", {"micro_batch_size": 8}),
        ("ga2", {"gradient_accumulation_steps": 2}),
        ("prefetch_f0", {"num_to_forward_prefetch": 0}),
        ("prefetch_f2", {"num_to_forward_prefetch": 2}),
        ("prefetch_b0", {"num_to_backward_prefetch": 0}),
        ("offload_off", {"enable_activation_offload": False}),
    ]
    rows = [run_cfg(n, e, args.iters, args.nproc) for n, e in configs]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"base_config": str(BASE), "rows": rows}, indent=2),
                   encoding="utf-8")
    print(json.dumps(rows, indent=2))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())