#!/usr/bin/env python3
"""End-to-end training A/B: Triton GDN/conv1d vs eager.

Runs the same 60 iterations on the same 2-chip host and reports steady step
time and loss.  This is the end-to-end counterpart to the kernel benchmark.
"""
from __future__ import annotations
import argparse, json, re, statistics, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "scenario/agentic/finetune_agentic.yaml"


def run(name, eager, iters=60):
    s = BASE.read_text(encoding="utf-8")
    s = re.sub(r"^(\s*)train_iters: .*$", rf"\g<1>train_iters: {iters}", s, flags=re.M)
    s = re.sub(r"^(\s*)max_samples: .*$", r"\g<1>max_samples: 512", s, flags=re.M)
    s = re.sub(r"^(\s*)save_interval: .*$", r"\g<1>save_interval: 60", s, flags=re.M)
    s = re.sub(r"^(\s*)save: .*$", rf"\g<1>save: ./save_path_ab_{name}", s, flags=re.M)
    s = re.sub(r"^(\s*)cache_dir: .*$", rf"\g<1>cache_dir: ./cache_dir_ab_{name}/", s, flags=re.M)
    if eager:
        s = re.sub(r"^(\s*)gdn_implementation: .*$", r"\g<1>gdn_implementation: eager", s, flags=re.M)
        s = re.sub(r"^(\s*)causal_conv1d_implementation: .*$", r"\g<1>causal_conv1d_implementation: eager", s, flags=re.M)
        s = re.sub(r"^(\s*)skip_gdn_recompute: .*$", r"\g<1>skip_gdn_recompute: false", s, flags=re.M)
        s = re.sub(r"^(\s*)skip_flash_attn_recompute: .*$", r"\g<1>skip_flash_attn_recompute: false", s, flags=re.M)
    cfg = Path(tempfile.mkdtemp(prefix=f"ab_{name}_")) / "cfg.yaml"
    cfg.write_text(s, encoding="utf-8")
    log = ROOT / f"logs/ab_{name}.log"
    cmd = ["torchrun", "--nproc_per_node", "2", "--master_port", "6030",
           "mindspeed_mm/fsdp/train/trainer.py", str(cfg)]
    print(f"[ab] {name} eager={eager}", flush=True)
    with log.open("w") as f:
        subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                       timeout=3600, check=False)
    text = log.read_text(errors="ignore")
    ts = [float(x) for x in re.findall(
        r"iteration\s+\d+/\s+\d+.*?elapsed time per iteration \(ms\):\s*([0-9.]+)", text)]
    losses = [float(x) for x in re.findall(
        r"iteration\s+\d+/\s+\d+.*?loss:\s*([0-9.]+)", text)]
    steady = ts[10:] if len(ts) > 10 else ts
    return {"name": name, "eager": eager, "iters": len(ts),
            "step_ms_median": round(statistics.median(steady), 1) if steady else None,
            "step_ms_mean": round(statistics.mean(steady), 1) if steady else None,
            "loss_first": losses[0] if losses else None,
            "loss_last": losses[-1] if losses else None,
            "log": str(log)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--out", default=str(ROOT / "reports/experiments/training_gdn_triton_vs_eager.json"))
    ap.add_argument("--dry-run", action="store_true",
                    help="print the two generated configs without training")
    args = ap.parse_args()

    if args.dry_run:
        for name, eager in (("triton", False), ("eager", True)):
            print(f"--- {name} (eager={eager}) ---")
        return 0

    rows = [run("triton", False, args.iters), run("eager", True, args.iters)]
    # Never write a null-filled artifact: if either side produced no iterations
    # (torchrun missing, config broken, ...) fail loudly instead of overwriting
    # the recorded measurement with zeros.
    for r in rows:
        if not r.get("iters"):
            print(f"ERROR: {r['name']} side produced no iterations "
                  f"(see {r['log']}); artifact left untouched", file=sys.stderr)
            return 1
    rows.append({"speedup_eager_over_triton": round(
        rows[1]["step_ms_median"] / rows[0]["step_ms_median"], 2)})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"config": f"6586 mix, 2k, mbs4/GBS8, {args.iters} iters", "rows": rows},
        indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
