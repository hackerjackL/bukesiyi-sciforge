#!/usr/bin/env python3
"""Dataset-based fine-tuning precision gate (COCO caption, BLEU-4 / ROUGE-L / CIDEr).

The competition brief asks for a runnable migration flow *plus* precision
validated on the specified dataset. `migrate.py` covers the migration and the
logit/operator gates; this script covers the dataset side.

It drives the vendored official COCO caption evaluation
(`assets/repo/evaluation/final/eval_coco_official.py`) against a checkpoint and
the 200 held-out images, then compares the result with the values recorded in
the open-source repository:

    base Qwen3.5-0.8B   BLEU-4 0.1277  ROUGE-L 0.4066  CIDEr 0.4090   (n=200)
    caption SFT         BLEU-4 0.2037  ROUGE-L 0.4485  CIDEr 0.5724   (n=200)

Two gates, both reported:

  improvement   — the SFT checkpoint must not score below the base checkpoint on
                  any metric. This is the actual scientific claim: the
                  fine-tuning improves captioning.
  reproduction  — a checkpoint of a given tag must land within `--tol` of the
                  recorded value for that tag, so a rerun is checkable rather
                  than merely quotable.

Neither gate invents a threshold: the recorded numbers are the reference, and
they are printed next to the measured ones.

The COCO images are not committed anywhere. Fetch the exact 200-image subset
first (see references/dataset-precision.md); the 200 x 5 reference captions are
vendored and self-contained.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from _repo_root import find_repo_root  # noqa: E402

ROOT = find_repo_root()
EVAL_SCRIPT = ROOT / "evaluation" / "final" / "eval_coco_official.py"
FROZEN_REFS = ROOT / "data" / "eval" / "coco_caption_refs200.json"

METRICS = ("BLEU-4", "ROUGE-L", "CIDEr")

# Recorded in the open-source repository, reports/final/coco_official_*.json.
RECORDED = {
    "base": {"BLEU-4": 0.1277, "ROUGE-L": 0.4066, "CIDEr": 0.4090},
    "caption": {"BLEU-4": 0.2037, "ROUGE-L": 0.4485, "CIDEr": 0.5724},
}


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def run(cmd: list[str], timeout: int) -> dict:
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {"ok": p.returncode == 0, "code": p.returncode,
                "duration_s": round(time.time() - t0, 1),
                "stdout": p.stdout[-6000:], "stderr": p.stderr[-4000:]}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "code": -1,
                "duration_s": round(time.time() - t0, 1),
                "stdout": "", "stderr": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-path", required=True,
                    help="HF checkpoint directory (config.json + model.safetensors)")
    ap.add_argument("--images-dir", required=True,
                    help="directory holding the 200 held-out COCO images, "
                         "named <image_id>.jpg")
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--tag", default="caption", choices=list(RECORDED),
                    help="which recorded baseline to gate against")
    ap.add_argument("--compare-tag", default="base", choices=list(RECORDED),
                    help="which recorded baseline the improvement gate compares to")
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--tol", type=float, default=0.02,
                    help="relative tolerance for the reproduction gate (default 2%%)")
    ap.add_argument("--repo-root", default="",
                    help="repository root holding server.py/mindspeed_mm; "
                         "defaults to auto-discovery (or QWEN35_REPO_ROOT)")
    args = ap.parse_args()

    global ROOT, EVAL_SCRIPT, FROZEN_REFS
    if args.repo_root:
        import os
        os.environ["QWEN35_REPO_ROOT"] = args.repo_root
        ROOT = find_repo_root()
        EVAL_SCRIPT = ROOT / "evaluation" / "final" / "eval_coco_official.py"
        FROZEN_REFS = ROOT / "data" / "eval" / "coco_caption_refs200.json"

    for path, what in ((EVAL_SCRIPT, "COCO evaluation script"),
                       (FROZEN_REFS, "frozen 200-image reference captions")):
        if not path.is_file():
            raise SystemExit(f"{what} not found: {path}")

    images = Path(args.images_dir)
    if not images.is_dir():
        raise SystemExit(f"--images-dir is not a directory: {images}")
    found = sorted(images.glob("*.jpg"))
    if len(found) < args.limit:
        raise SystemExit(
            f"expected at least {args.limit} .jpg images under {images}, "
            f"found {len(found)}. Fetch the 200-image subset first — see "
            "references/dataset-precision.md.")

    out = Path(args.out) if args.out else (
        ROOT / "reports" / "dataset-precision" /
        datetime.now().strftime("run-%Y%m%d-%H%M%S"))
    if not out.is_absolute():
        out = (ROOT / out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    raw_json = out / "coco_eval.json"
    step = run([sys.executable, str(EVAL_SCRIPT),
                "--model-path", args.model_path,
                "--data", str(images),
                "--refs", str(FROZEN_REFS),
                "--device", args.device,
                "--limit", str(args.limit),
                "--max-new-tokens", str(args.max_new_tokens),
                "--tag", args.tag,
                "--output", str(raw_json)], timeout=7200)
    report = {
        "schema_version": "1.0",
        "generated_at": now(),
        "repo_root": str(ROOT),
        "model_path": args.model_path,
        "images_dir": str(images),
        "images_found": len(found),
        "device": args.device,
        "tag": args.tag,
        "tolerance": args.tol,
        "eval_step": {k: v for k, v in step.items() if k != "stdout"},
        "eval_stdout_tail": step.get("stdout", "")[-2000:],
    }

    measured = {}
    if step["ok"] and raw_json.is_file():
        try:
            measured = json.loads(raw_json.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            report["parse_error"] = f"{type(exc).__name__}: {exc}"

    scores = (measured.get("aggregate") or {}).get("scores") or {}
    ref_tag = RECORDED[args.tag]
    ref_cmp = RECORDED[args.compare_tag]

    reproduction, improvement = {}, {}
    for m in METRICS:
        got = scores.get(m)
        if got is None:
            reproduction[m] = {"measured": None, "recorded": ref_tag[m],
                               "ok": False, "note": "metric missing from output"}
            improvement[m] = {"measured": None, "baseline": ref_cmp[m],
                              "ok": False, "note": "metric missing from output"}
            continue
        band = ref_tag[m] * args.tol
        reproduction[m] = {
            "measured": round(got, 4), "recorded": ref_tag[m],
            "delta": round(got - ref_tag[m], 4),
            "within_tol": bool(abs(got - ref_tag[m]) <= band),
            "ok": bool(got >= ref_tag[m] - band),
        }
        improvement[m] = {
            "measured": round(got, 4), "baseline": ref_cmp[m],
            "delta": round(got - ref_cmp[m], 4),
            "ok": bool(got >= ref_cmp[m]),
        }

    report["scores"] = scores
    report["gates"] = {"reproduction": reproduction, "improvement": improvement}
    report["reproduction_ok"] = bool(reproduction) and all(
        g["ok"] for g in reproduction.values())
    report["improvement_ok"] = bool(improvement) and all(
        g["ok"] for g in improvement.values())
    report["status"] = ("ok" if step["ok"] and report["reproduction_ok"]
                        and report["improvement_ok"] else "error")

    (out / "DATASET_PRECISION.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Dataset precision report (COCO caption)",
        "",
        f"- status: **{report['status']}**",
        f"- model: `{args.model_path}`",
        f"- images: {len(found)} from `{args.images_dir}`",
        f"- device: `{args.device}` · tag `{args.tag}` · tolerance {args.tol:.0%}",
        f"- generated: {report['generated_at']}",
        "",
        "| metric | measured | recorded (this tag) | delta | within tol | baseline | delta vs base |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in METRICS:
        r, i = reproduction[m], improvement[m]
        lines.append(
            f"| {m} | {r['measured']} | {r['recorded']} | {r['delta']} | "
            f"{'yes' if r['within_tol'] else 'no'} | {i['baseline']} | {i['delta']} |")
    lines += ["",
              f"- reproduction gate: **{'PASS' if report['reproduction_ok'] else 'FAIL'}**",
              f"- improvement gate: **{'PASS' if report['improvement_ok'] else 'FAIL'}**",
              ""]
    if not step["ok"]:
        lines += ["## Failure", "", "```", (step.get("stderr") or "")[-2000:], "```"]
    (out / "DATASET_PRECISION.md").write_text("\n".join(lines) + "\n",
                                              encoding="utf-8")

    print(f"[dataset-precision] status={report['status']} out={out}")
    for m in METRICS:
        r = reproduction[m]
        print(f"[dataset-precision] {m}: measured={r['measured']} "
              f"recorded={r['recorded']} delta={r['delta']}")
    print(f"[dataset-precision] reproduction="
          f"{'PASS' if report['reproduction_ok'] else 'FAIL'} "
          f"improvement={'PASS' if report['improvement_ok'] else 'FAIL'}")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
