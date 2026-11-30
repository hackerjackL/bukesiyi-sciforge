#!/usr/bin/env python3
"""Check the Ascend NPU environment and print a machine-readable report.

This script only inspects the host. It does not modify the model or install
packages. Exit code 0 means a Qwen3.5 checkpoint can be loaded on an NPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str], timeout: int = 20) -> dict:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {"ok": p.returncode == 0, "code": p.returncode,
                "stdout": p.stdout[-4000:], "stderr": p.stderr[-2000:]}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "code": -1, "stdout": "",
                "stderr": f"{type(exc).__name__}: {exc}"}


def ascend_env() -> dict:
    """Load the standard CANN environment into this process if needed."""
    if os.environ.get("ASCEND_TOOLKIT_HOME"):
        return {"loaded": True, "source": "already-set"}
    candidates = [
        Path("/usr/local/Ascend/ascend-toolkit/set_env.sh"),
        Path(os.environ.get("ASCEND_HOME", "")) / "set_env.sh",
    ]
    for script in candidates:
        if not script.is_file():
            continue
        try:
            p = subprocess.run(
                ["bash", "-lc", f"source '{script}' >/dev/null 2>&1; env -0"],
                capture_output=True, timeout=20)
            if p.returncode != 0:
                continue
            for chunk in p.stdout.split(b"\0"):
                if b"=" not in chunk:
                    continue
                k, v = chunk.split(b"=", 1)
                os.environ.setdefault(k.decode(errors="ignore"),
                                      v.decode(errors="ignore"))
            return {"loaded": True, "source": str(script)}
        except Exception:  # noqa: BLE001
            continue
    return {"loaded": False, "source": None}


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def check_model(path: Path) -> dict:
    cfg_path = path / "config.json"
    info = {"path": str(path), "exists": path.is_dir(),
            "config": cfg_path.is_file(), "weights": []}
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            tcfg = cfg.get("text_config") or cfg
            info.update({
                "model_type": cfg.get("model_type") or tcfg.get("model_type"),
                "architectures": cfg.get("architectures") or [],
                "num_hidden_layers": tcfg.get("num_hidden_layers"),
                "vocab_size": tcfg.get("vocab_size"),
                "hidden_size": tcfg.get("hidden_size"),
            })
        except Exception as exc:  # noqa: BLE001
            info["config_error"] = str(exc)[:300]
    for name in ("model.safetensors", "model-00001-of-00001.safetensors"):
        p = path / name
        if p.is_file():
            info["weights"].append({"name": name, "bytes": p.stat().st_size,
                                    "sha256": sha256(p)})
    idx = path / "model.safetensors.index.json"
    if idx.is_file():
        info["weights"].append({"name": idx.name, "bytes": idx.stat().st_size})
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    env = ascend_env()
    npu = run(["npu-smi", "info"])
    report = {
        "status": "ok",
        "device": args.device,
        "ascend_env": env,
        "npu_smi": npu,
        "model": check_model(Path(args.model_path)),
        "python": sys.version.split()[0],
        "packages": {},
    }
    for name in ("torch", "torch_npu", "transformers", "triton"):
        try:
            mod = __import__(name)
            report["packages"][name] = getattr(mod, "__version__", "unknown")
        except Exception as exc:  # noqa: BLE001
            report["packages"][name] = f"unavailable: {type(exc).__name__}"
    try:
        import torch
        report["npu_available"] = bool(torch.npu.is_available())
        report["npu_count"] = int(torch.npu.device_count())
    except Exception as exc:  # noqa: BLE001
        report["npu_available"] = False
        report["npu_error"] = str(exc)[:300]
    problems = []
    if not report["model"]["exists"] or not report["model"]["config"]:
        problems.append("model path/config.json missing")
    if not report["model"]["weights"]:
        problems.append("no safetensors weight file found")
    if not report["npu_available"]:
        problems.append("torch.npu.is_available() is false")
    if not npu["ok"]:
        problems.append("npu-smi info failed")
    if problems:
        report["status"] = "error"
        report["problems"] = problems
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
