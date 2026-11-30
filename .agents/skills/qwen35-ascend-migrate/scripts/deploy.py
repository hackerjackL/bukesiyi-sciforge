#!/usr/bin/env python3
"""One-click Ascend deployment with a real configuration sweep.

Modes:
  --tune     start ephemeral servers for 3 configs, measure real c1/c8 throughput,
             choose the best, then start a persistent server with that config
  --status   check the persistent server recorded in DEPLOYMENT.json
  --stop     stop it

No mock metrics: every number comes from the repo's NPU `server.py` over HTTP.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:  # so `import _repo_root` works from any cwd
    sys.path.insert(0, str(HERE))
from _repo_root import find_repo_root  # noqa: E402

# Discovered, not assumed: the Skill folder can be checked out at any depth
# (.agents/skills/<Skill>/scripts, harness-challenge-2026/<Team>/<Skill>/scripts,
# ...), so parents[3] would point at the wrong directory.
ROOT = find_repo_root()
SERVER = ROOT / "server.py"
DEFAULT_OUT = ROOT / "reports" / "deployment" / "run-003"

# Checkpoints are deliberately not committed. First existing config.json wins.
DEFAULT_CHECKPOINTS = (
    "models/Qwen3.5-0.8B",
    "save_path_app_idea/hf_export",
)

CONFIGS = [
    {"name": "balanced", "max_batch_size": 8, "mtp": False},
    {"name": "throughput", "max_batch_size": 16, "mtp": False},
    {"name": "mtp", "max_batch_size": 8, "mtp": True},
]


def has_mtp_weights(model_path: Path) -> bool:
    """Only offer the MTP config when the checkpoint actually has mtp.* tensors."""
    weights = model_path / "model.safetensors"
    if not weights.is_file():
        return False
    try:
        from safetensors import safe_open
        with safe_open(str(weights), framework="pt") as handle:
            return any(str(k).startswith("mtp.") for k in handle.keys())
    except Exception:
        return False


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return int(port)


def load_env() -> dict:
    if os.environ.get("ASCEND_TOOLKIT_HOME"):
        return {"loaded": True, "source": "already-set"}
    script = Path("/usr/local/Ascend/ascend-toolkit/set_env.sh")
    if not script.is_file():
        return {"loaded": False, "source": None}
    p = subprocess.run(["bash", "-lc", f"source '{script}' >/dev/null 2>&1; env -0"],
                       capture_output=True, timeout=20)
    if p.returncode != 0:
        return {"loaded": False, "source": str(script)}
    for chunk in p.stdout.split(b"\0"):
        if b"=" in chunk:
            k, v = chunk.split(b"=", 1)
            os.environ.setdefault(k.decode(errors="ignore"), v.decode(errors="ignore"))
    return {"loaded": True, "source": str(script)}


def get_json(url: str, timeout: int = 120) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def post_json(url: str, payload: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def wait_health(base: str, proc: subprocess.Popen, timeout: int, log: Path) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            tail = log.read_text(errors="ignore")[-2000:] if log.exists() else ""
            raise RuntimeError(f"server exited before health:\n{tail}")
        try:
            return get_json(base + "/v1/models", timeout=3)
        except Exception:  # noqa: BLE001
            time.sleep(2)
    tail = log.read_text(errors="ignore")[-2000:] if log.exists() else ""
    raise RuntimeError(f"health timeout after {timeout}s\n{tail}")


def stop(pid: int) -> None:
    if not pid or not alive(pid):
        return
    try:
        os.kill(pid, signal.SIGTERM)
        for _ in range(20):
            if not alive(pid):
                return
            time.sleep(0.5)
    except OSError:
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


def chat(base: str, model: str, prompt: str, max_tokens: int) -> dict:
    t0 = time.time()
    data = post_json(base + "/v1/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": 0, "stream": False,
    })
    text = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
    usage = data.get("usage") or {}
    return {"text": text, "completion_tokens": usage.get("completion_tokens"),
            "latency_s": round(time.time() - t0, 3)}


def bench(base: str, model: str, concurrency: int, max_tokens: int = 32) -> dict:
    prompt = "Explain in one short paragraph why linear attention is useful for long context."
    # Warm up first: Triton JIT compilation on the first request would otherwise
    # land inside the throughput window. The cold cost is reported separately.
    cold = chat(base, model, prompt, max_tokens)
    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(chat, base, model, prompt, max_tokens) for _ in range(concurrency)]
        for fut in as_completed(futs):
            try:
                results.append(fut.result())
            except Exception as exc:  # noqa: BLE001
                results.append({"error": str(exc)[:200]})
    wall = time.time() - t0
    ok = [r for r in results if "error" not in r]
    toks = sum(int(r.get("completion_tokens") or 0) for r in ok)
    return {"concurrency": concurrency, "wall_s": round(wall, 3),
            "ok": len(ok), "failed": len(results) - len(ok),
            "output_tokens": toks,
            "aggregate_tok_s": round(toks / wall, 2) if wall else 0,
            "cold_first_request_s": cold.get("latency_s")}


def start_server(model_path: Path, device: str, port: int, cfg: dict,
                 out: Path, name: str) -> tuple[subprocess.Popen, Path, float, str, dict]:
    log = out / f"{name}.log"
    cmd = [sys.executable, str(SERVER), "--model-path", str(model_path),
           "--host", "127.0.0.1", "--port", str(port), "--device", device,
           "--max-model-len", "8192", "--max-batch-size", str(cfg["max_batch_size"])]
    if cfg.get("mtp"):
        cmd.append("--mtp")
    t0 = time.time()
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                                env=os.environ.copy())
        health = wait_health(f"http://127.0.0.1:{port}", proc, 600, log)
    load_s = round(time.time() - t0, 2)
    models = [m.get("id") for m in health.get("data", []) if m.get("id")]
    try:
        runtime = get_json(f"http://127.0.0.1:{port}/health", timeout=3)
    except Exception:
        runtime = {}
    return proc, log, load_s, models[0] if models else "qwen3.5-0.8b", runtime


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="")
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--port", type=int, default=18120)
    ap.add_argument("--repo-root", default="",
                    help="repository root holding server.py/mindspeed_mm; "
                         "defaults to auto-discovery (or QWEN35_REPO_ROOT)")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--stop", action="store_true")
    args = ap.parse_args()

    global ROOT, SERVER
    if args.repo_root:
        os.environ["QWEN35_REPO_ROOT"] = args.repo_root
        ROOT = find_repo_root()
        SERVER = ROOT / "server.py"
    if not SERVER.is_file():
        raise SystemExit(f"server.py not found under the repository root {ROOT}")

    env = load_env()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "DEPLOYMENT.json"

    if args.status or args.stop:
        if not state_path.is_file():
            print("no DEPLOYMENT.json; nothing deployed")
            return 2
        state = json.loads(state_path.read_text(encoding="utf-8"))
        pid = int(state.get("pid") or 0)
        if args.stop:
            stop(pid)
            state["status"] = "stopped"
            state["stopped_at"] = now()
            state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
            print(f"stopped pid={pid}")
            return 0
        ok = False
        try:
            get_json(f"http://127.0.0.1:{state['port']}/v1/models", timeout=3)
            ok = True
        except Exception:  # noqa: BLE001
            ok = False
        print(json.dumps({"pid": pid, "alive": alive(pid), "healthy": ok,
                          "port": state.get("port"), "config": state.get("best_config")},
                         ensure_ascii=False, indent=2))
        return 0 if ok else 1

    if not args.model_path:
        for rel in DEFAULT_CHECKPOINTS:
            if (ROOT / rel / "config.json").is_file():
                args.model_path = rel
                break
        else:
            raise SystemExit(
                "no --model-path given and none of the default checkpoints "
                f"exist under {ROOT}: {', '.join(DEFAULT_CHECKPOINTS)}.\n"
                "Model weights are not committed to this repository; download a "
                "Qwen3.5-0.8B HF checkpoint first and pass --model-path.")
    model_path = Path(args.model_path).resolve()
    configs = CONFIGS if args.tune else CONFIGS[:1]
    if not has_mtp_weights(model_path):
        configs = [c for c in configs if not c.get("mtp")]
    results = []
    best = None
    for cfg in configs:
        port = free_port()
        name = cfg["name"]
        proc = None
        try:
            proc, log, load_s, model_id, runtime = start_server(
                model_path, args.device, port, cfg, out, name)
            smoke = chat(f"http://127.0.0.1:{port}", model_id, "Reply with: ready", 8)
            b1 = bench(f"http://127.0.0.1:{port}", model_id, 1)
            b8 = bench(f"http://127.0.0.1:{port}", model_id, 8)
            mtp_state = runtime.get("mtp") or {}
            mtp_ok = (not cfg.get("mtp")) or bool(mtp_state.get("enabled"))
            row = {"config": cfg, "port": port, "load_s": load_s,
                   "model_id": model_id, "dtype": runtime.get("dtype"),
                   "gdn_impl": runtime.get("gdn_impl"),
                   "conv_impl": runtime.get("conv_impl"),
                   "mtp": mtp_state,
                   "smoke": smoke, "bench_c1": b1, "bench_c8": b8,
                   "log": str(log), "status": "ok" if mtp_ok else "mtp_unavailable"}
            row["score"] = b8["aggregate_tok_s"] if mtp_ok else None
            results.append(row)
            if mtp_ok and (best is None or row["score"] > best["score"]):
                best = row
        except Exception as exc:  # noqa: BLE001
            results.append({"config": cfg, "status": "error",
                            "error": f"{type(exc).__name__}: {exc}"})
        finally:
            if proc is not None:
                stop(proc.pid)

    if not best:
        report = {"generated_at": now(), "status": "error", "results": results}
        state_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1

    # Persistent deployment with the best measured config.
    deploy_proc, deploy_log, load_s, model_id, deploy_runtime = start_server(
        model_path, args.device, args.port, best["config"], out, "deployed")
    state = {
        "schema_version": "1.0",
        "generated_at": now(),
        "status": "running" if alive(deploy_proc.pid) else "error",
        "pid": deploy_proc.pid,
        "port": args.port,
        "model_path": str(model_path),
        "model_id": model_id,
        "device": args.device,
        "dtype": deploy_runtime.get("dtype"),
        "gdn_impl": deploy_runtime.get("gdn_impl"),
        "conv_impl": deploy_runtime.get("conv_impl"),
        "mtp": deploy_runtime.get("mtp") or {},
        "best_config": best["config"],
        "load_s": load_s,
        "server_log": str(deploy_log),
        "tuning": results,
        "health": {"ok": True, "checked_at": now()},
        "note": ("Selected by real c8 aggregate tok/s among configs whose requested "
                 "runtime features actually loaded (MTP is rejected if the export "
                 "has no mtp.* weights). The server is left running; use --status / --stop."),
    }
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [
        "# Ascend deployment",
        "",
        f"- status: **{state['status']}**",
        f"- pid: `{state['pid']}` · port `{state['port']}`",
        f"- model: `{model_path}`",
        f"- best config: `{best['config']}`",
        f"- load: {load_s} s",
        "",
        "| config | c1 tok/s | c8 tok/s | load s | status |",
        "|---|---:|---:|---:|---|",
    ]
    for r in results:
        md.append(f"| {r.get('config', {}).get('name', '?')} | "
                  f"{r.get('bench_c1', {}).get('aggregate_tok_s', '—')} | "
                  f"{r.get('bench_c8', {}).get('aggregate_tok_s', '—')} | "
                  f"{r.get('load_s', '—')} | {r.get('status')} |")
    (out / "DEPLOYMENT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"status": state["status"], "pid": state["pid"],
                      "port": state["port"], "best": best["config"],
                      "out": str(out)}, ensure_ascii=False, indent=2))
    return 0 if state["status"] == "running" else 1


if __name__ == "__main__":
    raise SystemExit(main())
