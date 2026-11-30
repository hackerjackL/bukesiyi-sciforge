#!/usr/bin/env python3
"""Automated Qwen3.5 -> Ascend NPU migration and validation.

Steps (all real, no mocks):
  1. environment check (npu-smi, torch_npu, CANN, model files)
  2. start this repo's NPU inference server with the target checkpoint
  3. HTTP smoke test through the OpenAI-compatible endpoint
  4. optional operator correctness tests
  5. HTTP concurrency benchmark
  6. write MIGRATION_REPORT.json/.md with timings and raw outputs

The script does not train, quantize, or silently fall back to CPU. It fails
loudly if the NPU, checkpoint, or server is unavailable.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:  # so `import _repo_root` works from any cwd
    sys.path.insert(0, str(HERE))
from _repo_root import find_repo_root  # noqa: E402

# The Skill is relocatable, so the repository root is discovered rather than
# assumed: a fixed parents[N] silently points at the wrong directory as soon as
# the Skill folder is copied elsewhere (e.g.
# cann-ops-competitions/<Team>/<Skill>/scripts/), and every downstream path
# breaks. Override with --repo-root or QWEN35_REPO_ROOT.
ROOT = find_repo_root()
SERVER = ROOT / "server.py"
ALIGN_SCRIPT = ROOT / "evaluation" / "final" / "align_hf_logits.py"
OPERATOR_TESTS = ROOT / "tests" / "test_npu_operators.py"

# Checkpoints are deliberately not committed. First existing config.json wins.
DEFAULT_CHECKPOINTS = (
    "models/Qwen3.5-0.8B",
    "save_path_app_idea/hf_export",
)


def load_ascend_env() -> dict:
    """Load the standard CANN environment into this process if needed."""
    if os.environ.get("ASCEND_TOOLKIT_HOME"):
        return {"loaded": True, "source": "already-set"}
    for script in (Path("/usr/local/Ascend/ascend-toolkit/set_env.sh"),
                   Path(os.environ.get("ASCEND_HOME", "")) / "set_env.sh"):
        if not script.is_file():
            continue
        try:
            p = subprocess.run(["bash", "-lc",
                                f"source '{script}' >/dev/null 2>&1; env -0"],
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


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return int(port)


def http_json(url: str, payload: dict | None = None, timeout: int = 120) -> dict:
    data = None
    headers = {"Content-Type": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_health(base: str, pid: int, timeout_s: int, log_path: Path) -> dict:
    started = time.time()
    last = ""
    while time.time() - started < timeout_s:
        if pid and not process_alive(pid):
            tail = log_path.read_text(errors="ignore")[-2000:] if log_path.exists() else ""
            raise RuntimeError(f"server exited before health check:\n{tail}")
        try:
            data = http_json(base + "/v1/models", timeout=3)
            return {"ok": True, "waited_s": round(time.time() - started, 2),
                    "models": data.get("data", [])}
        except Exception as exc:  # noqa: BLE001
            last = str(exc)
            time.sleep(2)
    tail = log_path.read_text(errors="ignore")[-2000:] if log_path.exists() else ""
    raise RuntimeError(f"server health timeout after {timeout_s}s: {last}\n{tail}")


def process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def run_cmd(cmd: list[str], timeout: int) -> dict:
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                           timeout=timeout)
        return {"ok": p.returncode == 0, "code": p.returncode,
                "duration_s": round(time.time() - t0, 2),
                "stdout": p.stdout[-4000:], "stderr": p.stderr[-3000:]}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "code": -1, "duration_s": round(time.time() - t0, 2),
                "stdout": "", "stderr": f"{type(exc).__name__}: {exc}"}


def chat(base: str, model: str, prompt: str, max_tokens: int = 16) -> dict:
    t0 = time.time()
    data = http_json(base + "/v1/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }, timeout=300)
    text = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
    usage = data.get("usage") or {}
    return {"text": text,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "latency_s": round(time.time() - t0, 3)}


def benchmark(base: str, model: str, concurrency: int, max_tokens: int = 32) -> dict:
    prompt = "Explain in one short paragraph why linear attention is useful for long context."
    # Triton kernels are JIT-compiled on first use. A cold first request would put
    # tens of seconds of compile time inside the throughput window, so warm up
    # first and record the cold cost separately instead of hiding it.
    cold = chat(base, model, prompt, max_tokens)
    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = [ex.submit(chat, base, model, prompt, max_tokens)
                   for _ in range(concurrency)]
        for fut in as_completed(futures):
            try:
                results.append(fut.result())
            except Exception as exc:  # noqa: BLE001
                results.append({"error": str(exc)[:300]})
    wall = time.time() - t0
    out_tokens = sum(int(r.get("completion_tokens") or 0) for r in results)
    ok = [r for r in results if "error" not in r]
    return {
        "concurrency": concurrency,
        "wall_s": round(wall, 3),
        "requests_ok": len(ok),
        "requests_failed": len(results) - len(ok),
        "output_tokens": out_tokens,
        "aggregate_tok_s": round(out_tokens / wall, 2) if wall else 0,
        "per_request_latency_s": [r.get("latency_s") for r in results],
        "cold_first_request_s": cold.get("latency_s"),
    }


def tail(path: Path, n: int = 4000) -> str:
    return path.read_text(errors="ignore")[-n:] if path.exists() else ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="")
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--out", default="")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--repo-root", default="",
                    help="repository root holding server.py/mindspeed_mm; "
                         "defaults to auto-discovery (or QWEN35_REPO_ROOT)")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-batch-size", type=int, default=8)
    ap.add_argument("--load-timeout", type=int, default=600)
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--skip-align", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    global ROOT, SERVER, ALIGN_SCRIPT, OPERATOR_TESTS
    if args.repo_root:
        os.environ["QWEN35_REPO_ROOT"] = args.repo_root
        ROOT = find_repo_root()
        SERVER = ROOT / "server.py"
        ALIGN_SCRIPT = ROOT / "evaluation" / "final" / "align_hf_logits.py"
        OPERATOR_TESTS = ROOT / "tests" / "test_npu_operators.py"
    if not SERVER.is_file():
        raise SystemExit(f"server.py not found under the repository root {ROOT}")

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
    env_info = load_ascend_env()
    model_path = Path(args.model_path)
    if not model_path.is_absolute():
        model_path = (ROOT / model_path).resolve()
    out = Path(args.out) if args.out else (ROOT / "reports" / "migration" /
                                           datetime.now().strftime("run-%Y%m%d-%H%M%S"))
    if not out.is_absolute():
        out = (ROOT / out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "server.log"
    # The Skill folder can be a subtree of a larger checkout (or a standalone
    # copy), so never assume `git rev-parse` succeeds here.
    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
            text=True, timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001
        git_commit = None
    report = {
        "schema_version": "1.1",
        "generated_at": now(),
        "status": "running",
        "repo_root": str(ROOT),
        "model_path": str(model_path),
        "device": args.device,
        "out_dir": str(out),
        "ascend_env": env_info,
        "git_commit": git_commit,
        "skill_version": "1.2.0",
        "steps": [],
    }
    proc = None
    t_all = time.time()
    env_report = {}
    try:
        # 1. environment + model validation
        env_check = run_cmd([
            sys.executable, str(HERE / "check_env.py"),
            "--model-path", str(model_path), "--device", args.device, "--json",
        ], timeout=60)
        report["steps"].append({"name": "environment_and_model",
                                **env_check})
        # Parse the environment report even when the check failed: the whole
        # point of a loud failure is a report that says *why* it failed
        # (no npu-smi, no torch_npu, missing weights, ...). Without this the
        # failure section only carries "environment/model check failed".
        try:
            env_report = json.loads(env_check["stdout"])
            report["env"] = env_report
        except Exception:  # noqa: BLE001
            report["env_error"] = (env_check.get("stderr") or "")[-2000:]
        if not env_check["ok"]:
            problems = env_report.get("problems") or []
            detail = "; ".join(problems) if problems else (
                env_check.get("stderr") or "environment/model check failed")[-500:]
            raise RuntimeError(f"environment/model check failed: {detail}")

        # 2. write an explicit migration manifest (HF checkpoint -> Ascend path)
        manifest = {
            "schema_version": "1.0",
            "created_at": now(),
            "source_checkpoint": str(model_path),
            "target_device": args.device,
            "backend": "torch_npu",
            "dtype": "bf16",
            "attention_impl": "sdpa",
            "gdn_impl": "triton",
            "server": str(SERVER),
            "max_model_len": args.max_model_len,
            "max_batch_size": args.max_batch_size,
            "weight_sha256": [w.get("sha256") for w in
                              env_report.get("model", {}).get("weights", [])],
            "model_info": env_report.get("model", {}),
            "note": "The checkpoint is loaded through this repo's Ascend Qwen3.5 implementation; no CPU fallback.",
        }
        (out / "MIGRATION_MANIFEST.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        report["steps"].append({"name": "migration_manifest", "ok": True,
                                "duration_s": 0.0,
                                "path": str(out / "MIGRATION_MANIFEST.json")})

        # 3. start the repo's NPU server
        port = args.port or free_port()
        base = f"http://127.0.0.1:{port}"
        cmd = [sys.executable, str(SERVER), "--model-path", str(model_path),
               "--host", "127.0.0.1", "--port", str(port),
               "--device", args.device, "--max-model-len", str(args.max_model_len),
               "--max-batch-size", str(args.max_batch_size)]
        t0 = time.time()
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log,
                                    stderr=subprocess.STDOUT, env=os.environ.copy())
            health = wait_health(base, proc.pid, args.load_timeout, log_path)
        load_s = round(time.time() - t0, 2)
        models = [m.get("id") for m in health.get("models", []) if m.get("id")]
        model_id = models[0] if models else "qwen3.5-0.8b"
        report["steps"].append({
            "name": "npu_server_start", "ok": True, "duration_s": load_s,
            "port": port, "model_id": model_id,
            "server_log": str(log_path),
        })

        # 4. real inference smoke test
        smoke = chat(base, model_id, "Reply with the single word: ready.", 8)
        smoke_ok = "ready" in str(smoke.get("text", "")).lower()
        report["steps"].append({"name": "npu_inference_smoke", "ok": smoke_ok,
                                "expected": "ready", "duration_s": smoke["latency_s"],
                                **smoke})
        if not smoke["text"]:
            raise RuntimeError("empty response from NPU server")
        if not smoke_ok:
            raise RuntimeError(f"smoke response did not contain 'ready': {smoke['text']!r}")

        # 5. end-to-end logits alignment (repo model vs upstream HF)
        if not args.skip_align:
            if not ALIGN_SCRIPT.is_file():
                raise RuntimeError(
                    f"alignment script missing: {ALIGN_SCRIPT} — the Skill needs "
                    "a full checkout of this repository (evaluation/ + tests/)")
            align_path = out / "hf_alignment.json"
            align = run_cmd([sys.executable,
                             str(ALIGN_SCRIPT),
                             "--model-path", str(model_path),
                             "--device", args.device,
                             "--output", str(align_path)], timeout=1200)
            detail = {}
            if align["ok"] and align_path.is_file():
                try:
                    detail = json.loads(align_path.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    detail = {}
            report["steps"].append({"name": "hf_logits_alignment", **align,
                                    "metrics": detail})
            if not align["ok"]:
                raise RuntimeError("HF logits alignment failed")

        # 6. operator tests (after the server is running; they use the same NPU)
        if not args.skip_tests:
            if not OPERATOR_TESTS.is_file():
                raise RuntimeError(
                    f"operator tests missing: {OPERATOR_TESTS} — the Skill needs "
                    "a full checkout of this repository (evaluation/ + tests/)")
            # Absolute path + explicit rootdir: the test file inserts the repo
            # root into sys.path itself, so cwd no longer matters.
            tests = run_cmd([sys.executable, "-m", "pytest",
                             str(OPERATOR_TESTS), "-q",
                             "--rootdir", str(ROOT)], timeout=900)
            report["steps"].append({"name": "operator_tests", **tests})

        # 7. concurrency benchmark
        if not args.skip_bench:
            benches = []
            for c in (1, 4, 8):
                benches.append(benchmark(base, model_id, c))
            report["steps"].append({"name": "http_benchmark", "ok": True,
                                    "results": benches})
        report["env"] = env_report
        report["status"] = "ok"
        return_code = 0
    except Exception as exc:  # noqa: BLE001
        report["status"] = "error"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["server_log_tail"] = tail(log_path)
        return_code = 1
    finally:
        if proc is not None:
            stop(proc)
            report["server_stopped"] = proc.poll() is not None
        report["duration_s"] = round(time.time() - t_all, 2)
        report["finished_at"] = now()
        (out / "MIGRATION_REPORT.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        lines = [
            "# Ascend NPU migration report",
            "",
            f"- status: **{report['status']}**",
            f"- model: `{report['model_path']}`",
            f"- device: `{report['device']}`",
            f"- generated: {report['generated_at']}",
            f"- duration: {report.get('duration_s', '?')} s",
            "",
            "| Step | Status | Time | Detail |",
            "|------|--------|------|--------|",
        ]
        for step in report["steps"]:
            detail = ""
            if step["name"] == "npu_server_start":
                detail = f"port {step.get('port')} · model {step.get('model_id')}"
            elif step["name"] == "npu_inference_smoke":
                detail = f"latency {step.get('duration_s')} s · output {str(step.get('text',''))[:80]!r}"
            elif step["name"] == "http_benchmark":
                detail = " · ".join(
                    f"c{r['concurrency']}={r['aggregate_tok_s']} tok/s"
                    for r in step.get("results", []))
            elif step["name"] == "hf_logits_alignment":
                m = step.get("metrics") or {}
                detail = (f"cos {m.get('cosine')} · rel_l2 {m.get('rel_l2')} "
                          f"· top1 {m.get('top1_agreement')}")
            elif step["name"] == "operator_tests":
                detail = (step.get("stdout") or "").strip().splitlines()[-1] if step.get("stdout") else ""
            elif step["name"] == "environment_and_model":
                m = (report.get("env") or {}).get("model") or {}
                w = (m.get("weights") or [{}])[0]
                detail = (f"{m.get('model_type','?')} · {w.get('bytes',0)/1e9:.2f} GB"
                          f" · sha {str(w.get('sha256',''))[:12]}")
            else:
                detail = str(step.get("error") or "")[:120]
            lines.append(f"| {step['name']} | {'ok' if step.get('ok') else 'error'} | "
                         f"{step.get('duration_s', '—')} s | {detail} |")
        if report.get("error"):
            lines += ["", "## Failure", "", "```", report["error"], "```"]
        (out / "MIGRATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"[migrate] status={report['status']} out={out}")
        for step in report["steps"]:
            print(f"[migrate] {step['name']}: {'ok' if step.get('ok') else 'error'}")
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
