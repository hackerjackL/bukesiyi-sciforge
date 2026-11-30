#!/usr/bin/env python3
"""Benchmark server.py base vs --mtp (greedy, 862-token prompt, 128 output).

Both configs are run sequentially on the SAME NPU so the comparison is fair:
  base: python server.py --port 18200 --device npu:0
  mtp : python server.py --port 18201 --device npu:0 --mtp

Usage:
    python3 scripts/bench_server_mtp.py
    DEV=npu:0 N_REQ=5 MAX_NEW=128 python3 scripts/bench_server_mtp.py
"""

import concurrent.futures as cf
import json
import os
import signal
import statistics
import subprocess
import sys
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, 'models', 'Qwen3.5-0.8B')
DEVICE = os.environ.get('DEV', 'npu:0')
N_REQ = int(os.environ.get('N_REQ', '5'))
MAX_NEW = int(os.environ.get('MAX_NEW', '128'))
TARGET_PROMPT = int(os.environ.get('TARGET_PROMPT', '862'))
BASE_PORT, MTP_PORT = 18200, 18201


# ---------------------------------------------------------------------------
# 862-token prompt (same chat-template path as server.encode_chat)
# ---------------------------------------------------------------------------
def build_prompt():
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    txt = open(os.path.join(ROOT, 'README.md')).read()
    txt = txt.replace('#', ' ').replace('`', ' ')

    def ntok(n_chars):
        content = txt[:n_chars]
        msgs = [{'role': 'user', 'content': content}]
        s = tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return len(tk(s)['input_ids']), content

    lo, hi, best = 1, len(txt), None
    while lo <= hi:
        mid = (lo + hi) // 2
        n, _ = ntok(mid)
        if n >= TARGET_PROMPT:
            best = mid
            hi = mid - 1
        else:
            lo = mid + 1
    for delta in range(-40, 41):
        n, content = ntok(max(1, best + delta))
        if n == TARGET_PROMPT:
            return content, n
    n, content = ntok(best)
    return content, n


def one(port, content, max_new):
    body = {'messages': [{'role': 'user', 'content': content}],
            'max_tokens': max_new, 'temperature': 0.0, 'top_p': 1.0, 'stream': False}
    t0 = time.time()
    r = requests.post(f'http://127.0.0.1:{port}/v1/chat/completions', json=body, timeout=1800)
    wall = time.time() - t0
    r.raise_for_status()
    d = r.json()
    return {
        'wall_s': wall,
        'prompt_tokens': d['usage']['prompt_tokens'],
        'completion_tokens': d['usage']['completion_tokens'],
        'text': d['choices'][0]['message']['content'],
        'finish_reason': d['choices'][0]['finish_reason'],
    }


def metrics(port):
    return requests.get(f'http://127.0.0.1:{port}/metrics', timeout=30).json()


def summarize(rows, m):
    wall = sum(r['wall_s'] for r in rows)
    toks = sum(r['completion_tokens'] for r in rows)
    return {
        'requests': len(rows),
        'prompt_tokens': rows[0]['prompt_tokens'],
        'completion_tokens_mean': statistics.mean(r['completion_tokens'] for r in rows),
        'wall_s_mean': statistics.mean(r['wall_s'] for r in rows),
        'wall_s_min': min(r['wall_s'] for r in rows),
        'wall_s_max': max(r['wall_s'] for r in rows),
        'ttft_ms_mean': m['latency_ms']['ttft_avg'],
        'ttft_ms_p50': m['latency_ms']['ttft_p50'],
        'tpot_ms_mean': m['latency_ms']['tpot_avg'],
        'tpot_ms_p50': m['latency_ms']['tpot_p50'],
        'aggregate_out_tok_s': toks / wall if wall else 0.0,
        'per_request': [{k: r[k] for k in ('wall_s', 'completion_tokens', 'finish_reason')}
                        for r in rows],
    }


# ---------------------------------------------------------------------------
# server lifecycle
# ---------------------------------------------------------------------------
def wait_ready(port, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            d = requests.get(f'http://127.0.0.1:{port}/health', timeout=3).json()
            if d.get('model_loaded'):
                return d
        except Exception:
            pass
        time.sleep(3)
    raise RuntimeError(f'server :{port} not ready')


def start(port, mtp, log):
    cmd = [sys.executable, 'server.py', '--port', str(port), '--device', DEVICE]
    if mtp:
        cmd.append('--mtp')
    fh = open(os.path.join(ROOT, 'logs', log), 'w')
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                         start_new_session=True)
    d = wait_ready(port)
    print(f'[start] {log} pid={p.pid} mtp={d.get("mtp")}')
    return p, fh


def stop(p, fh):
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    except Exception:
        p.terminate()
    try:
        p.wait(timeout=60)
    except Exception:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            pass
    fh.close()
    time.sleep(8)


def run_config(port, content):
    rows = []
    for i in range(N_REQ):
        r = one(port, content, MAX_NEW)
        rows.append(r)
        print(f'  c1 {i+1}/{N_REQ} wall={r["wall_s"]:.2f}s out={r["completion_tokens"]}')
    summ = summarize(rows, metrics(port))
    summ['speculative'] = metrics(port)['speculative']

    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(one, port, content, 64) for _ in range(2)]
        c2 = [f.result() for f in futs]
    m2 = metrics(port)
    c2aux = {'texts': [r['text'] for r in c2],
             'speculative': m2['speculative'],
             'tpot_ms_after_c2': m2['latency_ms']['tpot_avg']}
    return rows, summ, c2aux


def main():
    content, n_prompt = build_prompt()
    print(f'prompt tokens={n_prompt} max_new={MAX_NEW} device={DEVICE}')
    out = {
        'environment': {
            'server': 'server.py (custom Ascend implementation)',
            'model': 'models/Qwen3.5-0.8B', 'device': DEVICE, 'greedy': True,
            'max_new_tokens': MAX_NEW, 'prompt_tokens': n_prompt,
            'base_port': BASE_PORT, 'mtp_port': MTP_PORT,
            'note': 'both configs run sequentially on the same NPU',
        },
        'results': {},
    }

    p, fh = start(BASE_PORT, False, 'server_mtp_base.log')
    base_rows, base_sum, base_c2 = run_config(BASE_PORT, content)
    stop(p, fh)
    out['results']['base'] = base_sum

    p, fh = start(MTP_PORT, True, 'server_mtp_on.log')
    mtp_rows, mtp_sum, mtp_c2 = run_config(MTP_PORT, content)
    stop(p, fh)
    out['results']['mtp'] = mtp_sum

    out['equivalence'] = {
        'c1_greedy_text_identical_all_requests':
            all(a['text'] == b['text'] for a, b in zip(base_rows, mtp_rows)),
        'per_request': [a['text'] == b['text'] for a, b in zip(base_rows, mtp_rows)],
        'prompt_tokens': n_prompt,
        'completion_tokens_per_request': [r['completion_tokens'] for r in base_rows],
    }
    out['fallback_c2'] = {
        'mtp_speculative_steps_during_c2': (mtp_c2['speculative']['steps']
                                            - mtp_sum['speculative']['steps']),
        'mtp_fallbacks_total': mtp_c2['speculative']['fallbacks'],
        'mtp_policy_skips_total': mtp_c2['speculative']['policy_skips'],
        'mtp_tpot_ms_after_c2': mtp_c2['tpot_ms_after_c2'],
        'base_tpot_ms_after_c2': base_c2['tpot_ms_after_c2'],
        'text_identical_vs_base': [a == b for a, b in zip(mtp_c2['texts'], base_c2['texts'])],
        'errors': [],
    }

    b, m = out['results']['base'], out['results']['mtp']
    out['comparison'] = {
        'ttft_ms_base': b['ttft_ms_mean'], 'ttft_ms_mtp': m['ttft_ms_mean'],
        'tpot_ms_base': b['tpot_ms_mean'], 'tpot_ms_mtp': m['tpot_ms_mean'],
        'out_tok_s_base': b['aggregate_out_tok_s'], 'out_tok_s_mtp': m['aggregate_out_tok_s'],
        'tpot_speedup': b['tpot_ms_mean'] / m['tpot_ms_mean'] if m['tpot_ms_mean'] else None,
        'throughput_speedup': (m['aggregate_out_tok_s'] / b['aggregate_out_tok_s']
                               if b['aggregate_out_tok_s'] else None),
        'accept_rate': m['speculative']['accept_rate'],
        'tokens_per_step': m['speculative']['tokens_per_step'],
    }

    path = os.path.join(ROOT, 'reports', 'final', 'server_mtp.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out['comparison'], indent=2))
    print('saved', path)


if __name__ == '__main__':
    main()