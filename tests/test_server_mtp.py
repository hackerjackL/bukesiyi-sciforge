#!/usr/bin/env python3
"""server.py --mtp 的 token-for-token 等价性测试 (batch=1, greedy)。

比较同一 prompt 下:
  A. 普通 KV-cache greedy decode (server 现有路径: prefill_batch + decode_batch)
  B. MTP 投机解码 (prefill_batch_with_hidden + mtp_prepare + mtp_step)
要求两者生成的 token id 完全一致, 并报告草稿接受率。

运行:
    python3 tests/test_server_mtp.py
可选环境变量:
    MTP_TEST_TOKENS=32   生成 token 数 (默认 32)
    MTP_TEST_DEVICE=npu:0
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# server.py 在 import 时解析 argv; 先给出参数再 import, 之后恢复 argv。
_ORIG_ARGV = sys.argv
sys.argv = [os.path.join(ROOT, "server.py"), "--mtp", "--no-preload"]

import server  # noqa: E402

sys.argv = _ORIG_ARGV

N_TOKENS = int(os.environ.get("MTP_TEST_TOKENS", "64"))
DEVICE = os.environ.get("MTP_TEST_DEVICE", server.DEFAULT_DEVICE)

PROMPT_MESSAGES = [
    {"role": "system", "content": "You are a concise assistant."},
    {"role": "user", "content": "List three differences between TCP and UDP, one short sentence each."},
]


def _argmax(engine, logits_row) -> int:
    return engine.sample_token(logits_row, temperature=0.0, top_p=1.0, do_sample=False)


def baseline_greedy(engine, prompt, n_tokens):
    caches, logits = engine.prefill_batch([prompt])
    cache = caches[0]
    tok = _argmax(engine, logits[0])
    out = []
    while len(out) < n_tokens and tok != engine.tokenizer.eos_token_id:
        out.append(tok)
        if len(out) >= n_tokens:
            break
        new_caches, logits = engine.decode_batch([cache], [tok])
        cache = new_caches[0]
        tok = _argmax(engine, logits[0])
    return out


def mtp_greedy(engine, prompt, n_tokens):
    caches, logits, hiddens = engine.prefill_batch_with_hidden([prompt])
    cache = caches[0]
    tok = _argmax(engine, logits[0])
    out = []
    st = engine.mtp_prepare(cache, hiddens[0], prompt, tok)
    steps = drafts = accepted_drafts = 0
    eos = engine.tokenizer.eos_token_id
    # 第一个 token 在 prefill 后已经"产生"; 之后每个 mtp_step 返回本步新接受
    # 的 token (1 个修正 token, 或 draft + bonus 共 2 个)。
    if tok != eos:
        out.append(tok)
    while len(out) < n_tokens and tok != eos:
        acc = engine.mtp_step(st)
        steps += 1
        drafts += 1
        if len(acc) > 1:
            accepted_drafts += 1
        for t in acc:
            if len(out) >= n_tokens or t == eos:
                break
            out.append(t)
        tok = st.next_token
    return out, {"steps": steps, "drafts": drafts, "accepted": accepted_drafts}


def fallback_after_failure(engine, prompt, base, n_cont=8):
    """注入一次 MTP 异常, 验证 cache 回滚到一致状态且普通解码可无缝继续。"""
    eos = engine.tokenizer.eos_token_id
    caches, logits, hiddens = engine.prefill_batch_with_hidden([prompt])
    cache = caches[0]
    tok = _argmax(engine, logits[0])
    st = engine.mtp_prepare(cache, hiddens[0], prompt, tok)
    L = st.position

    orig = engine._mtp_forward

    def boom(*a, **k):
        raise RuntimeError("injected MTP failure for fallback test")

    engine._mtp_forward = boom
    raised = None
    try:
        engine.mtp_step(st)
    except Exception as e:  # noqa: BLE001
        raised = e
    finally:
        engine._mtp_forward = orig

    if raised is None:
        return False, "mtp_step 未抛出异常"
    if st.cache.get_seq_length() != L:
        return False, f"回滚后 cache 长度 {st.cache.get_seq_length()} != {L}"

    # 从回滚后的状态继续普通 decode: 先喂 tok, 再逐个 greedy。
    new_caches, logits = engine.decode_batch([cache], [tok])
    cache = new_caches[0]
    t = _argmax(engine, logits[0])
    out = [t]
    while len(out) < n_cont and t != eos:
        new_caches, logits = engine.decode_batch([cache], [out[-1]])
        cache = new_caches[0]
        t = _argmax(engine, logits[0])
        out.append(t)

    expect = base[1:1 + len(out)]
    if out != expect:
        return False, f"回滚后普通解码与 baseline 不一致: {out} vs {expect}"
    return True, f"注入异常后回滚正常, 继续 {len(out)} token 与 baseline 一致"


def main() -> int:
    engine = server.Qwen35InferenceEngine(mtp=True, device=DEVICE)
    engine.load()
    if not engine.mtp_ok:
        print(f"FAIL: MTP 未启用: {engine.mtp_failed_reason}")
        return 1

    prompt = engine.encode_chat(PROMPT_MESSAGES)
    print(f"prompt tokens: {len(prompt)}  generating: {N_TOKENS} (greedy)")

    base = baseline_greedy(engine, prompt, N_TOKENS)
    mtp, stats = mtp_greedy(engine, prompt, N_TOKENS)

    print(f"baseline tokens: {base}")
    print(f"mtp tokens     : {mtp}")
    print(f"mtp stats      : {stats}")

    if base != mtp:
        for i, (a, b) in enumerate(zip(base, mtp)):
            if a != b:
                print(f"FAIL: 第一个不一致位置 {i}: baseline={a} mtp={b}")
                break
        if len(base) != len(mtp):
            print(f"FAIL: 长度不同 baseline={len(base)} mtp={len(mtp)}")
        return 1

    print(f"PASS: {len(base)}/{len(base)} tokens 完全一致")

    ok, msg = fallback_after_failure(engine, prompt, base)
    if not ok:
        print(f"FAIL: fallback test: {msg}")
        return 1
    print(f"PASS: fallback test: {msg}")

    import json
    from pathlib import Path
    out = Path(ROOT) / "reports/final/mtp_equivalence.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "device": DEVICE,
        "dtype": engine.dtype_name,
        "prompt_tokens": len(prompt),
        "generated_tokens": len(base),
        "tokens_identical": True,
        "fallback_identical": True,
        "mtp_stats": stats,
        "passed": True,
    }, indent=2), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())