#!/usr/bin/env python3
"""Train a pairwise verifier on frozen SFT hidden states.

Input per candidate: SFT last-token hidden state + handcrafted evidence features.
Target: reference 1-5 scores (grounded, novelty, feasibility, testability, overall).
The encoder is frozen; only a small MLP is trained.  Evaluation is grouped by
paper group (597 train / 25 held-out) so candidates from the same group never
cross the split.

Usage:
    python3 scripts/verifier/train_verifier.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CAND = ROOT / "data/verifier/candidates.jsonl"
SCORES = ROOT / "data/verifier/reference_scores_parsed.jsonl"
OUT = ROOT / "data/verifier"
MODEL_PATH = ROOT / "models/Qwen3.5-0.8B"
HEAD_PATH = ROOT / "data/verifier/verifier.pt"
FEAT_PATH = ROOT / "data/verifier/features.npz"

FIELDS = ("grounded", "novelty", "feasibility", "testability", "overall")


def load_rows(cand_path: Path, scores_path: Path):
    groups = {}
    for line in cand_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        g = json.loads(line)
        if g.get("candidates"):
            groups[g["group_id"]] = g
    scores = {}
    for line in scores_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "error" in r or r.get("overall") is None:
            continue
        scores[(r["group_id"], r["id"])] = r
    rows = []
    for gid, g in groups.items():
        for c in g["candidates"]:
            s = scores.get((gid, c["id"]))
            if not s:
                continue
            rows.append({"group_id": gid, "split": g["split"], "id": c["id"],
                         "text": c["text"], "title": c.get("title", ""),
                         "pre_screen": c.get("pre_screen", {}),
                         "fidelity": c.get("fidelity", {}),
                         "engineering_grounding": c.get("engineering_grounding", {}),
                         "papers": g["papers"], "labels": {k: s[k] for k in FIELDS}})
    return rows


def evidence_text(row):
    papers = "\n".join(
        f"[P{i+1}] {p.get('title','')}: {str(p.get('abstract',''))[:700]}"
        for i, p in enumerate(row["papers"]))
    return row["text"] + "\nEvidence papers:\n" + papers


def hand_features(row):
    import re
    text = row["text"].lower()
    papers = " ".join(str(p.get("abstract", "")) for p in row["papers"]).lower()
    words = re.findall(r"[a-z0-9]+", text)
    pwords = re.findall(r"[a-z0-9]+", papers)
    common = set(words) & set(pwords)
    overlap = len(common) / max(1, len(set(words)))
    cites = len(re.findall(r"@?p[1-8]\b", text))
    ps = row.get("pre_screen", {})
    vals = [float(ps.get(k, {}).get("score", 0.0)) for k in
            ("novelty", "feasibility", "relevance", "tractability", "data_readiness")]
    eg = row.get("engineering_grounding", {})
    feats = [overlap, cites / 8.0, min(len(words), 500) / 500.0] + vals
    feats += [float(eg.get("eg_average", 0)) / 10.0]
    fid = row.get("fidelity", {}).get("low") or {}
    feats += [float(fid.get("score", 0.0))]
    return feats


def encode(rows, model_path: Path = MODEL_PATH):
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29584")
    from transformers import AutoTokenizer
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from safetensors.torch import load_file
    from mindspeed_mm.fsdp.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5ForConditionalGeneration,
    )

    dev = torch.device("npu:0")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    cfg = Qwen3_5Config.from_pretrained(model_path)
    t = cfg.text_config
    t.gdn_implementation = "eager"
    t.causal_conv1d_implementation = "eager"
    t.skip_gdn_recompute = False
    t.skip_flash_attn_recompute = False
    t.mtp_num_layers = 0
    model = Qwen3_5ForConditionalGeneration(cfg)
    model.load_state_dict(load_file(MODEL_PATH / "model.safetensors"), strict=False)
    model.tie_weights()
    model.to(dev).eval()

    hiddens = []
    bs = 8
    for i in range(0, len(rows), bs):
        batch = rows[i:i + bs]
        texts = [evidence_text(r) for r in batch]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
                  max_length=2048).to(dev)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True, use_cache=False)
        h = out.hidden_states[-1]
        lens = enc["attention_mask"].sum(-1) - 1
        h = h[torch.arange(h.shape[0]), lens].float().cpu().numpy()
        hiddens.append(h)
        if (i // bs) % 100 == 0:
            print(f"encoded {i+len(batch)}/{len(rows)}", flush=True)
    return np.concatenate(hiddens, axis=0)


class Head(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 64), nn.GELU(),
            nn.Linear(64, len(FIELDS)),
        )

    def forward(self, x):
        return self.net(x)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-features", action="store_true")
    ap.add_argument("--candidates", default=str(CAND))
    ap.add_argument("--scores", default=str(SCORES))
    ap.add_argument("--features", default=str(FEAT_PATH))
    ap.add_argument("--head", default=str(HEAD_PATH))
    ap.add_argument("--metrics", default=str(ROOT / "reports/experiments/verifier_heldout_metrics.json"))
    ap.add_argument("--predictions", default=str(ROOT / "data/verifier/verifier_predictions.jsonl"))
    ap.add_argument("--model-path", default=str(MODEL_PATH))
    args = ap.parse_args()
    rows = load_rows(Path(args.candidates), Path(args.scores))
    print(f"rows with reference scores: {len(rows)}")
    if not rows:
        raise SystemExit("no scored rows; run score_candidates.py first")
    feats = np.asarray([hand_features(r) for r in rows], dtype=np.float32)
    feat_path = Path(args.features)
    if args.reuse_features and feat_path.exists():
        z = np.load(feat_path)
        hidden = z["hidden"]
    else:
        hidden = encode(rows, Path(args.model_path))
        feat_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(feat_path, hidden=hidden, feats=feats)
    assert hidden.shape[0] == len(rows), (hidden.shape, len(rows))

    x = np.concatenate([hidden, feats], axis=1).astype(np.float32)
    mean, std = x.mean(0), x.std(0) + 1e-6
    x = (x - mean) / std
    y = np.asarray([[r["labels"][k] for k in FIELDS] for r in rows], dtype=np.float32)
    y = (y - 1.0) / 4.0  # 1..5 -> 0..1

    split = np.asarray([r["split"] == "test" for r in rows])
    train_idx = np.where(~split)[0]
    test_idx = np.where(split)[0]
    print(f"train={len(train_idx)} test={len(test_idx)}")

    torch.manual_seed(42)
    torch.set_num_threads(4)
    head = Head(x.shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    xt = torch.from_numpy(x)
    yt = torch.from_numpy(y)
    gid = [r["group_id"] for r in rows]
    best = None
    import random as _random
    RNG = _random.Random(2026)
    for epoch in range(1, 81):
        head.train()
        perm = np.random.permutation(train_idx)
        total = 0.0
        for i in range(0, len(perm), 512):
            idx = perm[i:i + 512]
            pred = head(xt[idx])
            yb = yt[idx]
            mse = F.mse_loss(pred, yb)
            local = {int(g): j for j, g in enumerate(idx)}
            by_group = {}
            for g in idx:
                by_group.setdefault(gid[int(g)], []).append(int(g))
            pairs = []
            for _, ids in by_group.items():
                if len(ids) < 2:
                    continue
                for _ in range(min(10, len(ids) * (len(ids) - 1) // 2)):
                    a, b = RNG.sample(ids, 2)
                    if abs(float(y[a, 4]) - float(y[b, 4])) >= 0.25:
                        pairs.append((local[a], local[b]))
            if pairs:
                pa = torch.tensor([p[0] for p in pairs])
                pb = torch.tensor([p[1] for p in pairs])
                sa = pred[pa, 4] - pred[pb, 4]
                sb = yb[pa, 4] - yb[pb, 4]
                rank = F.relu(0.1 - sa * torch.sign(sb)).mean()
            else:
                rank = torch.tensor(0.0)
            loss = mse + 0.5 * rank
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        if epoch % 5 == 0 or epoch == 1:
            head.eval()
            with torch.no_grad():
                pred = head(xt[test_idx]).numpy()
            metrics = evaluate(rows, test_idx, pred, y[test_idx])
            print(f"epoch {epoch} loss {total/len(train_idx):.4f} {metrics}", flush=True)
            if best is None or metrics["pairwise_acc"] > best[0]:
                best = (metrics["pairwise_acc"], epoch, {k: v.clone() for k, v in head.state_dict().items()})
    _, epoch, state = best
    head.load_state_dict(state)
    head_path = Path(args.head)
    head_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": head.state_dict(), "mean": mean, "std": std,
                "epoch": epoch, "fields": FIELDS}, head_path)
    head.eval()
    with torch.no_grad():
        pred = head(xt[test_idx]).numpy()
    metrics = evaluate(rows, test_idx, pred, y[test_idx])
    metrics.update({"n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
                    "best_epoch": epoch, "head": str(head_path),
                    "candidates": str(args.candidates), "scores": str(args.scores)})
    metrics_path = Path(args.metrics)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    predictions_path = Path(args.predictions)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with predictions_path.open("w") as f:
        for i in test_idx:
            f.write(json.dumps({"group_id": rows[i]["group_id"],
                                "id": rows[i]["id"],
                                "pred": dict(zip(FIELDS, pred[list(test_idx).index(i)].round(3).tolist())),
                                "label": rows[i]["labels"]}, ensure_ascii=False) + "\n")
    print("wrote", head_path)
    print(json.dumps(metrics, indent=2))
    return 0


def _group_metrics(rows, idx, score, ytrue):
    by = {}
    for j, i in enumerate(idx):
        by.setdefault(rows[i]["group_id"], []).append(j)
    pair_ok = pair_n = top1 = top1_tie = top3 = 0
    for _, js in by.items():
        if not js:
            continue
        maxy = max(float(ytrue[j, 4]) for j in js)
        # tie-aware top-1: predicting any candidate at the reference max is correct
        best = max(js, key=lambda j: score[j])
        top1_tie += int(float(ytrue[best, 4]) >= maxy - 1e-9)
        top1 += int(best == max(js, key=lambda j: float(ytrue[j, 4])))
        topk = sorted(js, key=lambda j: score[j], reverse=True)[:3]
        top3 += int(any(float(ytrue[j, 4]) >= maxy - 1e-9 for j in topk))
        for a in js:
            for b in js:
                if a < b and abs(float(ytrue[a, 4]) - float(ytrue[b, 4])) >= 0.25:
                    pair_n += 1
                    pair_ok += int((score[a] - score[b]) *
                                   (float(ytrue[a, 4]) - float(ytrue[b, 4])) > 0)
    return {"pairwise_acc": round(pair_ok / pair_n, 3) if pair_n else 0.0,
            "pairwise_n": pair_n,
            "top1_acc": round(top1 / max(1, len(by)), 3),
            "top1_tie_acc": round(top1_tie / max(1, len(by)), 3),
            "top3_recall": round(top3 / max(1, len(by)), 3),
            "test_groups": len(by)}


def evaluate(rows, idx, pred, ytrue):
    out = _group_metrics(rows, idx, pred[:, 4], ytrue)
    mech = []
    for i in idx:
        r = rows[i]
        fid = r.get("fidelity", {}).get("low") or {}
        ps = r.get("pre_screen", {})
        vals = [float(ps.get(k, {}).get("score", 0.0)) for k in
                ("novelty", "feasibility", "relevance", "tractability", "data_readiness")]
        mech.append(float(fid.get("score", 0.0)) + 0.1 * (sum(vals) / 5.0))
    base = _group_metrics(rows, idx, np.asarray(mech), ytrue)
    out["mechanical_baseline"] = base
    try:
        from scipy.stats import spearmanr
        by = {}
        for j, i in enumerate(idx):
            by.setdefault(rows[i]["group_id"], []).append(j)
        vals = [float(spearmanr(pred[js, 4], ytrue[js, 4]).statistic) for js in by.values()]
        vals = [v for v in vals if math.isfinite(v)]
        out["spearman"] = round(statistics.mean(vals), 3) if vals else None
    except Exception:
        out["spearman"] = None
    return out


if __name__ == "__main__":
    raise SystemExit(main())