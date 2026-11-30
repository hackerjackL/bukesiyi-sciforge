#!/usr/bin/env python3
"""Runtime verifier: frozen base Qwen3.5-0.8B encoder + trained pairwise/pointwise head.

The training script (`train_verifier.py`) and the serving script share this
module so the exact same feature construction and normalization are used.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models/Qwen3.5-0.8B"
HEAD_PATH = ROOT / "data/verifier/verifier.pt"
FIELDS = ("grounded", "novelty", "feasibility", "testability", "overall")


def candidate_text(node, gap, problem_anchor):
    return (
        f"Problem: {problem_anchor}\n"
        f"Gap {node.get('gap_anchor')}: {gap.get('statement','')}\n"
        f"Gap evidence: {gap.get('evidence',[])}; confidence: {gap.get('confidence','')}\n"
        f"Candidate: {node.get('idea_title','')}\n"
        f"Sketch: {node.get('idea_sketch','')}\n"
        f"Perspective: {node.get('perspective','')}\n"
        f"Pre-screen: {json.dumps(node.get('pre_screen',{}), ensure_ascii=False)}\n"
        f"Fidelity: {json.dumps(node.get('fidelity_scores',{}), ensure_ascii=False)}\n"
    )


def evidence_text(text, papers):
    block = "\n".join(
        f"[P{i+1}] {p.get('title','')}: {str(p.get('abstract',''))[:700]}"
        for i, p in enumerate(papers))
    return text + "\nEvidence papers:\n" + block


def hand_features(text, node, papers):
    import re
    low = text.lower()
    ptext = " ".join(str(p.get("abstract", "")) for p in papers).lower()
    words = re.findall(r"[a-z0-9]+", low)
    pwords = re.findall(r"[a-z0-9]+", ptext)
    overlap = len(set(words) & set(pwords)) / max(1, len(set(words)))
    cites = len(re.findall(r"@?p[1-8]\b", low))
    ps = node.get("pre_screen", {})
    vals = [float(ps.get(k, {}).get("score", 0.0)) for k in
            ("novelty", "feasibility", "relevance", "tractability", "data_readiness")]
    eg = node.get("engineering_grounding", {})
    fid = (node.get("fidelity_scores", {}).get("low") or {})
    return [overlap, cites / 8.0, min(len(words), 500) / 500.0] + vals + [
        float(eg.get("eg_average", 0)) / 10.0, float(fid.get("score", 0.0))]


class Verifier:
    def __init__(self, device: str = "npu:0"):
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("LOCAL_RANK", "0")
        os.environ.setdefault("WORLD_SIZE", "1")
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29585")
        from transformers import AutoTokenizer
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
        from safetensors.torch import load_file
        from mindspeed_mm.fsdp.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5ForConditionalGeneration,
        )

        ckpt = torch.load(HEAD_PATH, map_location="cpu", weights_only=False)
        self.mean = np.asarray(ckpt["mean"], dtype=np.float32)
        self.std = np.asarray(ckpt["std"], dtype=np.float32)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(len(self.mean), 256), torch.nn.GELU(), torch.nn.Dropout(0.1),
            torch.nn.Linear(256, 64), torch.nn.GELU(),
            torch.nn.Linear(64, len(FIELDS)),
        )
        state = {k.replace("net.", "", 1): v for k, v in ckpt["state"].items()}
        self.head.load_state_dict(state)
        self.head.eval()
        self.device = torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        cfg = Qwen3_5Config.from_pretrained(MODEL_PATH)
        t = cfg.text_config
        t.gdn_implementation = "eager"
        t.causal_conv1d_implementation = "eager"
        t.skip_gdn_recompute = False
        t.skip_flash_attn_recompute = False
        t.mtp_num_layers = 0
        self.model = Qwen3_5ForConditionalGeneration(cfg)
        self.model.load_state_dict(load_file(MODEL_PATH / "model.safetensors"), strict=False)
        self.model.tie_weights()
        self.model.to(self.device).eval()

    @torch.no_grad()
    def score(self, problem_anchor, papers, gaps, candidates, batch_size=8):
        gap_by = {g.get("gap_id"): g for g in gaps}
        texts = []
        feats = []
        for node in candidates:
            gap = gap_by.get(node.get("gap_anchor"), {})
            base = candidate_text(node, gap, problem_anchor)
            texts.append(evidence_text(base, papers))
            feats.append(hand_features(base, node, papers))
        hiddens = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i:i + batch_size], return_tensors="pt", padding=True,
                           truncation=True, max_length=2048).to(self.device)
            out = self.model(**enc, output_hidden_states=True, use_cache=False)
            h = out.hidden_states[-1]
            lens = enc["attention_mask"].sum(-1) - 1
            hiddens.append(h[torch.arange(h.shape[0]), lens].float().cpu().numpy())
        hidden = np.concatenate(hiddens, 0) if hiddens else np.zeros((0, 1024), np.float32)
        x = np.concatenate([hidden, np.asarray(feats, np.float32)], 1)
        x = (x - self.mean) / self.std
        with torch.no_grad():
            raw = self.head(torch.from_numpy(x.astype(np.float32))).numpy()
        scores = 1.0 + 4.0 * np.clip(raw, 0.0, 1.0)
        rows = []
        for node, s in zip(candidates, scores):
            rows.append({"id": node.get("id"), "title": node.get("idea_title", ""),
                         "scores": {k: round(float(v), 2) for k, v in zip(FIELDS, s)},
                         "overall": round(float(s[4]), 3)})
        rows.sort(key=lambda r: r["overall"], reverse=True)
        for rank, r in enumerate(rows, 1):
            r["rank"] = rank
        return rows


def mechanical_score(node):
    fid = (node.get("fidelity_scores", {}).get("low") or {}).get("score", 0.0)
    ps = node.get("pre_screen", {})
    vals = [float(ps.get(k, {}).get("score", 0.0)) for k in
            ("novelty", "feasibility", "relevance", "tractability", "data_readiness")]
    return float(fid) + 0.1 * (sum(vals) / 5.0)