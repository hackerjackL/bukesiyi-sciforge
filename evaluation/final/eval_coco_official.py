#!/usr/bin/env python3
"""Official COCO caption evaluation (BLEU-4 / ROUGE-L / CIDEr).

Uses the 200 held-out COCO images from `annotations_val.json` and the official
`captions_train2017.json` references (5 captions per image). The model is asked
for a one-sentence caption, not a VQA answer.

Prereq: data/eval/coco_caption_refs200.json (self-contained, committed) or the
official annotations_trainval2017.zip via --ann.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PROMPT = "Write one short, literal caption for this image."


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=str(ROOT / "models/Qwen3.5-0.8B"))
    ap.add_argument("--data", default=str(ROOT / "data/COCO/dataset/annotations_val.json"))
    ap.add_argument("--ann", default=str(ROOT / "data/COCO/annotations/captions_train2017.json"))
    ap.add_argument("--refs", default=str(ROOT / "data/eval/coco_caption_refs200.json"),
                    help="frozen 200-image x 5-reference JSON (self-contained); "
                         "if missing, --ann is used")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29582")

    from transformers import AutoProcessor
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from safetensors.torch import load_file
    from mindspeed_mm.fsdp.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5ForConditionalGeneration,
    )

    # official references: prefer the frozen 200-image slice (self-contained)
    refs_by_id: dict[int, list[str]] = {}
    if args.refs and Path(args.refs).is_file():
        frozen = json.loads(Path(args.refs).read_text(encoding="utf-8"))
        for rec in frozen:
            refs_by_id[int(rec["image_id"])] = list(rec["refs"])
        print(f"[info] {len(refs_by_id)} image refs from {args.refs}", flush=True)
    else:
        if str(args.ann).endswith(".zip"):
            with zipfile.ZipFile(args.ann) as z:
                cap = json.loads(z.read("annotations/captions_train2017.json"))
        else:
            cap = json.loads(Path(args.ann).read_text(encoding="utf-8"))
        for a in cap["annotations"]:
            refs_by_id.setdefault(int(a["image_id"]), []).append(str(a["caption"]).strip())

    val = json.loads(Path(args.data).read_text(encoding="utf-8"))[: args.limit]
    items = []
    for rec in val:
        imgs = rec.get("images") or []
        if not imgs:
            continue
        p = ROOT / "data/COCO/dataset" / imgs[0]
        try:
            iid = int(Path(imgs[0]).stem)
        except ValueError:
            continue
        if p.exists() and iid in refs_by_id:
            items.append((iid, p))
    print(f"[info] {len(items)} images with official captions", flush=True)

    dev = torch.device(args.device)
    cfg = Qwen3_5Config.from_pretrained(args.model_path)
    t = cfg.text_config
    t.gdn_implementation = "eager"
    t.causal_conv1d_implementation = "eager"
    t.skip_gdn_recompute = False
    t.skip_flash_attn_recompute = False
    t.mtp_num_layers = 0
    model = Qwen3_5ForConditionalGeneration(cfg)
    sd = load_file(os.path.join(args.model_path, "model.safetensors"))
    model.load_state_dict(sd, strict=False)
    model.tie_weights()
    model.to(dev).eval()
    torch.distributed.init_process_group(backend="hccl", device_id=dev)
    proc = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)

    hyps: dict[int, list[str]] = {}
    rows = []
    t0 = time.time()
    for i, (iid, p) in enumerate(items):
        image = Image.open(p).convert("RGB")
        chat = [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": PROMPT}]}]
        text = proc.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[text], images=[image], return_tensors="pt")
        inp.pop("mm_token_type_ids", None)
        inp = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inp.items()}
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=args.max_new_tokens,
                                 do_sample=False, use_cache=False)
        gen = proc.batch_decode(out, skip_special_tokens=True)[0]
        if "assistant" in gen:
            gen = gen.rsplit("assistant", 1)[-1]
        gen = gen.replace("", "").replace("<|im_end|>", "").strip()
        hyps[iid] = [gen]
        rows.append({"image_id": iid, "gen": gen,
                     "refs": refs_by_id[iid]})
        if (i + 1) % 20 == 0:
            print(f"[{i+1}/{len(items)}] {iid}: {gen[:80]}", flush=True)

    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.cider.cider import Cider

    refs = {iid: refs_by_id[iid] for iid, _ in items}
    scores = {}
    for name, Scorer in [("BLEU-4", Bleu), ("ROUGE-L", Rouge), ("CIDEr", Cider)]:
        try:
            scorer = Scorer()
            score, _ = scorer.compute_score(refs, hyps)
            if name == "BLEU-4":
                score = score[3]
            scores[name] = round(float(score), 4)
        except Exception as e:  # noqa: BLE001
            scores[name] = f"ERROR: {type(e).__name__}: {e}"
    agg = {"model": args.model_path, "tag": args.tag, "n": len(items),
           "scores": scores, "elapsed_sec": round(time.time() - t0, 1)}
    out = Path(args.output) if args.output else (
        ROOT / f"reports/final/coco_official_{args.tag}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"aggregate": agg, "rows": rows},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(agg, ensure_ascii=False, indent=2))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())