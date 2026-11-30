#!/usr/bin/env python3
"""Mix the existing agentic SFT data with app-format idea samples."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "data/agentic/train_mix.json"))
    ap.add_argument("--app", default=str(ROOT / "data/agentic/app_ideas/train.json"))
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "data/agentic/train_mix_app.json"))
    args = ap.parse_args()
    base = json.loads(Path(args.base).read_text(encoding="utf-8"))
    app = json.loads(Path(args.app).read_text(encoding="utf-8"))
    rows = list(base) + app * args.repeat
    random.Random(42).shuffle(rows)
    Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"base": len(base), "app": len(app), "repeat": args.repeat,
                      "total": len(rows), "out": args.out}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())