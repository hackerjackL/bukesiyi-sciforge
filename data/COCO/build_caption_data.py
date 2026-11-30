#!/usr/bin/env python3
"""Deterministically rebuild ``annotations_caption_train.json`` from the official
COCO 2017 train captions plus the local train/val image split.

Data flow
---------
* ``val`` image ids      : images referenced by ``annotations_val.json`` (200).
* ``train`` image ids    : images referenced by ``annotations_slim.json`` minus the
                           val ids (2000 - 200 = 1800).
* captions per train image: every official ``captions_train2017.json`` annotation
                           for that image, in official annotation-file order, with
                           leading/trailing whitespace stripped.
* prompt                 : exactly ``"<image>\\nWrite one short, literal caption
                           for this image."``.

Record order matches ``annotations_train.json`` (the 1800-record conversation
train split), which is the order used by the distributed caption file.  If that
file is unavailable, the builder falls back to the order of
``annotations_slim.json`` filtered to the train set.  Only the *order* comes from
``annotations_train.json``; split membership is always computed from
``annotations_slim.json`` minus ``annotations_val.json``.

Why the shipped file has 9000 records over only 1799 images
-----------------------------------------------------------
* 1794 train images have the usual 5 official captions and 5 train images have
  6 official captions (COCO's train2017 annotates a handful of images more than
  once): 1794*5 + 5*6 = 9000 captions.
* The train split contains 1800 images, but image ``000000287608`` (the last
  record of ``annotations_train.json``) is absent from the shipped caption file,
  leaving 1799 images.  Its official captions *do* exist; its omission looks like
  an off-by-one drop in the original generator.  To avoid silently changing the
  training data this builder reproduces the shipped file exactly by excluding
  that image by default.  Pass ``--include-all-train`` to include it, which
  yields 9005 records.

The generated JSON is byte-identical to the shipped file:
``json.dumps(records, indent=1, ensure_ascii=False)`` with no trailing newline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

PROMPT = "<image>\nWrite one short, literal caption for this image."
EXPECTED_RECORDS = 9000
EXPECTED_CAPTION_IMAGES = 1799

# Image omitted by the original generator (last record of annotations_train.json).
DEFAULT_DROP_IMAGE_IDS = ("000000287608",)

DEFAULT_CAPTIONS = SCRIPT_DIR / "annotations" / "captions_train2017.json"
DEFAULT_SLIM = SCRIPT_DIR / "dataset" / "annotations_slim.json"
DEFAULT_VAL = SCRIPT_DIR / "dataset" / "annotations_val.json"
DEFAULT_ORDER = SCRIPT_DIR / "dataset" / "annotations_train.json"
DEFAULT_OUT = SCRIPT_DIR / "dataset" / "annotations_caption_train.json"


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def image_stem(rel_path: str) -> str:
    """Return the zero-padded COCO image id (file stem) from a record path."""
    return Path(rel_path).stem


def record_image_stem(record: dict) -> str:
    return image_stem(record["images"][0])


def unique_in_order(values):
    seen = set()
    out = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def load_official_captions(path: Path) -> dict[int, list[str]]:
    """Map image_id -> captions in official annotation-file order."""
    data = load_json(path)
    if "annotations" not in data or "images" not in data:
        raise ValueError(f"{path} does not look like a COCO captions file")
    captions: dict[int, list[str]] = defaultdict(list)
    for ann in data["annotations"]:
        captions[int(ann["image_id"])].append(ann["caption"])
    return captions


def build_records(
    captions: dict[int, list[str]],
    slim,
    val,
    order_from: Path | None,
    drop_image_ids,
    include_all_train: bool,
):
    """Build caption SFT records and return (records, stats dict)."""
    val_stems = {record_image_stem(rec) for rec in val}
    slim_stems = unique_in_order(record_image_stem(rec) for rec in slim)
    train_set = set(slim_stems) - val_stems

    if order_from is not None:
        order_records = load_json(order_from)
        order_stems = unique_in_order(record_image_stem(rec) for rec in order_records)
        ordered = [stem for stem in order_stems if stem in train_set]
        if set(ordered) != train_set:
            missing = sorted(train_set - set(ordered))
            extra = sorted(set(ordered) - train_set)
            raise ValueError(
                f"order file {order_from} does not cover the train set "
                f"(missing={missing[:10]}, extra={extra[:10]})"
            )
        order_source = str(order_from)
    else:
        ordered = [stem for stem in slim_stems if stem in train_set]
        order_source = "annotations_slim.json order"

    drop = set() if include_all_train else set(drop_image_ids)
    selected = [stem for stem in ordered if stem not in drop]

    records = []
    missing_captions = []
    per_image_count: Counter[int] = Counter()
    for stem in selected:
        image_id = int(stem)
        image_captions = captions.get(image_id)
        if not image_captions:
            missing_captions.append(stem)
            continue
        rel_path = f"COCO2017/train2017/{stem}.jpg"
        per_image_count[len(image_captions)] += 1
        for caption in image_captions:
            records.append(
                {
                    "images": [rel_path],
                    "messages": [
                        {"role": "user", "content": PROMPT},
                        {"role": "assistant", "content": caption.strip()},
                    ],
                }
            )

    if missing_captions:
        raise ValueError(
            "train images without official captions: " + ", ".join(missing_captions)
        )

    stats = {
        "records": len(records),
        "unique_images": len(selected),
        "train_split_images": len(train_set),
        "val_images": len(val_stems),
        "slim_images": len(slim_stems),
        "dropped_images": sorted(drop & train_set),
        "per_image_caption_counts": dict(sorted(per_image_count.items())),
        "order_source": order_source,
        "include_all_train": include_all_train,
    }
    return records, stats


def serialize(records) -> bytes:
    # Exact formatting of the shipped file: indent=1, no trailing newline.
    return json.dumps(records, indent=1, ensure_ascii=False).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def print_stats(prefix: str, stats: dict) -> None:
    print(f"{prefix}: records={stats['records']} "
          f"unique_images={stats['unique_images']} "
          f"train_split={stats['train_split_images']} val={stats['val_images']}")
    print(f"{prefix}: per-image caption counts={stats['per_image_caption_counts']}")
    print(f"{prefix}: order source={stats['order_source']}")
    if stats["dropped_images"]:
        print(f"{prefix}: excluded image ids={stats['dropped_images']}")


def explain_quirk(stats: dict) -> None:
    print()
    print("Record-count explanation:")
    print("  The shipped file has 9000 records but only 1799 unique images because")
    print("  1794 images x 5 captions + 5 images x 6 captions = 9000 official captions.")
    print("  (COCO train2017 contains a few images annotated more than five times;")
    print("   the five 6-caption images here are 49283, 109095, 240967, 371260, 580579.)")
    print("  The train split itself has 1800 images, but 000000287608 (the final")
    print("  annotations_train.json record) is absent from the shipped caption file.")
    print("  This builder excludes 000000287608 by default to reproduce the shipped")
    print("  file exactly; --include-all-train includes it and yields 9005 records.")
    if stats["include_all_train"]:
        print("  NOTE: --include-all-train was used, so the quirk is intentionally not reproduced.")


def verify_existing(out_path: Path, records, stats: dict) -> int:
    if not out_path.exists():
        print(f"verify: FAIL - {out_path} does not exist", file=sys.stderr)
        return 2

    raw = out_path.read_bytes()
    existing = json.loads(raw.decode("utf-8"))
    generated_bytes = serialize(records)
    generated_sha = sha256_bytes(generated_bytes)
    existing_sha = sha256_bytes(raw)

    existing_ids = [record_image_stem(rec) for rec in existing]
    generated_ids = [record_image_stem(rec) for rec in records]
    existing_unique = set(existing_ids)
    generated_unique = set(generated_ids)
    existing_per_image = Counter(existing_ids)
    generated_per_image = Counter(generated_ids)

    print("=== --verify-existing ===")
    print_stats("generated", stats)
    print(f"existing : records={len(existing)} unique_images={len(existing_unique)} "
          f"per-image counts={dict(sorted(Counter(existing_per_image.values()).items()))}")
    print(f"generated: sha256={generated_sha}")
    print(f"existing : sha256={existing_sha}")
    print(f"byte-identical: {generated_bytes == raw}")

    records_equal = existing == records
    print(f"decoded records equal: {records_equal}")

    same_multiset = Counter(
        json.dumps(rec, sort_keys=True, ensure_ascii=False) for rec in existing
    ) == Counter(
        json.dumps(rec, sort_keys=True, ensure_ascii=False) for rec in records
    )
    print(f"same record multiset (order-insensitive): {same_multiset}")

    missing_images = sorted(existing_unique - generated_unique)
    extra_images = sorted(generated_unique - existing_unique)
    if missing_images or extra_images:
        print(f"images only in existing : {missing_images[:10]}")
        print(f"images only in generated: {extra_images[:10]}")

    # First positional divergence.
    first_diff = None
    for idx, (left, right) in enumerate(zip(existing, records)):
        if left != right:
            first_diff = idx
            break
    if first_diff is None and len(existing) != len(records):
        first_diff = min(len(existing), len(records))
    if first_diff is not None:
        print(f"first divergence at record index {first_diff}:")
        limit = max(len(existing), len(records))
        for idx in range(first_diff, min(first_diff + 3, limit)):
            left = existing[idx] if idx < len(existing) else "<missing>"
            right = records[idx] if idx < len(records) else "<missing>"
            print(f"  existing[{idx}] = {json.dumps(left, ensure_ascii=False)[:300]}")
            print(f"  generated[{idx}] = {json.dumps(right, ensure_ascii=False)[:300]}")
    else:
        print("no positional divergence")

    explain_quirk(stats)

    if generated_bytes == raw:
        print("RESULT: PASS (byte-identical)")
        return 0
    if records_equal:
        print("RESULT: PASS (records identical; on-disk formatting differs)")
        return 0
    print("RESULT: FAIL (records differ)")
    return 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Rebuild annotations_caption_train.json from official COCO captions."
    )
    parser.add_argument("--captions", type=Path, default=DEFAULT_CAPTIONS,
                        help="official captions_train2017.json")
    parser.add_argument("--slim", type=Path, default=DEFAULT_SLIM,
                        help="annotations_slim.json (2000-image split source)")
    parser.add_argument("--val", type=Path, default=DEFAULT_VAL,
                        help="annotations_val.json (held-out image ids)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="output annotations_caption_train.json path")
    parser.add_argument("--verify-existing", action="store_true",
                        help="compare against --out instead of writing it")
    parser.add_argument("--order-from", default=str(DEFAULT_ORDER),
                        help="JSON whose image order is used for output records "
                             "(default: annotations_train.json); pass 'none' to "
                             "use annotations_slim.json order")
    parser.add_argument("--include-all-train", action="store_true",
                        help="include all 1800 train images (yields 9005 records; "
                             "does NOT reproduce the shipped file)")
    parser.add_argument("--drop-image-ids", nargs="*", default=list(DEFAULT_DROP_IMAGE_IDS),
                        help="image stems to exclude (default: 000000287608)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    order_from = None
    if str(args.order_from).strip().lower() not in ("", "none", "null"):
        order_path = Path(args.order_from)
        if order_path.exists():
            order_from = order_path
        else:
            print(f"warning: order file {order_path} not found; "
                  "falling back to annotations_slim.json order", file=sys.stderr)

    captions = load_official_captions(args.captions)
    slim = load_json(args.slim)
    val = load_json(args.val)

    records, stats = build_records(
        captions=captions,
        slim=slim,
        val=val,
        order_from=order_from,
        drop_image_ids=[image_stem(str(x)) for x in args.drop_image_ids],
        include_all_train=args.include_all_train,
    )

    if args.verify_existing:
        return verify_existing(args.out, records, stats)

    payload = serialize(records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp_path.write_bytes(payload)
    tmp_path.replace(args.out)

    print_stats("written", stats)
    print(f"wrote {args.out} ({len(payload)} bytes, sha256={sha256_bytes(payload)})")
    if stats["records"] == EXPECTED_RECORDS and stats["unique_images"] == EXPECTED_CAPTION_IMAGES:
        print("matches the expected shipped shape (9000 records / 1799 images)")
    explain_quirk(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())