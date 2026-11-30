#!/usr/bin/env python3
"""Fetch the exact COCO 2017 train2017 images listed in ``IMAGE_IDS.json``.

Official source
---------------
Dataset page : https://cocodataset.org/#download
Image URL    : http://images.cocodataset.org/train2017/<id>.jpg

``<id>`` is the 12-digit zero-padded COCO image id (the local file stem).  The
URL is the same ``coco_url`` recorded in the official COCO annotation files.
This script only downloads files from the official COCO image server; it does
not redistribute or re-license the images.

Examples
--------
    # Download every id in IMAGE_IDS.json into the default location.
    python3 scripts/fetch_coco_images.py

    # Download three ids into /tmp and verify the id-list hash.
    python3 scripts/fetch_coco_images.py \
        --ids 000000000086 000000000154 000000000326 \
        --dest /tmp/coco_fetch_test --workers 3 --verify-sha256

    # Re-check existing files without re-downloading.
    python3 scripts/fetch_coco_images.py --verify-sha256
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IDS_FILE = REPO_ROOT / "data" / "COCO" / "IMAGE_IDS.json"
DEFAULT_DEST = REPO_ROOT / "data" / "COCO" / "dataset" / "COCO2017" / "train2017"
DEFAULT_BASE_URL = "http://images.cocodataset.org/train2017"

JPEG_MAGIC = b"\xff\xd8"
CHUNK_SIZE = 1 << 16


def normalize_id(value: str) -> str:
    """Accept ``86``, ``000000000086`` or ``000000000086.jpg``."""
    stem = Path(str(value).strip()).stem
    if not stem:
        raise ValueError(f"empty image id: {value!r}")
    # COCO ids are numeric; zero-pad to the 12-digit filename convention.
    if stem.isdigit():
        stem = stem.zfill(12)
    return stem


def list_sha256(ids) -> str:
    """Hash of '\\n'.join(sorted('<id>.jpg')) with no trailing newline."""
    payload = "\n".join(f"{image_id}.jpg" for image_id in sorted(ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_ids(ids_file: Path) -> dict:
    with ids_file.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if "all_image_ids" not in data:
        raise ValueError(f"{ids_file} is missing 'all_image_ids'")
    return data


def expected_list_hash(data: dict) -> str | None:
    value = data.get("image_file_list_sha256")
    if not value:
        return None
    return str(value).lower()


def select_ids(data: dict, split: str, requested_ids) -> list[str]:
    if requested_ids:
        selected = [normalize_id(value) for value in requested_ids]
        known = {normalize_id(value) for value in data["all_image_ids"]}
        unknown = [value for value in selected if value not in known]
        if unknown:
            raise ValueError(f"ids not present in IMAGE_IDS.json: {unknown[:10]}")
        # Preserve user order, drop duplicates.
        seen = set()
        return [value for value in selected if not (value in seen or seen.add(value))]

    key = {
        "all": "all_image_ids",
        "val": "val_ids",
        "caption_train": "caption_train_ids",
    }[split]
    if key not in data:
        raise ValueError(f"IMAGE_IDS.json has no {key!r}")
    return [normalize_id(value) for value in data[key]]


def verify_manifest(data: dict, ids_file: Path) -> None:
    ids = [normalize_id(value) for value in data["all_image_ids"]]
    actual = list_sha256(ids)
    expected = expected_list_hash(data)
    if expected is None:
        print(f"warning: {ids_file} has no image_file_list_sha256; skipping list hash check",
              file=sys.stderr)
        return
    if actual != expected:
        raise SystemExit(
            f"ERROR: image id list hash mismatch for {ids_file}\n"
            f"  expected {expected}\n  actual   {actual}\n"
            "Refusing to fetch an unverified id list."
        )
    print(f"id-list sha256 OK: {actual} ({len(ids)} ids)")


def download_one(
    image_id: str,
    dest_dir: Path,
    base_url: str,
    retries: int,
    timeout: float,
    skip_existing: bool,
    verify_file_sha: bool,
    expected_file_sha: str | None,
) -> tuple[str, str]:
    filename = f"{image_id}.jpg"
    dest = dest_dir / filename
    url = f"{base_url.rstrip('/')}/{filename}"

    if skip_existing and dest.exists() and dest.stat().st_size > 0:
        if verify_file_sha and expected_file_sha:
            actual = file_sha256(dest)
            if actual != expected_file_sha.lower():
                return image_id, f"SHA_MISMATCH existing file {filename}: {actual}"
            return image_id, f"SKIP verified {filename} ({dest.stat().st_size} bytes)"
        return image_id, f"SKIP existing {filename} ({dest.stat().st_size} bytes)"

    last_error = "unknown error"
    for attempt in range(1, retries + 1):
        tmp = dest.with_suffix(f".jpg.part.{os.getpid()}.{random.randint(0, 1 << 30)}")
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "coco-image-fetch/1.0"}
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = getattr(response, "status", 200)
                if status != 200:
                    raise urllib.error.HTTPError(url, status, "unexpected status", None, None)
                content_length = response.headers.get("Content-Length")
                data = response.read()
            if not data:
                raise IOError("empty response body")
            if not data.startswith(JPEG_MAGIC):
                raise IOError("response is not a JPEG (missing SOI marker)")
            if content_length is not None and len(data) != int(content_length):
                raise IOError(
                    f"incomplete download ({len(data)} of {content_length} bytes)"
                )
            tmp.write_bytes(data)
            tmp.replace(dest)
            if verify_file_sha and expected_file_sha:
                actual = file_sha256(dest)
                if actual != expected_file_sha.lower():
                    dest.unlink(missing_ok=True)
                    return image_id, f"SHA_MISMATCH {filename}: got {actual}"
            return image_id, f"OK {filename} ({len(data)} bytes)"
        except (urllib.error.URLError, urllib.error.HTTPError, IOError,
                TimeoutError, ConnectionError, OSError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            tmp.unlink(missing_ok=True)
            if attempt < retries:
                delay = min(2 ** (attempt - 1), 30) + random.uniform(0, 0.5)
                time.sleep(delay)
        finally:
            tmp.unlink(missing_ok=True)

    return image_id, f"FAILED {filename} after {retries} attempts: {last_error}"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Download the exact COCO train2017 images listed in IMAGE_IDS.json."
    )
    parser.add_argument("--ids-file", type=Path, default=DEFAULT_IDS_FILE,
                        help="IMAGE_IDS.json manifest")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST,
                        help="target directory (default: data/COCO/dataset/COCO2017/train2017)")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL,
                        help=f"official image base URL (default: {DEFAULT_BASE_URL})")
    parser.add_argument("--workers", type=int, default=8,
                        help="parallel downloads (default: 8)")
    parser.add_argument("--retries", type=int, default=5,
                        help="attempts per image (default: 5)")
    parser.add_argument("--timeout", type=float, default=60.0,
                        help="per-request timeout in seconds (default: 60)")
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="skip non-empty existing files (default: on)")
    parser.add_argument("--verify-sha256", action="store_true",
                        help="verify IMAGE_IDS.json's sorted image-file-list SHA256, "
                             "and per-file SHA256 when the manifest provides one")
    parser.add_argument("--split", choices=["all", "val", "caption_train"], default="all",
                        help="which id list to download (default: all)")
    parser.add_argument("--ids", nargs="+", default=None,
                        help="download only these ids (stems or <id>.jpg)")
    parser.add_argument("--limit", type=int, default=None,
                        help="download at most N selected ids")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    print("Official COCO 2017 dataset page: https://cocodataset.org/#download")
    print(f"Image source (official COCO server): {args.base_url}/<id>.jpg")
    print("Files are downloaded from the official source; this repository does not")
    print("redistribute or re-license the images.")
    print()

    if not args.ids_file.exists():
        print(f"ERROR: manifest not found: {args.ids_file}", file=sys.stderr)
        return 2
    data = load_ids(args.ids_file)

    if args.verify_sha256:
        verify_manifest(data, args.ids_file)
        file_sha_map = data.get("image_sha256") or {}
    else:
        file_sha_map = {}

    ids = select_ids(data, args.split, args.ids)
    if args.limit is not None:
        ids = ids[: max(args.limit, 0)]
    if not ids:
        print("ERROR: no image ids selected", file=sys.stderr)
        return 2

    args.dest.mkdir(parents=True, exist_ok=True)
    print(f"Fetching {len(ids)} image(s) into {args.dest} with {args.workers} worker(s)")

    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(
                download_one,
                image_id,
                args.dest,
                args.base_url,
                max(1, args.retries),
                args.timeout,
                args.skip_existing,
                args.verify_sha256,
                file_sha_map.get(image_id),
            ): image_id
            for image_id in ids
        }
        for future in as_completed(futures):
            try:
                image_id, status = future.result()
            except Exception as exc:  # defensive: keep other downloads running
                image_id = futures[future]
                status = f"FAILED unexpected {type(exc).__name__}: {exc}"
            results.append((image_id, status))
            print(f"  [{image_id}] {status}")

    ok = sum(1 for _, status in results if status.startswith(("OK", "SKIP")))
    failed = [(image_id, status) for image_id, status in results if status.startswith("FAILED")]
    sha_mismatch = [(image_id, status) for image_id, status in results
                    if status.startswith("SHA_MISMATCH")]
    total_bytes = sum(
        (args.dest / f"{image_id}.jpg").stat().st_size
        for image_id, status in results
        if status.startswith(("OK", "SKIP")) and (args.dest / f"{image_id}.jpg").exists()
    )

    print()
    print(f"Summary: {ok}/{len(results)} present, {len(failed)} failed, "
          f"{len(sha_mismatch)} sha mismatch, {total_bytes} bytes on disk")
    if failed:
        for image_id, status in failed:
            print(f"  FAILED {image_id}: {status}", file=sys.stderr)
        return 1
    if sha_mismatch:
        for image_id, status in sha_mismatch:
            print(f"  SHA_MISMATCH {image_id}: {status}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())