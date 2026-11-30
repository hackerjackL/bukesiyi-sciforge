# COCO 2017 caption subset — provenance and rebuild

This directory holds a **2000-image subset of COCO 2017 `train2017`** plus local
conversation annotations and a caption-training file derived from the official
COCO captions. It is not the full COCO dataset, and it is not a new dataset
release.

## Official source

- COCO dataset download page: **https://cocodataset.org/#download**
- Official captions archive:
  `http://images.cocodataset.org/annotations/annotations_trainval2017.zip`
  (contains `annotations/captions_train2017.json`)
- Exact image URL used by this repository:
  **`http://images.cocodataset.org/train2017/<id>.jpg`**

`<id>` is the 12-digit zero-padded COCO image id, e.g.
`http://images.cocodataset.org/train2017/000000000086.jpg`. This is the same
`coco_url` recorded in the official COCO annotation files.

## Competition context (attachment 4)

Within the competition materials, **附件4 (Attachment 4) provides the COCO2017
dataset**; the official training PDF uses COCO2017 + LLaVA-Instruct-150K. This
statement is recorded in `reports/final/COCO_EVAL.md`. The subset under this
directory is a local convenience copy for training/evaluation, not a separately
licensed distribution.

## Licensing

- **COCO annotations** (including `captions_train2017.json`) are released by the
  COCO Consortium under the **Creative Commons Attribution 4.0 License
  (CC BY 4.0)**, per the COCO terms of use.
- **Images** were collected from Flickr and are hosted by the COCO image server.
  Each image retains the terms of its owner. The official annotation records
  contain a `flickr_url` per image; consult that and the individual image license
  before any redistribution or non-research use.
- This repository **does not re-license the images** and does not claim ownership
  of them. Nothing here changes the upstream COCO/Flickr terms. The images are
  committed locally only to make the training subset reproducible.

If you use this data, cite COCO:

> Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D.,
> Dollár, P., & Zitnick, C. L. (2014). Microsoft COCO: Common Objects in Context.
> *ECCV 2014*.

## Local layout

```
data/COCO/
├── annotations/
│   └── captions_train2017.json        # official captions, ~88 MB (gitignored)
├── dataset/
│   ├── COCO2017/train2017/            # 2000 tracked .jpg files (~312 MB)
│   ├── annotations_slim.json          # 2000 conversation records
│   ├── annotations_train.json         # 1800-record conversation train split
│   ├── annotations_val.json           # 200-record held-out split
│   └── annotations_caption_train.json # 9000 caption records (derived)
├── build_caption_data.py              # deterministic caption builder
├── IMAGE_IDS.json                     # exact image-id manifest + counts/hash
└── README.md                          # this file
```

`data/COCO/annotations/` is gitignored (the official captions archive is large).
The image files under `dataset/COCO2017/train2017/` are tracked.

## Counts

| item | count |
|---|---|
| local images | 2000 |
| `annotations_slim.json` conversation records | 2000 |
| val image ids | 200 |
| train image ids (`slim` minus `val`) | 1800 |
| caption-training records | 9000 |
| unique caption-training images | 1799 |

All images referenced by `annotations_slim.json` exist locally; the local image
set and the `annotations_slim.json` image set are identical.

## Why 9000 caption records over only 1799 images

- 1794 images have the usual **5** official captions and **5** images have **6**
  official captions: `1794 × 5 + 5 × 6 = 9000`. COCO `train2017` annotates a
  handful of images more than five times (the five here are image ids `49283`,
  `109095`, `240967`, `371260`, `580579`).
- The train split has **1800** images, but image `000000287608` — the final
  record of `annotations_train.json` — is **absent** from the shipped caption
  file. Its official captions do exist; the omission looks like an off-by-one
  drop in the original generator, not a data decision.

`build_caption_data.py` reproduces the shipped file exactly by excluding
`000000287608` by default. Pass `--include-all-train` to include it (9005
records). This quirk is deliberately preserved rather than silently changing the
training data.

## Rebuild

### 1. Official captions

Download and extract the official 2017 annotations (not tracked):

```bash
curl -O http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip annotations_trainval2017.zip annotations/captions_train2017.json \
  -d data/COCO/annotations/
# -> data/COCO/annotations/captions_train2017.json
```

### 2. Caption training file

```bash
# Verify the tracked file is reproduced byte-for-byte.
python3 data/COCO/build_caption_data.py --verify-existing

# Deterministic rebuild to a scratch path (do not overwrite the tracked file
# unless you intend to update the training data).
python3 data/COCO/build_caption_data.py --out /tmp/annotations_caption_train.json

# Include the dropped train image (9005 records; does not reproduce the tracked file).
python3 data/COCO/build_caption_data.py --include-all-train \
  --out /tmp/annotations_caption_train_all.json
```

The builder uses the exact prompt
`"<image>\nWrite one short, literal caption for this image."`, takes each
image's official captions in official annotation order, and applies
`str.strip()` to each caption. With defaults it is byte-identical to the tracked
file:

```
size     2685283 bytes
sha256   7bcfc61d5cd4cf58f402158e2724090f24d0871e79c4dc27dd26093c00ba78dc
```

Relevant arguments: `--captions`, `--slim`, `--val`, `--out`,
`--verify-existing`, plus `--order-from`, `--drop-image-ids`, and
`--include-all-train`.

### 3. Images

`IMAGE_IDS.json` lists the exact ids. Fetch only those files from the official
server:

```bash
# Download all 2000 ids into the default directory (skips existing files).
python3 scripts/fetch_coco_images.py --verify-sha256

# Download a few ids into /tmp, e.g. for a smoke test.
python3 scripts/fetch_coco_images.py \
  --ids 000000000086 000000000154 000000000326 \
  --dest /tmp/coco_fetch_test --workers 3 --verify-sha256
```

The fetcher uses `http://images.cocodataset.org/train2017/<id>.jpg`, retries
failed downloads with exponential backoff, skips non-empty existing files
(`--no-skip-existing` to overwrite), and rejects responses that are not JPEGs.
`--verify-sha256` checks the manifest's sorted image-file-list hash before
fetching (and any per-file hashes if a future manifest provides them).

## `IMAGE_IDS.json`

- `all_image_ids`: 2000 sorted zero-padded ids.
- `val_ids`: 200 sorted ids from `annotations_val.json`.
- `caption_train_ids`: 1799 sorted ids present in the caption file.
- `caption_train_missing_ids`: `["000000287608"]`.
- `image_file_list_sha256`: SHA256 over
  `"\n".join(sorted("<id>.jpg"))` with **no trailing newline**:
  `61469b83388022f99c3acb882ded8bc93fc6b1a1c0406a150be721af978efaf7`.

## Notes

- The 2000 conversation records and their 1800/200 split are local artifacts;
  only the caption-training file is derived from official COCO captions.
- Do not describe these images as re-licensed by this project. They remain
  subject to COCO's terms and the individual Flickr image licenses.
## Self-contained evaluation

`data/eval/coco_caption_refs200.json` freezes the 200 held-out image ids and
their 5 official captions each (1000 references). `eval_coco_official.py` reads
this file by default, so the official-format BLEU-4 / ROUGE-L / CIDEr run does
not need the 88 MB `captions_train2017.json` at evaluation time. The frozen
refs are identical to the `refs` field of `reports/final/coco_official_caption.json`
(verified: 200/200 images, 0 mismatches).

```bash
python3 evaluation/final/eval_coco_official.py \
  --model-path save_path_coco_caption/hf_export --tag caption
```

To rebuild the refs from the official file instead, omit `--refs` and pass
`--ann /path/to/captions_train2017.json`.
