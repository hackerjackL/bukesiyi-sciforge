#!/usr/bin/env bash
# Fetch the app-idea SFT from the AtomGit `latest` release (main) and verify
# SHA256; the COCO caption export is opt-in.
# The base model is git LFS and is handled by bootstrap.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
TAG="${TAG:-latest}"
REPO="${REPO:-GewisLab/qwen3_5_0.8B_ascend}"
CAP_ASSET="${CAP_ASSET:-qwen3.5-0.8b-coco-caption.tar.gz}"
APP_ASSET="${APP_ASSET:-qwen3.5-0.8b-app-idea.tar.gz}"
CAP_SHA="2ab221997ea29af7a05534fbedecdef5399b29bea93e2b592e8a9d34b59ac7fd"
APP_SHA="698bb241d1c73c9400998c4d00d61d2dbdff765654c91dcc39f9a44b6bd565fa"

log() { printf '[fetch] %s\n' "$*"; }

download() { # asset dest
  local asset=$1 dest=$2
  if command -v ag-cli >/dev/null 2>&1; then
    ag-cli release download "$REPO" "$TAG" "$asset" -o "$dest" --overwrite && return 0
  fi
  curl -fL --retry 3 --max-time 1800 \
    "https://atomgit.com/$REPO/releases/download/$TAG/$asset" -o "$dest"
}

extract() { # tarball target
  local tar=$1 target=$2
  mkdir -p "$target"
  tar -xzf "$tar" -C "$target"
}

verify() { # file expected
  local f=$1 want=$2 got
  got=$(sha256sum "$f" | awk '{print $1}')
  if [ "$got" != "$want" ]; then
    log "SHA256 mismatch for $f"
    log "  want $want"
    log "  got  $got"
    return 1
  fi
  log "verified $(basename "$(dirname "$f")")/$(basename "$f")"
}

if [ ! -f save_path_app_idea/hf_export/model.safetensors ]; then
  log "downloading $APP_ASSET"
  tmp=$(mktemp -d)
  download "$APP_ASSET" "$tmp/app.tar.gz"
  extract "$tmp/app.tar.gz" save_path_app_idea
  rm -rf "$tmp"
fi
verify save_path_app_idea/hf_export/model.safetensors "$APP_SHA"

if [ "${WITH_CAPTION:-0}" = "1" ] && [ ! -f save_path_coco_caption/hf_export/model.safetensors ]; then
  log "downloading $CAP_ASSET"
  tmp=$(mktemp -d)
  download "$CAP_ASSET" "$tmp/cap.tar.gz"
  extract "$tmp/cap.tar.gz" save_path_coco_caption
  rm -rf "$tmp"
fi
if [ -f save_path_coco_caption/hf_export/model.safetensors ]; then
  verify save_path_coco_caption/hf_export/model.safetensors "$CAP_SHA"
fi

log "done"