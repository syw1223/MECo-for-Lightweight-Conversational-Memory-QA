#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${LIGHTMEM_QWEN_MODEL_DIR:-./models/Qwen3-30B-A3B-Instruct-2507}"
mkdir -p "$MODEL_DIR"

HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}" \
HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}" \
huggingface-cli download Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --local-dir "$MODEL_DIR" \
  --max-workers "${LIGHTMEM_DOWNLOAD_WORKERS:-2}"
