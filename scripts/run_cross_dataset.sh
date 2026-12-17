#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1

TRAIN_DATASET="${TRAIN_DATASET:-all}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs_cross}"

python -u cross_dataset_blip.py \
  --train_dataset "$TRAIN_DATASET" \
  --output_dir "$OUTPUT_DIR" \
  --device cuda:0 \
  --epochs 100 \
  --batch_size 6 \
  --train_patch 8 \
  --val_patch 15 \
  --backbone_lr 1e-5 \
  --new_lr 2e-5 \
  --freeze_mode partial \
  --fix_rate 0.5 \
  --patience 10
