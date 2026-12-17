#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

LOG_ROOT="${LOG_ROOT:-./run_logs}"
mkdir -p "$LOG_ROOT"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1

DATABASE_3K="${DATABASE_3K:-./Database/AGIQA-3k}"
DATABASE_2023="${DATABASE_2023:-./Database/AIGCIQA2023}"
DATABASE_PKU="${DATABASE_PKU:-./Database/pkuI2I}"

IMAGE_3K="${IMAGE_3K:-./data/AGIQA-3k/Image}"
IMAGE_2023="${IMAGE_2023:-./data/AIGCIQA2023/Image}"
IMAGE_PKU="${IMAGE_PKU:-./data/PKU-AIGIQA-4K/I2I/Generated_image/All}"

run_step() {
  local name="$1"
  shift
  echo
  echo "============================================================"
  echo "Start ${name}: $(date)"
  echo "============================================================"
  "$@"
  echo "============================================================"
  echo "Finish ${name}: $(date)"
  echo "============================================================"
}

run_step "AGIQA-3K 10 splits (fold 1-10, early_stop=20)" \
  python -u train_blip_dual_regressor.py \
    --database_root "$DATABASE_3K" \
    --image_root "$IMAGE_3K" \
    --output_dir ./outputs_blip_dual_10splits_3k \
    --device cuda:0 \
    --epochs 100 \
    --batch_size 8 \
    --train_patch 8 \
    --val_patch 15 \
    --backbone_lr 1e-5 \
    --new_lr 2e-5 \
    --freeze_mode partial \
    --fix_rate 0.5 \
    --num_sessions 10 \
    --session_start 1 \
    --session_end 10 \
    --early_stop 20

run_step "AIGCIQA2023 10 splits (fold 1-10, early_stop=10)" \
  python -u train_blip_dual_regressor_2023.py \
    --database_root "$DATABASE_2023" \
    --image_root "$IMAGE_2023" \
    --output_dir ./outputs_blip_dual_10splits_2023 \
    --device cuda:0 \
    --epochs 100 \
    --batch_size 6 \
    --train_patch 8 \
    --val_patch 15 \
    --backbone_lr 1e-5 \
    --new_lr 2e-5 \
    --freeze_mode partial \
    --fix_rate 0.5 \
    --num_sessions 10 \
    --session_start 1 \
    --session_end 10 \
    --early_stop 10

run_step "PKU-I2I 10 splits (fold 1-10, early_stop=10)" \
  python -u train_blip_dual_regressor_pku.py \
    --database_root "$DATABASE_PKU" \
    --image_root "$IMAGE_PKU" \
    --output_dir ./outputs_blip_dual_10splits_pku \
    --device cuda:0 \
    --epochs 100 \
    --batch_size 6 \
    --train_patch 8 \
    --val_patch 15 \
    --backbone_lr 1e-5 \
    --new_lr 2e-5 \
    --freeze_mode partial \
    --fix_rate 0.5 \
    --num_sessions 10 \
    --session_start 1 \
    --session_end 10 \
    --early_stop 10

echo
echo "============================================================"
echo "All runs finished at: $(date)"
echo "Reference logs (means over 10 splits) are under ./results/"
echo "============================================================"
