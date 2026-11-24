#!/usr/bin/env bash
# Latih tiga model pada dataset QA_PIXEL dengan protokol identik (DEC-016).
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

PY=.venv/Scripts/python.exe
D=dataset/processed/patches_qa
P=dataset/processed/patches_qa_packed

echo "=============================================================="
echo "TRAINING PADA DATASET QA_PIXEL (batch 32 seragam)"
echo "=============================================================="
date "+MULAI %H:%M:%S"

echo "--- 1/3 ResidualThermalSR ---"
$PY backend/scripts/train_exp_001.py \
  --data-dir "$D" --packed "$P" \
  --checkpoint-dir outputs/checkpoints_qa \
  --epochs 50 --batch-size 32 --num-workers 0 \
  --metric-subset 1024 --allow-overwrite

echo "--- 2/3 EDSR ---"
$PY backend/scripts/train_comparison_models.py --arch edsr \
  --data-dir "$D" --packed "$P" \
  --out-dir outputs/checkpoints_cmp_edsr_qa \
  --epochs 50 --batch-size 32 --num-workers 0 \
  --metric-subset 1024 --allow-overwrite

echo "--- 3/3 ESPCN ---"
$PY backend/scripts/train_comparison_models.py --arch espcn \
  --data-dir "$D" --packed "$P" \
  --out-dir outputs/checkpoints_cmp_espcn_qa \
  --epochs 50 --batch-size 32 --num-workers 0 \
  --metric-subset 1024 --allow-overwrite

date "+SELESAI %H:%M:%S"