#!/usr/bin/env bash
# Evaluasi tiga model pada dataset QA_PIXEL + uji berpasangan + gambar 4.2/4.3.
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

PY=.venv/Scripts/python.exe
D=dataset/processed/patches_qa
P=dataset/processed/patches_qa_packed
M=results/metrics

echo "=============================================================="
echo "EVALUASI DATASET QA_PIXEL"
echo "=============================================================="
date "+MULAI %H:%M:%S"

echo "--- 1/4 metrik model utama ---"
$PY backend/scripts/evaluate_final.py \
  --patches "$D" --ckpt outputs/checkpoints_qa/best_model.pth \
  --out "$M/final_results_qa_val_full.json" \
  --dump-per-patch "$M/per_patch_qa_val.npz"

echo "--- 2/4 EDSR ---"
$PY backend/scripts/evaluate_arch.py --arch edsr \
  --ckpt outputs/checkpoints_cmp_edsr_qa/best_model.pth \
  --out "$M/final_results_edsr_qa_val_full.json" --packed "$P"

echo "--- 3/4 ESPCN ---"
$PY backend/scripts/evaluate_arch.py --arch espcn \
  --ckpt outputs/checkpoints_cmp_espcn_qa/best_model.pth \
  --out "$M/final_results_espcn_qa_val_full.json" --packed "$P"

echo "--- 4/4 uji berpasangan ---"
$PY backend/scripts/paired_comparison.py --packed "$P" \
  --ckpt-main outputs/checkpoints_qa/best_model.pth \
  --ckpt-edsr outputs/checkpoints_cmp_edsr_qa/best_model.pth \
  --ckpt-espcn outputs/checkpoints_cmp_espcn_qa/best_model.pth \
  --out "$M/paired_comparison_qa_val_full.json" --dump-per-patch

date "+SELESAI %H:%M:%S"