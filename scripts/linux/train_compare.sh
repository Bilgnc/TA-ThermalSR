#!/usr/bin/env bash
# Training model pembanding Bab IV (ESPCN/EDSR/VDSR) di Linux.
#
# PENTING: setelan AMP & workers WAJIB sama untuk semua model yang masuk tabel.
#
# Pemakaian:
#   bash scripts/linux/train_compare.sh edsr
#   bash scripts/linux/train_compare.sh espcn edsr
#   SMOKE=1 EPOCHS=2 bash scripts/linux/train_compare.sh espcn
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || { echo "venv belum ada — jalankan bash scripts/linux/setup_env.sh"; exit 1; }

if [ "$#" -eq 0 ]; then
  echo "Pakai: bash scripts/linux/train_compare.sh <arch> [arch...]   arch: espcn|edsr|vdsr|residual"
  exit 1
fi

WORKERS="${WORKERS:-8}"
EPOCHS="${EPOCHS:-}"
METRIC_SUBSET="${METRIC_SUBSET:-2000}"
SMOKE="${SMOKE:-0}"

mkdir -p outputs/logs
STAMP="$(date +%Y%m%d_%H%M%S)"

for ARCH in "$@"; do
  ARGS=(-u backend/scripts/train_comparison_models.py --arch "$ARCH"
        --num-workers "$WORKERS" --metric-subset "$METRIC_SUBSET" --amp)
  [ -n "$EPOCHS" ] && ARGS+=(--epochs "$EPOCHS")
  if [ "$SMOKE" = "1" ]; then
    ARGS+=(--out-dir "outputs/checkpoints/_smoke_${ARCH}_${STAMP}")
  fi
  LOG="outputs/logs/cmp_${ARCH}_${STAMP}.log"
  echo "==> $ARCH → $LOG"
  "$PY" "${ARGS[@]}" 2>&1 | tee "$LOG"
done

echo
echo "Evaluasi val penuh (angka resmi):"
echo "  bash scripts/linux/eval_final.sh <arch|main>"
