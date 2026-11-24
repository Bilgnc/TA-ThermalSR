#!/usr/bin/env bash
# Training model utama (exp_001) di Linux — log ke file bertimestamp, aman
# dijalankan dalam tmux/nohup.
#
# Pemakaian:
#   bash scripts/linux/train_main.sh                       # 50 epoch penuh
#   EPOCHS=3 SMOKE=1 bash scripts/linux/train_main.sh      # smoke ke folder _smoke
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || { echo "venv belum ada — jalankan bash scripts/linux/setup_env.sh"; exit 1; }

WORKERS="${WORKERS:-8}"
EPOCHS="${EPOCHS:-}"
METRIC_SUBSET="${METRIC_SUBSET:-2000}"
AMP_FLAG="${AMP_FLAG:---amp}"
SMOKE="${SMOKE:-0}"

mkdir -p outputs/logs
STAMP="$(date +%Y%m%d_%H%M%S)"

ARGS=(-u backend/scripts/train_exp_001.py --num-workers "$WORKERS"
      --metric-subset "$METRIC_SUBSET")
[ -n "$AMP_FLAG" ] && ARGS+=("$AMP_FLAG")
[ -n "$EPOCHS" ] && ARGS+=(--epochs "$EPOCHS")

if [ "$SMOKE" = "1" ]; then
  # Run pendek WAJIB ke folder terpisah supaya tidak menimpa best_model.pth resmi
  # (script akan menolak sendiri; ini sabuk pengaman kedua).
  ARGS+=(--checkpoint-dir "outputs/checkpoints/_smoke_${STAMP}")
  LOG="outputs/logs/smoke_main_${STAMP}.log"
else
  LOG="outputs/logs/train_main_${STAMP}.log"
fi

echo "Log: $LOG"
"$PY" "${ARGS[@]}" 2>&1 | tee "$LOG"
