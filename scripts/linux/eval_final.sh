#!/usr/bin/env bash
# Evaluasi val penuh (26.256 patch) — angka resmi untuk Bab IV.
#
# Pemakaian:
#   bash scripts/linux/eval_final.sh                 # model utama
#   bash scripts/linux/eval_final.sh edsr            # model pembanding
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || { echo "venv belum ada — jalankan bash scripts/linux/setup_env.sh"; exit 1; }

TARGET="${1:-main}"
mkdir -p results/metrics outputs/logs
STAMP="$(date +%Y%m%d_%H%M%S)"

if [ "$TARGET" = "main" ]; then
  "$PY" -u backend/scripts/evaluate_final.py 2>&1 | tee "outputs/logs/eval_main_${STAMP}.log"
else
  "$PY" -u backend/scripts/evaluate_arch.py --arch "$TARGET" 2>&1 | tee "outputs/logs/eval_${TARGET}_${STAMP}.log"
fi
