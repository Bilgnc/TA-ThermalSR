#!/usr/bin/env bash
# Pre-flight check sebelum job panjang. Exit 1 bila NOT READY.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || { echo "venv belum ada — jalankan bash scripts/linux/setup_env.sh"; exit 1; }

export MPLBACKEND=Agg            # tidak ada display di server → render ke file
exec "$PY" backend/scripts/check_env.py "$@"
