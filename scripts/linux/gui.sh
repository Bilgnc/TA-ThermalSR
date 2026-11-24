#!/usr/bin/env bash
# Jalankan GUI Streamlit di server (headless) lalu akses dari laptop via SSH tunnel.
#
# Di server:   bash scripts/linux/gui.sh
# Di laptop:   ssh -L 8501:localhost:8501 user@server
#              lalu buka http://localhost:8501
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || { echo "venv belum ada — jalankan bash scripts/linux/setup_env.sh"; exit 1; }

PORT="${PORT:-8501}"
export MPLBACKEND=Agg
echo "Streamlit di port $PORT (headless). Akses via SSH tunnel: ssh -L ${PORT}:localhost:${PORT} user@server"
exec "$PY" -m streamlit run frontend/app.py \
  --server.port "$PORT" --server.headless true --server.address 127.0.0.1
