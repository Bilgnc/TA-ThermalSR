#!/usr/bin/env bash
# Setup environment Linux untuk training Thermal SR (PC server kampus).
#
# Pemakaian:
#   bash scripts/linux/setup_env.sh              # default CUDA 12.6
#   CUDA_TAG=cu121 bash scripts/linux/setup_env.sh
#   CUDA_TAG=cpu   bash scripts/linux/setup_env.sh
#
# Cek dulu versi CUDA driver di server:  nvidia-smi | head -4
# (kolom "CUDA Version" = versi runtime maksimum yang didukung driver).
set -euo pipefail

CUDA_TAG="${CUDA_TAG:-cu126}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

echo "==> Project root : $ROOT"
echo "==> CUDA tag     : $CUDA_TAG"

if ! command -v python3 >/dev/null; then
  echo "ERROR: python3 tidak ditemukan. Pasang dulu (apt/dnf/module load)." >&2
  exit 1
fi
python3 --version

# Debian/Ubuntu sering belum punya modul venv:
if ! python3 -c "import venv" 2>/dev/null; then
  echo "ERROR: modul venv tidak ada. Minta admin: apt install python3-venv" >&2
  exit 1
fi

if [ ! -d .venv ]; then
  echo "==> Membuat venv .venv"
  python3 -m venv .venv
fi
PY="$ROOT/.venv/bin/python"
"$PY" -m pip install --upgrade pip

if [ "$CUDA_TAG" = "cpu" ]; then
  echo "==> Memasang PyTorch CPU"
  "$PY" -m pip install torch torchvision
else
  echo "==> Memasang PyTorch ($CUDA_TAG)"
  "$PY" -m pip install torch torchvision \
    --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
fi

echo "==> Memasang dependensi lain (requirements-linux.txt)"
"$PY" -m pip install -r requirements-linux.txt

echo
echo "==> Verifikasi"
"$PY" - <<'EOF'
import sys
print("python     :", sys.version.split()[0])
try:
    import torch
    print("torch      :", torch.__version__, "| cuda build:", torch.version.cuda)
    print("cuda ready :", torch.cuda.is_available())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print("gpu        :", p.name, f"{p.total_memory/1e9:.1f} GB")
except Exception as exc:
    print("torch GAGAL:", exc)
EOF

echo
echo "Selesai. Langkah berikutnya:"
echo "  bash scripts/linux/check.sh"
