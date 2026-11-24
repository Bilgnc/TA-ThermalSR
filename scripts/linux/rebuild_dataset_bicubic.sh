#!/usr/bin/env bash
# Bangun dataset BARU dengan degradasi bicubic 4x (tanpa menimpa dataset lama).
# Pemakaian:  bash scripts/linux/rebuild_dataset_bicubic.sh [n_scene_uji]
set -euo pipefail
cd "$(dirname "$0")/../.."

OUT="${TA_OUTPUT_DIR:-dataset/processed/patches_bicubic}"
LIMIT="${1:-0}"
if [ -e "$OUT" ] && [ "$LIMIT" = "0" ]; then
  echo "[!] $OUT sudah ada. Hapus/pindahkan dulu, atau jalankan dengan argumen jumlah scene untuk uji."
  exit 2
fi

echo "== Rebuild dataset: LR bicubic (order=3, anti_alias) -> $OUT"
TA_LR_MODE=bicubic TA_OUTPUT_DIR="$OUT" TA_MAX_SCENES="$LIMIT" \
  python backend/scripts/preprocess_java_patches.py

echo
echo "== Verifikasi cepat: LR harus = bicubic, bukan subsampling"
python - <<'PY'
import glob, os
import numpy as np
from skimage.transform import resize
hp = sorted(glob.glob(os.path.join(os.environ.get("TA_OUTPUT_DIR","dataset/processed/patches_bicubic"), "train", "hr", "*.npy")))[0]
hr = np.load(hp)
lr = np.load(os.path.join(os.path.dirname(os.path.dirname(hp)), "lr", os.path.basename(hp)))
bic = resize(hr, (lr.shape[0], lr.shape[1]), order=3, anti_aliasing=True, preserve_range=True)
print("  LR == bicubic   ?", np.allclose(lr, bic, atol=1e-5))
print("  LR == subsample ?", np.allclose(lr, hr[::4, ::4]))
assert np.allclose(lr, bic, atol=1e-5), "dataset belum memakai bicubic!"
print("  OK: protokol sesuai")
PY
