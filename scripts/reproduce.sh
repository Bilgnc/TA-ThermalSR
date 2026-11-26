#!/usr/bin/env bash
# Reproduksi sekali jalan — dari patch sampai angka Bab IV.
#
# Sebelumnya perintah tersebar di README §5 (5 blok) dan pembimbing harus menyalin
# satu per satu. Skrip ini menjalankan rantai yang sama secara berurutan, dengan
# pemeriksaan di setiap langkah.
#
# PEMAKAIAN
#   bash scripts/reproduce.sh                 # dari awal: praproses -> latih -> evaluasi -> analisis
#   bash scripts/reproduce.sh --dari-evaluasi # lewati praproses & latih, pakai checkpoint exp_004
#   bash scripts/reproduce.sh --cek           # hanya periksa artefak, tidak menjalankan apa pun
#
# Waktu: praproses ±3 menit, latih ±8 menit (30 epoch, early stopping), evaluasi ±1 menit,
# analisis ±2 menit — total ±15 menit pada RTX 2060. Tanpa GPU, latih bisa >1 jam.
#
# Skrip ini TIDAK mengubah hasil resmi: latih menulis ke folder checkpoint exp_004 yang
# sudah ada hanya bila --dari-awal diberikan DAN folder itu kosong. Untuk pengulangan
# seed, pakai --seed bareng --checkpoint-dir terpisah (lihat docs/hasil_multi_seed_*.md).
set -u
cd "$(dirname "$0")/.." || exit 1

PY=".venv/Scripts/python.exe"
[ -x "$PY" ] || PY="python"

MODE="penuh"
case "${1:---penuh}" in
  --cek)            MODE="cek" ;;
  --dari-evaluasi)  MODE="evaluasi" ;;
  --penuh|"")       MODE="penuh" ;;
  *) echo "opsi tidak dikenal: $1"; echo "pakai: --penuh | --dari-evaluasi | --cek"; exit 2 ;;
esac

langkah=0
gagal() { echo; echo "GAGAL pada langkah: $1"; echo "Lihat pesan di atas."; exit 1; }
lapor() { langkah=$((langkah+1)); echo; echo "=== [$langkah] $1 ==="; }

if [ "$MODE" = "cek" ]; then
  echo "=== Memeriksa artefak yang diperlukan ==="
  rc=0
  for f in \
    dataset/processed/ee_patches_256/manifest.json \
    dataset/splits/ee_256_split.json \
    configs/exp_004.yaml \
    outputs/checkpoints/exp_004/best_model.pth \
    results/exp_004/eval_test.json \
    results/exp_004/analisis_bab4.json \
    results/exp_004/multi_seed.json \
  ; do
    if [ -e "$f" ]; then echo "  ADA        $f"; else echo "  TIDAK ADA  $f"; rc=1; fi
  done
  echo
  if [ ! -f dataset/processed/ee_patches_256/manifest.json ]; then
    echo "Catatan: dataset penuh (1,5 GB) memang tidak disertakan di repository ini."
    echo "         Untuk memeriksa bahwa program berjalan tanpa dataset, pakai:"
    echo "           python scripts/verifikasi_cepat.py"
    echo "         Skrip itu memakai subset 30 patch di dataset/uji_verifikasi/ (±5 detik)."
    echo
  fi
  echo "Jalankan tanpa --cek untuk mereproduksi dari awal."
  exit $rc
fi

if [ "$MODE" = "penuh" ]; then
  lapor "Praproses: dataset mentah -> patch 256/64"
  if [ -f dataset/processed/ee_patches_256/manifest.json ]; then
    echo "  manifest sudah ada — dilewati."
    echo "  (jalankan ulang manual bila dataset mentah berubah:"
    echo "   $PY backend/scripts/preprocess_ee_patches.py --input <folder> --out dataset/processed/ee_patches_256)"
  else
    echo "  Dataset mentah tidak disertakan di repo (931 MB). Unduh dari Google Drive"
    echo "  pembimbing, letakkan di EE_Downloads/, lalu jalankan:"
    echo "   $PY backend/scripts/preprocess_ee_patches.py --input EE_Downloads --out dataset/processed/ee_patches_256"
    gagal "praproses (dataset mentah tidak ada)"
  fi

  lapor "Latih model utama (exp_004, L1 + AdamW 5e-4, 30 epoch)"
  if [ -f outputs/checkpoints/exp_004/best_model.pth ]; then
    echo "  checkpoint sudah ada — dilewati agar angka resmi tidak tertimpa."
    echo "  Untuk melatih ulang dari nol, pindahkan dulu folder exp_004 ke nama lain."
  else
    "$PY" backend/scripts/train_exp_001.py \
        --config configs/exp_004.yaml \
        --data-dir dataset/processed/ee_patches_256 || gagal "latih"
  fi
fi

lapor "Evaluasi pada split uji (904 patch Jawa Timur)"
"$PY" backend/scripts/evaluate_ee_patches.py \
    --config configs/exp_004.yaml \
    --split test \
    --ckpt outputs/checkpoints/exp_004/best_model.pth \
    --out results/exp_004/eval_test.json || gagal "evaluasi"

lapor "Analisis Bab IV (Wilcoxon, tekstur, per tanggal)"
"$PY" backend/scripts/analisis_ee_bab4.py || gagal "analisis"

lapor "Ekspor tabel CSV (untuk pemeriksaan manual)"
"$PY" backend/scripts/ekspor_tabel_csv.py || gagal "ekspor CSV"

lapor "Periksa angka terhadap nilai yang diharapkan"
"$PY" - <<'PYCEK' || gagal "pemeriksaan angka"
import json, sys
d = json.load(open("results/exp_004/eval_test.json", encoding="utf-8"))
psnr = d["model"]["psnr_stats"]["mean"]
bic = d["bicubic"]["psnr_stats"]["mean"]
delta = psnr - bic
n = d["_meta"]["n_patches"]
print(f"  patch uji   : {n}")
print(f"  PSNR model  : {psnr:.3f} dB")
print(f"  PSNR bicubic: {bic:.3f} dB")
print(f"  selisih     : {delta:+.3f} dB")
# Toleransi longgar: yang diperiksa adalah kesesuaian orde, bukan digit terakhir.
# Angka resmi: 55,579 / 54,067 / +1,513 pada 904 patch.
ok = (n == 904 and abs(psnr - 55.579) < 0.05 and abs(bic - 54.067) < 0.05)
print(f"  status      : {'COCOK' if ok else 'TIDAK COCOK dengan angka resmi'}")
sys.exit(0 if ok else 1)
PYCEK

lapor "Selesai"
echo "  Angka resmi: results/exp_004/eval_test.json"
echo "  Analisis   : results/exp_004/analisis_bab4.json"
echo "  Tabel CSV  : results/exp_004/tabel_4_*.csv"
echo "  Pembanding : docs/ANGKA_RESMI.md · naskah Bab IV"
