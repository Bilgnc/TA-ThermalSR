# Pengulangan Multi-Seed Model Utama (exp_004) — 2026-11-26

Tahap 12 audit. Menjawab satu pertanyaan: apakah keunggulan **+1,51 dB** adalah sifat
model, atau kebetulan satu undian inisialisasi?

## Cara dijalankan

```bash
# seed 42 sudah ada (run resmi). Dua seed tambahan, folder checkpoint terpisah:
.venv/Scripts/python.exe backend/scripts/train_exp_001.py \
    --config configs/exp_004.yaml \
    --data-dir dataset/processed/ee_patches_256 \
    --seed 43 --checkpoint-dir outputs/checkpoints/exp_004_s43

# evaluasi ketiga seed pada split uji yang SAMA
.venv/Scripts/python.exe backend/scripts/evaluate_ee_patches.py \
    --config configs/exp_004.yaml --split test \
    --ckpt outputs/checkpoints/exp_004_s43/best_model.pth \
    --out results/exp_004/eval_test_s43.json \
    --dump-per-patch results/exp_004/per_patch_s43.npz

# agregasi
.venv/Scripts/python.exe backend/scripts/analisis_multi_seed.py
```

## Hasil

| Seed | Epoch terbaik | PSNR (dB) | Δ vs bicubic | SSIM | MAE (°C) | Menang vs bicubic |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 19 | 55,579 | +1,513 | 0,9904 | 0,1686 | 100 % |
| 43 | 10 | 55,580 | +1,513 | 0,9904 | 0,1683 | 100 % |
| 44 | 15 | 55,590 | +1,523 | 0,9904 | 0,1681 | 100 % |
| **Rerata** | — | **55,583** | **+1,516** | **0,9904** | **0,1683** | **100 %** |
| **Simpangan baku** | — | **0,006** | **0,006** | **0,00002** | **0,0002** | **0** |

- Rentang PSNR antar-seed: **0,010 dB** (55,579–55,590)
- Delta terendah: **+1,513 dB** — masih jauh di atas nol
- Baseline bicubic: **54,067 dB** (tetap, tanpa pelatihan)

## Yang dapat disimpulkan

1. **Keunggulan stabil.** Selisih terhadap bicubic 1,516 ± 0,006 dB. Simpangan baku
   antar-seed **0,006 dB** jauh di bawah selisih yang diklaim, sehingga keunggulan tidak
   dapat dijelaskan oleh pemilihan seed.
2. **Kemenangan menyeluruh pada ketiga seed.** Masing-masing menang di **seluruh 904
   patch** — bukan pola "menang tipis di banyak patch, kalah di sebagian".
3. **Angka resmi tetap sah.** Tabel 4.2 memakai seed 42, yang dipilih sebelum
   pengulangan ini dijalankan — bukan karena hasilnya terbaik. Kebetulan seed 44 yang
   tertinggi (55,590), dan justru **tidak** dipakai sebagai angka utama karena alasan itu.
4. **Urutan arsitektur tidak berubah.** Simpangan baku 0,006 dB jauh lebih kecil daripada
   jarak model utama ke EDSR (+1,298 dB), sehingga peringkat pada Tabel 4.2 stabil
   terhadap pilihan seed.

## Yang TIDAK diklaim

- **Pembanding tetap satu seed.** ESPCN, VDSR, dan EDSR belum diulang, jadi selisih
  antar-arsitektur masih mengandung ketidakpastian seed masing-masing model.
- **Split tetap satu.** Pengulangan seed tidak menguji variasi pembagian data; itu
  pekerjaan validasi silang spasial yang belum dilakukan.
- **Bukan bukti generalisasi.** Semua seed memakai 904 patch uji Jawa Timur yang sama.

## Catatan teknis

- Checkpoint terpisah: `outputs/checkpoints/exp_004_s{43,44}/best_model.pth`. SHA-256
  ketiga berkas berbeda, epoch terbaik 19/10/15 — bukti seed benar-benar berpengaruh.
- `--seed` tanpa `--checkpoint-dir` **ditolak** skrip (kode keluar 2), karena akan
  menimpa `best_model.pth` run resmi. Dijaga `tests/test_multi_seed_guard.py`.
- Seed 42 dievaluasi ulang ke berkas baru (`eval_test_s42.json`) sebagai pemeriksaan
  reproduksibilitas: hasilnya **+1,5125 dB**, identik dengan angka resmi (+1,513).
- Waktu: **342,3 s** (seed 43) dan **334,5 s** (seed 44). Keduanya berhenti oleh *early
  stopping* sebelum batas 50 epoch — seed 43 pada epoch 20, seed 44 pada epoch 25.

## Artefak

| Berkas | Isi |
|---|---|
| `results/exp_004/eval_test_s{42,43,44}.json` | metrik agregat per seed |
| `results/exp_004/per_patch_s{42,43,44}.npz` | metrik per patch (904 × 4 metode) |
| `results/exp_004/multi_seed.json` | agregasi: rerata, simpangan baku, rentang |
| `outputs/logs_multi_seed/train_s{43,44}.log` | log pelatihan |
| `outputs/logs_multi_seed/eval_s{42,43,44}.log` | log evaluasi |
