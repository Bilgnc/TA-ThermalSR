# dataset/uji_verifikasi — subset 30 patch untuk memeriksa program

Folder ini **bukan** dataset penelitian. Isinya 30 patch uji yang disalin dari dataset
asli (904 patch uji Jawa Timur) supaya program dapat dijalankan tanpa mengunduh 1,5 GB
data.

| Berkas | Isi |
|---|---|
| `test/hr/` | 30 patch HR 256 × 256 (float32, Celsius) |
| `test/lr/` | 30 patch LR 64 × 64, hasil degradasi bicubic 4× |
| `test/mask/` | mask valid per patch (1 = piksel sah, LST 250–345 K) |
| `manifest.json` | daftar patch, tanggal, dan protokol normalisasi |

## Cara pakai

```bash
python scripts/verifikasi_cepat.py          # model utama
python scripts/verifikasi_cepat.py --semua  # bandingkan 4 model
```

Atau langsung lewat evaluator:

```bash
python backend/scripts/evaluate_ee_patches.py \
    --config configs/exp_004.yaml \
    --data-dir dataset/uji_verifikasi --split test \
    --ckpt outputs/checkpoints/exp_004/best_model.pth \
    --out results/uji_verifikasi/eval_subset.json
```

## Angka ini BUKAN angka resmi

30 patch dipilih **merata per tanggal** (bukan 30 patch terbaik), tetapi tetap
berbeda dari angka resmi yang dihitung pada **904 patch**:

| | Subset 30 patch | Resmi 904 patch |
|---|---:|---:|
| PSNR model | ± 59,3 dB | **55,579 dB** |
| PSNR bicubic | ± 57,9 dB | 54,067 dB |
| Selisih | **± +1,38 dB** | **+1,513 dB** |
| Menang vs bicubic | 30/30 | 904/904 |

Selisih angka wajar: komposisi patch berbeda (subset ini kebetulan memuat patch yang
relatif lebih mudah — PSNR absolutnya lebih tinggi). **Yang diperiksa di sini adalah
arah dan besaran efek, bukan digitnya.** Angka resmi selalu dari 904 patch.

## Kenapa hanya 30 patch

Repo tidak memuat dataset asli karena berukuran 1,5 GB (dan 931 MB untuk berkas
mentah). 30 patch x (HR + LR + mask) ≈ 10 MB — cukup untuk membuktikan bahwa kode,
checkpoint, normalisasi, dan metrik bermask semuanya konsisten, dengan biaya unduh
yang wajar.
