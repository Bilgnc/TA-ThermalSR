# `backend/scripts/` — indeks skrip

47 skrip. Hanya **sembilan** yang membentuk rantai utama penelitian ini; sisanya
adalah alat pendukung atau skrip dataset lama yang masih dipertahankan.

> **Rantai utama (dataset EE):** `qa_ee_exports.py` → `preprocess_ee_patches.py` →
> `train_exp_001.py` → `evaluate_ee_patches.py` → `analisis_ee_bab4.py` →
> `gambar_bab4_ee.py`
>
> Perintah lengkapnya ada di `README.md` bagian 5.

---

## 1. Rantai utama — dataset EE (exp_004)

| Skrip | Peran | Keluaran |
|---|---|---|
| `qa_ee_exports.py` | audit dataset mentah: cakupan, NDVI, satuan, jumlah patch | `outputs/qa_ee_dataset.json` |
| `preprocess_ee_patches.py` | adaptor dataset EE → patch `.npy` (LST K→°C, mask 250–345 K, HR 256, LR 64) | `dataset/processed/ee_patches_256/` |
| `train_exp_001.py` | trainer generik via `--config` (dipakai exp_001…exp_004); `--seed` wajib disertai `--checkpoint-dir` | `outputs/checkpoints/<exp>/` |
| `evaluate_ee_patches.py` | evaluasi bermask: model + nearest/bilinear/bicubic; `--dump-per-patch` menyimpan metrik per patch | `results/<exp>/eval_*.json` |
| `analisis_ee_bab4.py` | Wilcoxon berpasangan, analisis tekstur, per tanggal, biaya | `results/exp_004/analisis_bab4.json` |
| `analisis_multi_seed.py` | agregasi 3 seed: rerata, simpangan baku, rentang | `results/exp_004/multi_seed.json` |
| `ekspor_tabel_csv.py` | Tabel 4.1–4.5 → CSV agar dapat diperiksa tanpa membaca JSON | `results/exp_004/tabel_4_*.csv` |
| `gambar_bab4_ee.py` | Gambar 4.1–4.3 (kurva, perbandingan, distribusi selisih) | `Obsidian/10_Paper/gambar/*_ee.png` |

## 2. Model pembanding (Bab IV)

| Skrip | Peran |
|---|---|
| `train_comparison_models.py` | latih ESPCN / VDSR / EDSR dengan protokol identik |
| `make_arch_figure.py` | grafik PSNR + ΔPSNR per arsitektur |
| `make_baseline_figure.py` | grafik baseline interpolasi vs model |
| `make_sample_figure.py` | contoh visual HR/LR/SR untuk naskah |
| `per_patch_metrics.py` | metrik per patch untuk satu checkpoint (dipakai GUI) |

## 3. Gambar naskah Bab III

| Skrip | Peran | Catatan |
|---|---|---|
| `make_architecture_diagram.py` | Gambar 3.1 arsitektur | angka dibaca dari `configs/exp_004.yaml` + checkpoint |
| `make_pipeline_diagram.py` | Gambar 3.2 alur 10 tahap | angka dibaca dari `ee_256_split.json` + `analisis_bab4.json` |
| `make_qc_figure.py` | panel QC cloud masking | dataset lama (QA_PIXEL tersedia di sana) |
| `make_comparison_figure.py` | perbandingan visual antar-model | gaya Fig. 1 SRCNN/TPAMI |
| `make_paired_figure.py` | grafik uji berpasangan | memerlukan `paired_comparison*.json` |
| `make_report_graphs.py` | kurva training + interpolasi epoch | |

Kedua skrip diagram Bab III menyimpan **seluruh teks yang digambar** ke sidecar JSON
(`teks`) dan mendukung `--dump-teks`, sehingga isinya dapat diperiksa tanpa membuka
PNG. Dijaga oleh `tests/test_figure_text_parity.py`.

## 4. Dataset & ekspor

| Skrip | Peran | Status |
|---|---|---|
| `export_ee_v2.py` | ekspor ulang dataset (mosaic + band mentah + QA_PIXEL) | **ditunda** — `docs/analisa_ekspor_v2_20261120.md` |
| `download_ee_v2.py` | unduh hasil ekspor v2 dari Drive | **ditunda** |
| `download_from_drive_ee.py` | unduh dataset EE dari Drive | dipakai |
| `download_from_drive.py` | unduh GeoTIFF dataset lama | dataset lama |
| `export_java_gee.py` | ekspor scene lama via Earth Engine | dataset lama |
| `preprocess_java_patches.py` | patch dataset lama (patch 96) | dataset lama |
| `rebuild_dataset_loop.py` | driver rebuild per scene | dataset lama |
| `split_dataset.py` | split dataset lama | dataset lama |
| `pack_dataset.py` | pak patch jadi array besar per split | dataset lama |
| `generate_synthetic_data.py` | data sintetis untuk uji awal | dataset lama |
| `inspect_datasets.py` | inspeksi dataset prototipe v0.1 | dataset lama |
| `train_main_model.py` | pelatihan model utama versi lama (hard-code `configs/exp_001.yaml`) | dataset lama; digantikan `train_exp_001.py --config` |
| `visualize_results.py` | visual LR/HR/baseline/model | dataset lama |

## 5. Evaluasi dataset lama

| Skrip | Peran |
|---|---|
| `evaluate_final.py` | evaluasi final val penuh — **hard-code `temp_max=100`**, jangan dipakai untuk exp_004 |
| `evaluate_arch.py` | evaluasi satu arsitektur pada val penuh |
| `evaluate_baseline.py` | baseline nearest/bilinear/bicubic |
| `evaluate_exp_001.py` | evaluasi exp_001 |
| `evaluate_model.py` | evaluasi model pada test set |
| `paired_comparison.py` | uji berpasangan dataset lama |
| `run_comparison_suite.py` | runner latih + evaluasi pembanding |

> Untuk dataset EE **selalu** pakai `evaluate_ee_patches.py`: rentang normalisasi
> dibaca dari config, sedangkan `evaluate_final.py` memakai `temp_max=100`
> sementara exp_004 dilatih pada `temp_max=90`.

## 6. Inferensi & peta

| Skrip | Peran |
|---|---|
| `inference.py` | fungsi inferensi (dipakai `tests/test_inference.py`) |
| `sr_full_scene.py` | SR berbasis tile untuk satu scene Landsat |
| `inference_full_java.py` | inferensi seluruh Pulau Jawa (tiled, skip-ocean) |
| `render_java_v5.py` | render peta Jawa v5 → peta v11 di `demo_bundle/` |

## 7. Purwarupa & demo

| Skrip | Peran |
|---|---|
| `demo_prep.py` | bangun bundel demo siap-sidang |
| `make_demo_package.py` | paket demo offline untuk laptop 8 GB |
| `check_env.py` | pre-flight: Python, PyTorch, CUDA, pustaka |

## 8. Dokumen

| Skrip | Peran |
|---|---|
| `md_to_docx.py` | Markdown → DOCX/PDF (dipakai untuk naskah TA) |

---

## Berkas yang diarsipkan (2026-11-25)

36 skrip dipindah ke `G:/TA/_arsip_media/skrip_mati_20261125/` — probe sekali pakai,
iterasi render peta yang sudah digantikan, alat audit opini model lain, dan skrip
khusus dataset lama. Daftar beserta alasannya ada di `README.md` folder tersebut.
Berkas **tidak dihapus**, sehingga hasil lama masih dapat direproduksi.

12 config percobaan dipindah ke `configs/_arsip/` — termasuk resep yang gagal
(`cmp_ee4_edsr.yaml`, divergen pada PSNR 18,7 dB). Config aktif hanya tujuh:
`exp_001`…`exp_004` dan `cmp_ee4c_{edsr,espcn,vdsr}`.
