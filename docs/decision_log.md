# Research Decision Log - Thermal Image Super Resolution

## Indeks

Daftar keputusan metodologis. Setiap entri menjawab **apa yang diputuskan, mengapa,
dan apa dampaknya pada kode/naskah**. Bila dua dokumen berbeda, entri di sini yang berlaku.

**28 keputusan.** Yang paling sering ditanyakan pembimbing:
**DEC-014** (degradasi LR), **DEC-022** (dataset resmi), **DEC-024** (patch 256),
**DEC-026** (resep L1 + AdamW 5×10⁻⁴), **DEC-028** (ERA5 tidak dipakai).

| Kode | Keputusan | Status |
|---|---|---|
| DEC-001 | Project Initialization | — |
| DEC-002 | Baseline Choice | — |
| DEC-003 | Target Strategy (Opsi 2 - Synthetic Degradation) | PENDING_SUPERVISOR_APPROVAL |
| DEC-004 | Model Architecture | PENDING_SUPERVISOR_APPROVAL - placeholder only |
| DEC-005 | Metrics | — |
| DEC-006 | ERA5 Integration | BLOCKED - awaiting supervisor decision |
| DEC-007 | Upscale Factor | TBD in config (marked as TBD) |
| DEC-008 | Dataset Product/Version | BLOCKED - awaiting data availability report |
| DEC-009 | Java Island Extent | PENDING_SUPERVISOR_APPROVAL |
| DEC-010 | Train/Val/Test Split | PENDING_SUPERVISOR_APPROVAL |
| DEC-011 | Cloud Masking (QA_PIXEL Landsat C2 L2) | ACCEPTED (implementasi). Rebuild dataset + retraining belum dijalankan. |
| DEC-012 | Cloud-free Temporal Composite | PENDING_SUPERVISOR_APPROVAL |
| DEC-013 | Dataset Dinamis GEE (negara → kecamatan) & Arsip Nasional | FUTURE_SCOPE / PENDING_SUPERVISOR_APPROVAL |
| DEC-014 | Degradasi LR Kanonik: Bicubic 4x (bukan subsampling) | diputuskan, menunggu eksekusi di server kampus |
| DEC-015 | Metrik Bermask: SSIM di Tepi Mask & NaN | diputuskan & diterapkan |
| DEC-016 | Dataset Berbasis QA_PIXEL & Batch Seragam 32 | diputuskan & diterapkan |
| DEC-017 | Baseline Konvensional Selesai, Baseline Geosains Menyusul di Jalur Training | APPROVED_FOR_BASELINE_YANG_SUDAH_ADA / PENDING untuk nama spesifik baseline geosains |
| DEC-018 | Pembagian Model: Bilal = CNN-based, Zharif = Attention-based | APPROVED |
| DEC-019 | Software Menjadi Aplikasi Desktop dengan Backend CPU / CUDA / ROCm (+ opsional Apple Silicon) | APPROVED / implementasi belum |
| DEC-020 | Script Training & TA Dikelola sebagai Local Library | APPROVED / implementasi sebagian (`setup.py` ada, install editable belum diverifikasi) |
| DEC-021 | Dataset & Program Pengambilan Data Disiapkan Minggu 1–8 November | APPROVED / in progress |
| DEC-022 | Dataset Resmi TA = Dataset Bersama dari Pembimbing | APPROVED / dataset sudah diunduh + diaudit; **temuan audit belum layak sebagai dasar angka laporan** (548 patch 256² penuh, NDVI di luar [−1,1], 11/15 berkas 4–15% valid) → eksperimen baru dijalankan terpisah, angka resmi tetap dari dataset lama sampai ada keputusan tertulis berikutnya |
| DEC-023 | Capaian 2026-11-23: Script CNN + Minimal 1 Model Terlatih | APPROVED / in progress |
| DEC-024 | Patch Size Menjadi Hyperparameter, Default 256×256 | APPROVED / default 256, hyperparameter lain menyusul |
| DEC-025 | Verifikasi Script via GitHub: Pemetaan Persamaan Paper ↔ Kode | **SELESAI 2026-11-25** — repository **private** |
| DEC-026 | Resep Training Seragam: L1 Loss + AdamW + lr 5e-4 | APPROVED / diimplementasi; hasil exp_004 di `docs/hasil_exp_004_20261118.md` |
| DEC-027 | Ekspor Ulang Dataset EE v2 (mosaic + band mentah) — DITUNDA | PENDING_SUPERVISOR_APPROVAL |
| DEC-028 | ERA5-Land Tidak Dipakai sebagai Kanal Masukan Model | ACCEPTED |

> Indeks dibangun dari isi dokumen (judul + status), bukan ditulis tangan.
> `tests/test_decision_log_index.py` gagal bila ada entri yang belum terdaftar atau
> nomor DEC melompat, sehingga keputusan baru tidak bisa "hilang" dari indeks.

---

## DEC-001 - Project Initialization
Date: 2026-09-30
Decision: Initialize project structure with modular pipeline (data, models, training, inference, evaluation)
Reason: Follow pedoman TA requirement for explainable source code and reproducible research
Evidence: PANDUAN UTAMA section 6 (Data Pipeline), section 11 (Software Architecture)
Supervisor approval: Not required (infrastructure setup)
Impact on code: Created src/{data,models,training,inference,evaluation}
Impact on paper: Sets foundation for Bab III (Metodologi) and Bab IV (Implementasi)

## DEC-002 - Baseline Choice
Date: 2026-09-30
Decision: Implement nearest-neighbor and bicubic interpolation as baseline
Reason: Simple, reproducible, non-DL comparison required by research design
Evidence: PANDUAN section 5.1
Supervisor approval: PENDING_SUPERVISOR_APPROVAL (confirm these baselines are acceptable)
Impact on code: src/models/baseline.py
Impact on paper: Bab III (Metode Pembanding), Bab IV (comparison results)

## DEC-003 - Target Strategy (Opsi 2 - Synthetic Degradation)
Date: 2026-09-30
Decision: Use synthetic degradation (downscale HR then upscale back to create LR)
Reason: No confirmed real HR thermal imagery available; self-supervised approach
Evidence: PANDUAN section 7, Opsi 2
Supervisor approval: REQUIRED - this is critical research decision
Impact on code: src/data/preprocessing.py (degrade_image), src/data/dataset.py (ThermalSRDataset)
Impact on paper: Bab III must clearly state this strategy and justify it
Status: PENDING_SUPERVISOR_APPROVAL

## DEC-004 - Model Architecture
Date: 2026-09-30
Decision: Simple U-Net as placeholder/starting point
Reason: Explainable architecture with clear encoder/decoder; can be replaced with EDSR/SRResNet later
Evidence: PANDUAN section 5.2
Supervisor approval: REQUIRED (confirm final architecture choice)
Impact on code: src/models/super_resolution.py (SimpleUNet)
Impact on paper: Bab II (literature on chosen architecture), Bab III (architecture diagram)
Status: PENDING_SUPERVISOR_APPROVAL - placeholder only

## DEC-005 - Metrics
Date: 2026-09-30
Decision: PSNR, SSIM, MAE
Reason: Standard image quality metrics for super-resolution research
Evidence: PANDUAN section 9
Supervisor approval: PENDING_SUPERVISOR_APPROVAL (confirm these are sufficient)
Impact on code: src/evaluation/evaluator.py
Impact on paper: Bab III (Rancangan Pengujian), Bab IV (hasil metrik)

## DEC-006 - ERA5 Integration
Date: 2026-09-30
Decision: NOT IMPLEMENTED YET
Reason: Role of ERA5 unclear (auxiliary input vs supporting data only)
Evidence: PANDUAN section 5.3, section 3 (PENDING_SUPERVISOR_APPROVAL item 7)
Supervisor approval: REQUIRED - must decide A (auxiliary input) vs B (supporting data)
Impact on code: None yet (placeholder in landsat_thermal.py)
Impact on paper: Critical for Bab I (positioning), Bab III (methodology)
Status: BLOCKED - awaiting supervisor decision

## DEC-007 - Upscale Factor
Date: 2026-09-30
Decision: Scale factor = 4x (placeholder)
Reason: Common in SR literature; actual factor depends on Landsat resolution and target
Evidence: PANDUAN section 3 (PENDING item 10)
Supervisor approval: REQUIRED
Impact on code: configs/exp_001.yaml, dataset degradation
Impact on paper: Abstract, Bab I, Bab III
Status: TBD in config (marked as TBD)

## DEC-008 - Dataset Product/Version
Date: 2026-09-30
Decision: NOT DECIDED
Reason: No data downloaded yet; need specific Landsat product (e.g., Landsat 8 Band 10/11)
Evidence: PANDUAN section 3 (PENDING item 1)
Supervisor approval: REQUIRED
Impact on code: data/raw/landsat_thermal/ structure
Impact on paper: Bab II (data source), Bab III (dataset description)
Status: BLOCKED - awaiting data availability report

## DEC-009 - Java Island Extent
Date: 2026-09-30
Decision: NOT DECIDED
Reason: Administrative boundary/polygon not specified
Evidence: PANDUAN section 3 (PENDING item 3)
Supervisor approval: REQUIRED
Impact on code: Data acquisition scripts
Impact on paper: Bab I (study area), Bab III (data collection)
Status: PENDING_SUPERVISOR_APPROVAL

## DEC-010 - Train/Val/Test Split
Date: 2026-09-30
Decision: NOT DECIDED (standard 70/15/15 or 80/10/10 likely)
Reason: Depends on dataset size; must avoid spatial leakage
Evidence: PANDUAN section 6.1 (no data leakage), section 3 (PENDING item 12)
Supervisor approval: REQUIRED after dataset size known
Impact on code: Dataset split logic
Impact on paper: Bab III (experimental setup)
Status: PENDING_SUPERVISOR_APPROVAL

---

## DEC-011 - Cloud Masking (QA_PIXEL Landsat C2 L2)
Date: 2026-10-18
Decision: Cloud masking berbasis QA_PIXEL aktif; piksel fill/dilated cloud/cirrus/cloud/cloud shadow dikecualikan dan TIDAK diisi. Snow default TIDAK dimask (konteks Indonesia).
Reason: Piksel awan tidak punya nilai suhu sah; mengisinya akan mengarang data. QA_PIXEL adalah sumber resmi USGS untuk deteksi ini.
Evidence: USGS Landsat Collection 2 Level-2 QA_PIXEL bit definition; implementasi `backend/src/data/cloud_masking.py`; test `tests/test_cloud_masking.py` (32 passed); data mentah saat ini hanya ST_B10 → validator memberi `CLOUD_QA_MISSING`
Supervisor approval: NOT REQUIRED (preprocessing pendukung)
Impact on code: `cloud_masking.py` (baru), `preprocessing.py`, `cached_dataset.py`, `trainer.py`, `evaluator.py`, `upload_validator.py`, `export_java_gee.py`, `frontend/app.py`, `configs/exp_001.yaml`
Impact on paper: Bab III (praproses, kualitas data), Bab IV (pembatasan klaim)
Status: ACCEPTED (implementasi). Rebuild dataset + retraining belum dijalankan.

## DEC-012 - Cloud-free Temporal Composite
Date: 2026-10-18
Decision: NOT ACTIVATED (`cloud_mask.temporal_composite.enabled: false`)
Reason: Butuh beberapa scene yang sesuai secara temporal; hasilnya bukan observasi tunggal sehingga wajib dilabeli "temporal composite", bukan rekonstruksi.
Evidence: `temporal_median_composite()` + test label/min_observations
Supervisor approval: REQUIRED
Impact on code: jalur composite tidak dijalankan secara default
Impact on paper: Bab III (batasan metode), Bab IV (pembahasan)
Status: PENDING_SUPERVISOR_APPROVAL

## DEC-013 - Dataset Dinamis GEE (negara → kecamatan) & Arsip Nasional
Date: 2026-10-18
Decision: HANYA rancangan arsitektur + dokumen proposal; belum diimplementasikan
Reason: Perluasan scope dari Pulau Jawa; data batas administrasi harus dari sumber resmi dan versioned; tidak boleh menyebut proses ini "scraping".
Evidence: `Obsidian/07_Dataset_Methodology/Rancangan Dataset Dinamis GEE (FUTURE).md`
Supervisor approval: REQUIRED
Impact on code: kontrak modul/interface saja (belum ada implementasi)
Impact on paper: Bab I (ruang lingkup), Bab III (rencana pengembangan)
Status: FUTURE_SCOPE / PENDING_SUPERVISOR_APPROVAL

---

## DEC-014 - Degradasi LR Kanonik: Bicubic 4x (bukan subsampling)

**Tanggal:** 2026-10-28 · **Status:** diputuskan, menunggu eksekusi di server kampus

**Temuan:** audit menemukan dataset `dataset/processed/patches/` dibangun dengan
`lr = hr[::4, ::4]` (**point sampling**), sedangkan Bab I/diagram pipeline menyebut
"bicubic downsample 4x". Bukti: patch LR identik dengan `hr[::4,::4]` (selisih 0.0) dan
berbeda dari bicubic sampai 26,29 °C. Model dilatih & dievaluasi memakai LR tersebut
(`CachedThermalSRDataset`). Selain itu ada dua implementasi lain yang tidak dipakai:
`java_dataset.py` (order=3) dan `make_lr` GUI (default bilinear).

**Keputusan:** degradasi kanonik = **bicubic** (`skimage.resize order=3`,
`anti_aliasing=True`), dihitung per patch dengan piksel tidak valid diisi rata-rata
piksel valid patch itu (agar nilai 0 tidak menyebar). Dataset dibangun ulang ke
`dataset/processed/patches_bicubic/` dan model dilatih ulang.

**Alasan:** klaim metodologi harus sama dengan data; subsampling juga membuat tugas
lebih mudah daripada bicubic sehingga hasil tidak sebanding dengan literatur.

**Konsekuensi:** seluruh angka laporan (PSNR 57,04 dB dkk.) **diganti** setelah rebuild;
dataset lama disimpan sebagai arsip (`TA_LR_MODE=subsample`) untuk reproduksi.
Angka lama tidak boleh dikutip lagi.

**Implementasi:** `src/data/preprocessing.py:make_lr(mode=...)`, `preprocess_java_patches.py`
(env `TA_LR_MODE`, `TA_OUTPUT_DIR`, `TA_MAX_SCENES`), `frontend/app.py:make_lr` (delegasi),
`degrade_image` (order=3), tes `tests/test_lr_protocol.py`, panduan `docs/dataset_rebuild_bicubic.md`.

## DEC-015 - Metrik Bermask: SSIM di Tepi Mask & NaN

**Tanggal:** 2026-10-28 · **Status:** diputuskan & diterapkan

**Konteks:** dataset bicubic menyimpan `NaN` pada piksel awan/fill (bukan 0). SSIM
memakai jendela gaussian pada array penuh, sehingga NaN menyebar ke piksel valid di
sekitarnya dan membuat `SSIM = nan` walaupun piksel valid sehat. Bukti: smoke train
VDSR melaporkan `PSNR=66.94` tetapi `SSIM=nan`; 8 dari 60 patch validasi berisi NaN
di dalam mask.

**Keputusan:**
1. Sebelum SSIM dihitung, piksel invalid diisi **rata-rata target valid** pada KEDUA
   citra (nilai sama), lalu peta SSIM tetap dirata-ratakan hanya pada piksel valid.
2. PSNR/MAE hanya memakai piksel valid (`valid_mask`), tanpa pengisian.
3. Bila **prediksi** berisi NaN/Inf, `calculate_metrics` memunculkan `RuntimeWarning`
   — itu tanda bug inferensi, bukan data invalid, dan tidak boleh tersembunyi oleh mask.

**Keterbatasan yang diakui:** pengisian nilai yang sama di kedua citra membuat SSIM
di **tepi mask** cenderung naik (piksel isian identik); besarannya belum diukur.
Angka SSIM resmi lama (dataset tanpa NaN) **tidak berubah** karena jalur `np.all(valid)`
tidak terpengaruh.

**Implementasi:** `src/evaluation/evaluator.py:calculate_metrics`, tes
`tests/test_masked_metrics.py` (NaN di dalam/luar mask, peringatan NaN prediksi).

## DEC-016 - Dataset Berbasis QA_PIXEL & Batch Seragam 32

**Tanggal:** 2026-10-31 · **Status:** diputuskan & diterapkan

**Konteks:** dataset yang dipakai sampai 2026-10-29 hanya memakai validitas DN
(fill/NaN); band `QA_PIXEL` tidak pernah diunduh sehingga awan, bayangan, cirrus
tetap dihitung sebagai piksel sah. Klaim cloud masking pada Bab I/III karena itu
belum didukung data. Selain itu model utama dilatih dengan batch 4 sementara
pembanding (EDSR/ESPCN) dengan batch 32, sehingga perbandingan tidak sepenuhnya
terkontrol (tercatat sebagai keterbatasan #7 di Bab III).

**Keputusan:**
1. Dataset resmi dibangun ulang dari 20 scene dengan **QA_PIXEL Collection 2**
   (bit 0-4, bitmask 31), ambang valid 80% per patch, protokol degradasi bicubic 4x.
   Keluaran: `dataset/processed/patches_qa` (+ versi terpak `patches_qa_packed`).
2. Dataset lama (`patches_bicubic`, validitas DN) **tidak dihapus** dan tidak
   dipakai sebagai angka resmi; hanya untuk reproduksi hasil 2026-10-29.
3. Ketiga model dilatih dengan **batch size 32** yang sama, seed 42, 50 epoch,
   early stopping patience 10 — menghapus perbedaan prosedur antar-model.

**Konsekuensi:** seluruh angka resmi berubah; Bab I, III, IV, dashboard, dan paket
demo harus diregenerasi (bukan diedit manual). Angka lama (59,77/57,78 pada
26.335 patch) tetap dicatat sebagai hasil protokol DN.

**Implementasi:** `backend/scripts/export_java_gee.py` (ekspor QA),
`download_from_drive_ee.py`, `preprocess_java_patches.py`, `train_exp_001.py --packed`,
`rebuild_dataset_loop.py`.

## DEC-017 - Baseline Konvensional Selesai, Baseline Geosains Menyusul di Jalur Training

Date: 2026-11-01
Decision: Baseline nearest-neighbor, bilinear, dan bicubic dinyatakan **selesai** dan tidak diulang. Baseline yang "align dengan teori geosains" dieksekusi **bersamaan proses training model**, memakai dataset/split/metrik yang sama.
Reason: Arahan pembimbing (Meet TA 02) — agar pembanding dari literatur geosains memakai protokol identik dengan model DL, bukan angka terpisah dengan kondisi berbeda.
Evidence: `TA_Meet/ringkasan_meet_TA_02.md` poin 1; hasil baseline lama di `results/metrics/`
Supervisor approval: YES (arahan langsung)
Impact on code: skrip baseline di `backend/src/models/baseline.py` + jalur `backend/scripts/train_exp_001.py`
Impact on paper: Bab III (metode pembanding), Bab IV (tabel perbandingan)
Status: APPROVED_FOR_BASELINE_YANG_SUDAH_ADA / PENDING untuk nama spesifik baseline geosains
Catatan: nama metode baseline geosains **belum ditetapkan pembimbing** — jangan diimplementasikan berdasarkan asumsi.

## DEC-018 - Pembagian Model: Bilal = CNN-based, Zharif = Attention-based

Date: 2026-11-01
Decision: Tugas model dibagi — Bilal mengerjakan model **CNN-based**, Zharif mengerjakan model **attention-based**. Capaian 2026-11-08: skrip model masing-masing siap dijalankan.
Reason: Arahan pembimbing (Meet TA 02) untuk membagi beban kerja joint supervision.
Evidence: `TA_Meet/ringkasan_meet_TA_02.md` poin 2
Supervisor approval: YES (penugasan langsung)
Impact on code: `backend/src/models/` (CNN: ResidualThermalSR/EDSR/ESPCN) + antarmuka model seragam agar model attention bisa dipasang
Impact on paper: Bab III (arsitektur), Bab IV (perbandingan CNN vs attention)
Status: APPROVED
TBD: apakah hasil kedua model dibandingkan pada dataset/split yang sama atau dua studi terpisah (perlu konfirmasi).

## DEC-019 - Software Menjadi Aplikasi Desktop dengan Backend CPU / CUDA / ROCm (+ opsional Apple Silicon)

Date: 2026-11-01
Decision: Software yang sudah ada disesuaikan menjadi **aplikasi desktop**, dengan pemilihan perangkat komputasi deep learning yang eksplisit: **CPU, CUDA, ROCm**, dan **opsional** Apple Silicon (MPS). Bukan lagi hardcode `cuda if torch.cuda.is_available() else cpu`.
Reason: Arahan pembimbing (Meet TA 02) agar aplikasi bisa dipakai pada perangkat yang tersedia (lab/kampus/laptop), dan agar keterbatasan perangkat tidak jadi blocker demo maupun penilaian.
Evidence: `TA_Meet/ringkasan_meet_TA_02.md` poin 3; kondisi kode saat ini (`backend/src/training/trainer.py:181`, `backend/src/inference/inferencer.py:19`, `backend/scripts/*.py`)
Supervisor approval: YES (arahan langsung)
Impact on code: utilitas tunggal `resolve_device()` + pemakaian di trainer/inferencer/skrip eval + `check_env.py` + tampilan status backend di GUI; AMP dibatasi ke backend yang mendukung
Impact on paper: Bab III (lingkungan implementasi & reproducibility), Bab IV (spesifikasi perangkat)
Status: APPROVED / implementasi belum
Catatan teknis: build ROCm dilaporkan sebagai `cuda` oleh PyTorch (deteksi tambahan `torch.version.hip`); MPS tidak mendukung `torch.cuda.amp`.

## DEC-020 - Script Training & TA Dikelola sebagai Local Library

Date: 2026-11-01
Decision: Seluruh script/program yang dikumpulkan untuk training dan TA dikelola sebagai **local library** (paket Python yang bisa di-install dan diimpor), bukan kumpulan skrip lepas dengan path relatif.
Reason: Arahan pembimbing (Meet TA 02) agar kode mudah diserahkan, dipakai ulang oleh Zharif/penerus, dan dinilai.
Evidence: `TA_Meet/ringkasan_meet_TA_02.md` poin 4; `setup.py` sudah ada (`name="thermal_sr"`, packages dari `backend/`)
Supervisor approval: YES (arahan langsung)
Impact on code: `pyproject.toml` + `setup.py`, penataan paket `backend/src/*`, verifikasi `pip install -e .`
Impact on paper: Bab III (struktur perangkat lunak), lampiran kode
Status: APPROVED / implementasi sebagian (`setup.py` ada, install editable belum diverifikasi)

## DEC-021 - Dataset & Program Pengambilan Data Disiapkan Minggu 1–8 November

Date: 2026-11-01
Decision: Dataset TA disiapkan minggu ini **beserta program pengambilan datanya**, dan program tersebut dipelajari untuk pemahaman teknis serta penulisan TA.
Reason: Arahan pembimbing (Meet TA 02) — dataset harus dapat dipertanggungjawabkan prosedurnya, bukan hanya filenya.
Evidence: `TA_Meet/ringkasan_meet_TA_02.md` poin 5; pipeline lama `backend/scripts/export_java_gee.py`, `download_from_drive_ee.py`, `preprocess_java_patches.py`
Supervisor approval: YES (arahan langsung)
Impact on code: satu entry point akuisisi + dokumentasi
Impact on paper: Bab III (akuisisi & praproses data)
Status: APPROVED / in progress

## DEC-022 - Dataset Resmi TA = Dataset Bersama dari Pembimbing

Date: 2026-11-16
Decision: Dataset yang dipakai untuk eksperimen dan laporan adalah **dataset bersama dari pembimbing** (Google Drive `19vmOwyg5a1FGCtaIPBEujMk38R3CGDUm`): Landsat 8 C2 L2 pada 3 area sampel Jawa (Barat/Tengah/Timur), 2020–2025, berisi NDVI + LST (Kelvin) 30 m dan ERA5-Land 0.1°.
Reason: Arahan pembimbing agar seluruh mahasiswa bekerja pada sumber data yang sama sehingga hasil antarmahasiswa dapat dibandingkan.
Evidence: `TA_Meet` catatan bimbingan 2026-11-16 poin 1; salinan lokal `EE_Downloads-20261117T080352Z-1-001/EE_Downloads` (31 berkas, 931 MB); audit `docs/analisa_dataset_EE_20261117.md`
Supervisor approval: YES (arahan langsung)
Impact on code: adaptor `backend/scripts/preprocess_ee_patches.py`, `configs/exp_002.yaml`; pipeline lama `preprocess_java_patches.py` tidak diubah
Impact on paper: Bab III (sumber data & praproses)
Status: APPROVED / dataset sudah diunduh + diaudit; **temuan audit belum layak sebagai dasar angka laporan** (548 patch 256² penuh, NDVI di luar [−1,1], 11/15 berkas 4–15% valid) → eksperimen baru dijalankan terpisah, angka resmi tetap dari dataset lama sampai ada keputusan tertulis berikutnya

## DEC-023 - Capaian 2026-11-23: Script CNN + Minimal 1 Model Terlatih

Date: 2026-11-16
Decision: Capaian bimbingan berikutnya = menyelesaikan script model yang di-assign (Bilal: **CNN-based**) dan **melatih setidaknya 1 model**.
Reason: Arahan pembimbing; menjaga ritme mingguan dan memastikan script benar-benar dapat dijalankan, bukan hanya ditulis.
Evidence: Catatan bimbingan 2026-11-16 poin 2; pembagian model CNN vs attention (DEC-018)
Supervisor approval: YES (arahan langsung)
Impact on code: `backend/scripts/train_*.py` + `configs/exp_002.yaml`
Impact on paper: Bab IV (hasil pelatihan)
Status: APPROVED / in progress

## DEC-024 - Patch Size Menjadi Hyperparameter, Default 256×256

Date: 2026-11-16
Decision: Patch size diperlakukan sebagai **hyperparameter**; konfigurasi default yang dikerjakan adalah **HR 256×256 → LR 64×64** (faktor 4) sampai ada informasi lebih lanjut dari pembimbing.
Reason: Arahan pembimbing; patch 256×256 memberi konteks spasial lebih besar untuk LST dan menyamakan praktik antarmahasiswa.
Evidence: Catatan bimbingan 2026-11-16 poin 3; protokol degradasi tetap bicubic 4× (DEC-014)
Supervisor approval: YES (arahan langsung)
Impact on code: `configs/exp_002.yaml` (`patch_size_hr: 256`, `patch_size_lr: 64`); `PATCH_SIZE_HR = 96` di `preprocess_java_patches.py:62` **tidak diubah** (jalur dataset lama)
Impact on paper: Bab III (ukuran patch & alasan pemilihan)
Status: APPROVED / default 256, hyperparameter lain menyusul

## DEC-025 - Verifikasi Script via GitHub: Pemetaan Persamaan Paper ↔ Kode

Date: 2026-11-16
Decision: Script training dan TA **diunggah lebih dulu ke GitHub** untuk diverifikasi kesesuaiannya antara implementasi dan **persamaan matematika pada paper rujukan**, sebelum hasilnya dianggap sah.
Reason: Arahan pembimbing; mencegah klaim arsitektur yang tidak sesuai implementasi (risiko yang sudah tercatat di Risk Register: "Paper tidak sesuai implementasi").
Evidence: Catatan bimbingan 2026-11-16 poin 4
Supervisor approval: YES (arahan langsung)
Impact on code: branch `codex/<topik>` (bukan `main`), dokumen pemetaan persamaan ↔ fungsi (path:line)
Impact on paper: Bab II (landasan teori) ↔ Bab III/IV (implementasi)
Status: **SELESAI 2026-11-25** — repository **private**
https://github.com/Bilgnc/TA-ThermalSR (branch `main`, 236 berkas)
Isi: kode model + pembanding, pipeline, konfigurasi, tes, naskah lengkap, dan tabel
pemetaan persamaan → kode di `README.md` bagian 4 (14 butir, dengan `path:baris`).
Dataset, checkpoint, dan berkas >3 MB sengaja tidak diunggah.
Akses: hanya pemilik + collaborator (pembimbing ditambahkan begitu username tersedia).
Alat sinkronisasi: `tools/sync_dari_proyek.py` pada repo tersebut.

## DEC-026 - Resep Training Seragam: L1 Loss + AdamW + lr 5e-4

Date: 2026-11-18
Decision: Seluruh training model TA memakai resep yang sama: **loss L1 (MAE)**, **optimizer AdamW**, **learning rate 5×10⁻⁴**, weight decay 1×10⁻⁴. Konfigurasi utama: `configs/exp_004.yaml` (dataset EE, patch 256).
Reason: Arahan pembimbing yang disampaikan melalui Zharif, wajib bagi Bilal (CNN) dan Zharif (attention-based). Tujuannya agar hasil kedua mahasiswa sebanding karena hanya arsitektur yang berbeda, bukan resep training.
Evidence: Pesan Zharif 2026-11-17/18; literatur SR (EDSR/RCAN/SRGAN) memakai L1 sebagai loss standar.
Supervisor approval: YES (arahan wajib)
Impact on code: `backend/src/training/trainer.py` — opsi `loss_name="l1"` (`_MaskedL1`, menghormati mask) dan `optimizer_name` (`adam`/`adamw`) + `weight_decay`; `backend/scripts/train_exp_001.py` kini membaca `training.loss`, `training.optimizer`, `training.weight_decay` dari YAML (sebelumnya kunci itu tidak terbaca sehingga selalu jatuh ke default `composite`+`Adam`).
Impact on paper: Bab III (prosedur pelatihan) & Bab IV (hasil)
Status: APPROVED / diimplementasi; hasil exp_004 di `docs/hasil_exp_004_20261118.md`
Catatan: nilai **weight decay tidak disebutkan pembimbing**; dipakai 1×10⁻⁴ (default lazim pada literatur SR) dan dicatat sebagai asumsi. Risiko yang jujur: PSNR dioptimalkan MSE, sehingga L1 dapat menurunkan PSNR sedikit meski tepi lebih tajam — dibandingkan langsung dengan exp_002.

## DEC-027 - Ekspor Ulang Dataset EE v2 (mosaic + band mentah) — DITUNDA

Date: 2026-11-20
Decision: Rencana mengekspor ulang dataset EE secara mandiri (mosaic + `SR_B4`, `SR_B5`, `ST_B10`, `QA_PIXEL`) **ditunda** menunggu keputusan pembimbing tentang definisi "satu tanggal": (A) jendela +8 hari, (B) median musim kemarau, atau (C) tetap satu tanggal.
Reason: Pengukuran pada 30 m membuktikan mosaic tanggal-sama **tidak** menutup bbox — satu path Landsat hanya mencakup 13,1% bbox Jawa Tengah (87,8% Jawa Timur). Cakupan ~98% baru tercapai dengan jendela ≥8 hari, sehingga definisi tanggal berubah dari "satu hari" menjadi "komposit beberapa hari" — ini keputusan metodologis, bukan teknis.
Evidence: `docs/analisa_ekspor_v2_20261120.md` (tabel cakupan per jendela; scene `LC08_L2SP_119064/119065_20210725`); ekspor uji 15 task di Earth Engine (5 COMPLETED, 10 CANCELLED), berkas hasil dihapus karena 13,1% valid.
Supervisor approval: PENDING (perlu keputusan Mas Ahmad)
Impact on code: `backend/scripts/export_ee_v2.py`, `backend/scripts/download_ee_v2.py`, `backend/scripts/preprocess_ee_patches.py` (`--mode raw`). Dataset v1 dan hasil exp_002/003/004 **tidak berubah**.
Impact on paper: Bab III (sumber data & praproses) — bergantung opsi yang dipilih
Status: PENDING_SUPERVISOR_APPROVAL

---

## DEC-028 - ERA5-Land Tidak Dipakai sebagai Kanal Masukan Model

Date: 2026-11-25
Decision: ERA5-Land **tidak** dipakai sebagai kanal masukan model. ERA5 tetap dilaporkan karena tersedia pada dataset bersama pembimbing, tetapi hanya sebagai konteks lingkungan — bukan sebagai masukan jaringan.
Reason: Ketidaksesuaian skala. ERA5-Land beresolusi ±0,1° (setara ±11 km), sedangkan target rekonstruksi 30 m — selisih ±370×. Menambahkan kanal berskala jauh lebih kasar daripada target membuat kontribusinya tidak dapat dipisahkan dari efek resolusi: bila PSNR naik, tidak dapat dibuktikan apakah kenaikan berasal dari informasi ERA5 atau dari regularisasi tambahan. Selain itu, satu nilai ERA5 mencakup ±11 km sehingga praktis konstan di dalam satu patch 256² (±7,7 km) — kanal itu tidak membawa variasi spasial di dalam patch.
Evidence: `configs/exp_004.yaml` (`use_era5_aux: false`, `use_ndvi_aux: false`); `backend/src/data/preprocessing.py` (loader hanya membaca `ST_B10`); metadata `dataset/processed/ee_patches_256/manifest.json`; eksperimen pembanding tanpa ERA5 = seluruh exp_002/003/004.
Supervisor approval: Tidak diminta — ini pembatasan lingkup, bukan perubahan arah penelitian. Dicatat agar tidak menimbulkan ambiguitas di bab hasil.
Impact on code: Tidak ada perubahan. Kanal masukan tetap 1 (satu band termal).
Impact on paper: Bab II §2.5 dan §2.10 (kerangka pemikiran), Bab III §3.3.2 (sumber data), Bab V §5.3 (usulan pengembangan: uji ERA5 sebagai kanal masukan terpisah).
Status: ACCEPTED
Supersedes: DEC-006 (yang masih berstatus BLOCKED dan tidak pernah ditutup)

---

## Next Decisions Required Before Phase 1 (Data Foundation)
1. Landsat product/band selection
2. ERA5 role (A or B)
3. Java Island polygon
4. Time range for acquisition
5. Confirm target strategy (synthetic degradation acceptable?)
6. Confirm baseline methods
7. Confirm metrics
8. Confirm upscale factor
