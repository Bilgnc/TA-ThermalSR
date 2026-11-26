---
title: "Laporan Tugas Akhir — Lengkap (Dataset EE)"
type: report
tags: [paper, laporan, lengkap, dataset-ee, final]
status: "versi dataset bersama pembimbing — 2026-11-25"
sumber_angka: "results/exp_004/analisis_bab4.json"
---

# SUPER-RESOLUTION CITRA TERMAL LANDSAT UNTUK PENINGKATAN DETAIL SUHU PERMUKAAN PADA WILAYAH SAMPEL PULAU JAWA MENGGUNAKAN RESIDUAL CONVOLUTIONAL NEURAL NETWORK

> **Status dokumen.** Versi ini memakai **dataset bersama dari pembimbing**
> (Landsat 8 Collection 2 Level-2, 3 kelompok kabupaten sampel Jawa, 2020–2025)
> dan resep pelatihan yang disepakati (L1 + AdamW + 5×10⁻⁴). Seluruh angka pada
> Bab IV dihitung dari `results/exp_004/analisis_bab4.json`.
> Dokumen versi dataset lama (Landsat 9) tetap disimpan terpisah dan **tidak boleh
> dicampur** dengan dokumen ini.
>
> **Aturan pengisian.** Bagian bertanda `[ ]` (nama, NIM, pembimbing, institusi,
> tahun, nomor halaman) hanya dapat diisi oleh mahasiswa — tidak dikarang.

---

# BAGIAN AWAL

## a. Lembar Judul

**SUPER-RESOLUTION CITRA TERMAL LANDSAT UNTUK PENINGKATAN DETAIL SUHU
PERMUKAAN PADA WILAYAH SAMPEL PULAU JAWA MENGGUNAKAN RESIDUAL CONVOLUTIONAL
NEURAL NETWORK**

**TUGAS AKHIR**

Diajukan sebagai salah satu syarat untuk memperoleh gelar Sarjana Komputer
pada Program Studi Teknik Informatika

Disusun oleh:
**[NAMA MAHASISWA]**
**[NIM]**

Pembimbing I: **[NAMA, GELAR]**
Pembimbing II: **[NAMA, GELAR]**

**PROGRAM STUDI TEKNIK INFORMATIKA**
**FAKULTAS [……]**
**UNIVERSITAS [……]**
**[TAHUN]**

## b. Lembar Pengesahan

| No | Nama | Jabatan | Tanda Tangan |
|---|---|---|---|
| 1 | **[NAMA, GELAR]** | Pembimbing I | …………… |
| 2 | **[NAMA, GELAR]** | Pembimbing II | …………… |
| 3 | **[NAMA, GELAR]** | Penguji I | …………… |
| 4 | **[NAMA, GELAR]** | Penguji II | …………… |

Disahkan di **[KOTA]**, tanggal **[……]**. Mengetahui, Ketua Program Studi Teknik
Informatika **[NAMA, GELAR]**.

## c. Abstrak

**Abstrak.** Band termal Landsat memiliki resolusi spasial asli sekitar 100 m,
sehingga detail suhu permukaan (Land Surface Temperature, LST) pada skala blok
kota, petak sawah, dan kawasan industri tidak terwakili; satu piksel termal
mencampur beberapa jenis tutupan lahan menjadi satu nilai rata-rata. Penelitian
ini merancang dan mengevaluasi **ResidualThermalSR**, sebuah *residual
convolutional neural network* dengan *sub-pixel convolution* (`PixelShuffle`)
untuk **super-resolution faktor 4×** pada grid 30 m citra termal Landsat 8
Collection 2 Level-2 (`ST_B10`). Model dilatih pada **dataset bersama dari
pembimbing** yang mencakup tiga kelompok kabupaten/kota sampel di Jawa
(Bekasi–Karawang–Kota Bekasi; Demak–Jepara–Kota Semarang;
Gresik–Surabaya–Mojokerto–Sidoarjo) pada lima tanggal musim kemarau 2020–2025.
Sebanyak 2.460 pasangan patch dibentuk dengan degradasi sintetik **bicubic 4×**
(HR 256×256 → LR 64×64) dan dibagi secara **spasial per provinsi**: 1.232 patch
latih (Jawa Barat), 324 validasi (Jawa Tengah), dan **904 patch uji (Jawa
Timur)** yang tidak pernah dilihat model. Pelatihan memakai loss **L1**,
optimizer **AdamW**, dan learning rate **5×10⁻⁴**, sesuai resep yang disepakati
agar hasil sebanding dengan penelitian arsitektur berbasis perhatian pada
dataset yang sama. Pada seluruh 904 patch uji, model mencapai **PSNR 55,58 dB**
dibandingkan *baseline* bicubic **54,07 dB** (selisih **+1,51 dB**), SSIM
**0,9904** berbanding 0,9871, dan MAE **0,169 °C** berbanding **0,212 °C**
(turun **20,6%**). Model mengungguli seluruh pembanding *deep learning*: EDSR
54,29 dB, VDSR 54,04 dB, dan ESPCN 52,89 dB. Uji berpasangan Wilcoxon
menunjukkan model **menang pada 904 dari 904 patch tanpa kecuali** (r_rb = 1,000;
p = 1,5×10⁻¹⁴⁹; persentil ke-1 selisih masih +0,53 dB), sehingga keunggulan bersifat
sistematis dan bukan efek rata-rata. Pengulangan pada tiga seed memberi
**55,583 ± 0,006 dB** (selisih **+1,516 ± 0,006 dB**), jadi keunggulan tidak
bergantung pada satu undian inisialisasi. Selisih positif konsisten pada **kelima tanggal uji**
(+1,24 sampai +1,56 dB). Kontribusi penelitian ini: (i) evaluasi SR termal pada
dataset bersama dengan **pembagian spasial** untuk mencegah kebocoran antar
tanggal, (ii) **protokol evaluasi bermask** yang hanya menilai piksel dengan
suhu fisik wajar, (iii) bukti bahwa **strategi residual lebih menentukan daripada
kedalaman jaringan** pada dataset berukuran kecil — dua arsitektur yang lebih
dalam justru berada di bawah atau setara interpolasi, dan (iv) rantai penelitian
yang dapat direproduksi penuh pada satu GPU kelas menengah (RTX 2060 12 GB,
puncak VRAM 0,94 GB, pelatihan 8 menit).

**Kata kunci:** super-resolution, citra termal, Landsat 8, ST_B10, residual CNN,
suhu permukaan, Pulau Jawa

## d. Abstract

**Abstract.** Landsat thermal bands have a native spatial resolution of about
100 m, so surface temperature (Land Surface Temperature, LST) detail at the
scale of city blocks, paddy plots, and industrial estates is not resolved; a
single thermal pixel blends several land-cover types into one average value.
This study designs and evaluates **ResidualThermalSR**, a residual convolutional
neural network with sub-pixel convolution (`PixelShuffle`) for **4×
super-resolution** onto the 30 m grid of Landsat 8 Collection 2 Level-2 thermal
imagery (`ST_B10`). The model is trained on a **shared dataset provided by the
supervisor**, covering three groups of regencies/cities in Java
(Bekasi–Karawang–Kota Bekasi; Demak–Jepara–Kota Semarang;
Gresik–Surabaya–Mojokerto–Sidoarjo) on five dry-season dates between 2020 and
2025. A total of 2,460 patch pairs were built with synthetic **bicubic 4×**
degradation (HR 256×256 → LR 64×64) and split **spatially by province**: 1,232
training patches (West Java), 324 validation patches (Central Java), and **904
held-out test patches (East Java)**. Training uses an **L1** loss, the
**AdamW** optimizer, and a learning rate of **5×10⁻⁴**, following the agreed
recipe so that results are comparable with attention-based work on the same
dataset. On all 904 test patches the model reaches **55.58 dB** PSNR against a
bicubic baseline of **54.07 dB** (**+1.51 dB**), SSIM **0.9904** versus 0.9871,
and MAE **0.169 °C** versus **0.212 °C** (**20.6%** lower). It outperforms every
deep-learning comparator: EDSR 54.29 dB, VDSR 54.04 dB, and ESPCN 52.89 dB. A
paired Wilcoxon test shows the model **wins on 904 of 904 patches without
exception** (r_rb = 1.000; p = 1.5×10⁻¹⁴⁹; the first percentile of the difference
is still +0.53 dB), so the advantage is systematic rather than an averaging effect.
Repeating training with three seeds gives **55.583 ± 0.006 dB** (gain
**+1.516 ± 0.006 dB**), so the advantage does not depend on a single initialisation. The
gain is positive on **all five test dates** (+1.24 to +1.56 dB). Contributions:
(i) thermal SR evaluation on a shared dataset with a **spatial split** to prevent
cross-date leakage, (ii) a **masked evaluation protocol** that scores only
physically plausible temperature pixels, (iii) evidence that on a small dataset
**the residual strategy matters more than network depth** — two deeper
architectures fall below or match plain interpolation — and (iv) a fully
reproducible pipeline that runs on a single mid-range GPU (RTX 2060 12 GB, peak
VRAM 0.94 GB, 8-minute training).

**Keywords:** super-resolution, thermal imagery, Landsat 8, ST_B10, residual
CNN, land surface temperature, Java

## e. Surat Pernyataan Tidak Plagiat

> "Saya yang bertanda tangan di bawah ini menyatakan bahwa Tugas Akhir yang
> berjudul *Super-Resolution Citra Termal Landsat untuk Peningkatan Detail Suhu
> Permukaan pada Wilayah Sampel Pulau Jawa Menggunakan Residual Convolutional
> Neural Network* adalah hasil karya saya sendiri. Semua sumber data, kode, dan
> pustaka yang saya gunakan telah saya sebutkan dan saya cantumkan dalam Daftar
> Pustaka. Apabila di kemudian hari terbukti terdapat unsur plagiat, saya
> bersedia menerima sanksi sesuai peraturan yang berlaku."
>
> **[NAMA MAHASISWA] · [NIM] · [TANGGAL]**

## f. Kata Pengantar

Puji syukur penulis panjatkan atas selesainya Tugas Akhir ini. Topik ini dipilih
karena keterbatasan resolusi band termal Landsat menjadi hambatan nyata dalam
pemantauan panas permukaan di Indonesia: data tersedia gratis dan kontinu, tetapi
skalanya terlalu kasar untuk mendukung keputusan pada tingkat blok. Penulis
berterima kasih kepada pembimbing atas arahan metodologis — khususnya penetapan
dataset bersama dan resep pelatihan yang seragam, yang membuat hasil penelitian
ini dapat dibandingkan secara adil dengan penelitian arsitektur lain pada dataset
yang sama. Ucapan terima kasih juga disampaikan kepada penyedia data terbuka
(USGS Landsat Collection 2 Level-2 dan Google Earth Engine), pengelola
laboratorium komputasi, serta rekan satu tim yang menyediakan diskusi teknis
mengenai pembagian data dan protokol evaluasi. Penulis menyadari bahwa laporan
ini memiliki keterbatasan — terutama cakupan wilayah yang tidak merata dan
ketiadaan band kualitas (QA_PIXEL) pada dataset yang dipakai — dan telah
menyatakan keterbatasan tersebut secara terbuka pada Bab III dan Bab IV. Semoga
penelitian ini bermanfaat dan dapat dilanjutkan oleh peneliti berikutnya.

## g. Daftar Isi

> Nomor halaman diisi saat ekspor PDF (lihat `docs/Ekspor Dokumen - DOCX & PDF.md`).
> Daftar isi ini dibangun dari heading naskah, sehingga selalu sama dengan isi.

**Bagian Awal**

| a. | Lembar Judul |
| b. | Lembar Pengesahan |
| c. | Abstrak |
| d. | Abstract |
| e. | Surat Pernyataan Tidak Plagiat |
| f. | Kata Pengantar |
| g. | Daftar Isi |
| h. | Daftar Tabel |
| i. | Daftar Gambar |
| j. | Daftar Simbol |


**BAB I — PENDAHULUAN**

- **1.1** Latar Belakang
- **1.2** Perumusan Masalah
- **1.3** Batasan Masalah
- **1.4** Tujuan Penelitian
- **1.5** Manfaat Penelitian
- **1.6** Sistematika Penulisan

**BAB II — LANDASAN TEORI**

- **2.1** Suhu Permukaan Daratan dan Penginderaan Termal
    - 2.1.1 Radiasi Termal dan Land Surface Temperature
    - 2.1.2 Landsat 8 dan Band ST_B10
    - 2.1.3 Keterbatasan Resolusi Spasial dan Gangguan Awan
    - 2.1.4 Geometri Orbit dan Cakupan Data
- **2.2** Super-Resolution
    - 2.2.1 Formulasi Masalah
    - 2.2.2 Protokol Degradasi
    - 2.2.3 Dari Interpolasi Klasik ke Pembelajaran Mendalam
- **2.3** Arsitektur CNN untuk Super-Resolution
    - 2.3.1 SRCNN
    - 2.3.2 VDSR dan Pembelajaran Residual
    - 2.3.3 ESPCN dan Sub-Piksel Konvolusi
    - 2.3.4 EDSR
    - 2.3.5 RCAN dan Mekanisme Perhatian
    - 2.3.6 Transformer: SwinIR
    - 2.3.7 GAN dan Trade-off Persepsi
- **2.4** Super-Resolution pada Citra Termal
    - 2.4.1 Tantangan PBVS dan TherISuRNet
    - 2.4.2 SR Termal di Luar Penginderaan Jauh
    - 2.4.3 SR pada Data Landsat dan Penginderaan Jauh
- **2.5** Downscaling LST dan Peran Data Bantu
- **2.6** Kualitas Data: Masking Piksel Tidak Sah
- **2.7** Evaluasi: Metrik dan Uji Statistik
    - 2.7.1 PSNR, SSIM, dan MAE
    - 2.7.2 Uji Berpasangan
    - 2.7.3 Mengapa Baseline Interpolasi Wajib Ada
- **2.8** Penelitian Terkait: Keluarga Pendekatan Peningkatan Resolusi Termal
- **2.9** Posisi Penelitian: Celah dan Kebaruan
- **2.10** Kerangka Pemikiran

**BAB III — METODOLOGI PENELITIAN**

- **3.1** Jenis dan Pendekatan Penelitian
- **3.2** Lokasi dan Waktu Penelitian
- **3.3** Data Penelitian
    - 3.3.1 Citra Termal Landsat 8
    - 3.3.2 ERA5-Land
    - 3.3.3 Wilayah Sampel dan Pembagian Data
    - 3.3.4 Jumlah Data
- **3.4** Praproses Data
    - 3.4.1 Konversi DN ke Suhu Permukaan
    - 3.4.2 Masking Piksel Tidak Valid
    - 3.4.3 Pembentukan Pasangan HR–LR
    - 3.4.4 Ekstraksi Patch
    - 3.4.5 Normalisasi
    - 3.4.6 NDVI sebagai Band Pendamping, Bukan Kanal Masukan
- **3.5** Perancangan Model ResidualThermalSR
    - 3.5.1 Gagasan Dasar: Belajar Koreksi, Bukan Mengganti
    - 3.5.2 Arsitektur
    - 3.5.3 Mengapa Residual dan Mengapa Dibatasi
- **3.6** Prosedur Pelatihan
- **3.7** Model Pembanding dan Baseline
- **3.8** Metrik Evaluasi dan Uji Statistik
    - 3.8.1 Metrik
    - 3.8.2 Uji Berpasangan
    - 3.8.3 Aturan Anti-Cherry-Pick
- **3.9** Alur Penelitian
- **3.10** Reproduksibilitas dan Lingkungan Komputasi
- **3.11** Keterbatasan Metodologi

**BAB IV — HASIL DAN PEMBAHASAN**

- **4.1** Lingkungan Eksperimen dan Biaya Komputasi
- **4.2** Kurva Pelatihan
- **4.3** Perbandingan Kuantitatif pada Seluruh Patch Uji
- **4.4** Uji Berpasangan
- **4.5** Pengaruh Tekstur Patch terhadap PSNR
    - 4.5.1 Konsistensi lintas tanggal
- **4.6** Studi Kasus: Terburuk, Median, dan Terbaik
- **4.7** Efisiensi Komputasi
- **4.8** Catatan tentang Cakupan Wilayah dan Purwarupa
- **4.9** Pembahasan
    - 4.9.1 Mengapa selisihnya kecil
    - 4.9.2 Mengapa tetap berarti
    - 4.9.3 Mengapa urutan arsitektur berbeda dari literatur
    - 4.9.4 Perbandingan dengan literatur
    - 4.9.5 Keterbatasan
    - 4.9.6 Ancaman terhadap validitas
    - 4.9.7 Ketahanan terhadap Seed Inisialisasi
- **4.10** Implikasi Praktis
- **4.11** Ringkasan Temuan

**BAB V — PENUTUP**

- **5.1** Kesimpulan
- **5.2** Keterbatasan
- **5.3** Saran

**DAFTAR PUSTAKA**


**LAMPIRAN**

- Lampiran A — Pemetaan Persamaan Matematis ke Implementasi Kode
- Lampiran B — Daftar Berkas Artefak
- Kaitan Dokumen


## h. Daftar Tabel

| Nomor | Nama Tabel | Halaman |
|---|---|---|
| Tabel 2.1 | Keluarga pendekatan peningkatan resolusi citra termal | … |
| Tabel 2.2 | Perbandingan penelitian terkait dan posisi penelitian ini | … |
| Tabel 3.1 | Karakteristik data Landsat 8 yang dipakai | … |
| Tabel 3.2 | Wilayah sampel dan pembagian data | … |
| Tabel 3.3 | Spesifikasi dataset patch | … |
| Tabel 3.4 | Hyperparameter pelatihan | … |
| Tabel 3.5 | Metrik dan maknanya | … |
| Tabel 4.1 | Lingkungan dan biaya komputasi | … |
| Tabel 4.2 | Perbandingan kuantitatif seluruh metode pada 904 patch uji | … |
| Tabel 4.3 | Hasil uji berpasangan Wilcoxon antar-metode | … |
| Tabel 4.4 | PSNR menurut kelompok tekstur patch | … |
| Tabel 4.5 | PSNR per tanggal uji (5 tanggal, Jawa Timur) | … |
| Tabel 4.6 | Tiga patch representatif | … |
| Tabel 4.7 | Perbandingan ukuran model dan biaya | … |
| Tabel 4.8 | Pengulangan model utama pada tiga seed | … |

## i. Daftar Gambar

| Nomor | Nama Gambar | Halaman |
|---|---|---|
| Gambar 3.1 | Arsitektur ResidualThermalSR | … |
| Gambar 3.2 | Alur pipeline penelitian (10 tahap, sesuai urutan pada teks) | … |
| Gambar 4.1 | Kurva loss pelatihan dan validasi model utama | … |
| Gambar 4.2 | Perbandingan kualitatif: input LR, bicubic, SR model, dan peta galat | … |
| Gambar 4.3 | Distribusi selisih PSNR per patch | … |
| Gambar 4.4 | Antarmuka purwarupa: hasil SR per ubin dan metrik kualitas | … |

## j. Daftar Simbol

| Simbol | Arti |
|---|---|
| x | citra termal resolusi tinggi (acuan, HR) |
| y | citra termal resolusi rendah (LR) |
| k | kernel degradasi (penskalaan bicubic 4×) |
| s | faktor skala super-resolution (nilai: 4) |
| F(x) | fungsi residual yang dipelajari jaringan |
| H(x) | keluaran akhir jaringan (SR) |
| r | faktor sub-piksel pada `PixelShuffle`; r = s = 4 |
| M | mask validitas piksel (1 = sah, 0 = tidak valid) |
| PSNR | *Peak Signal-to-Noise Ratio* (dB) |
| SSIM | *Structural Similarity Index Measure* |
| MAE | *Mean Absolute Error* (pada data [0,1]; dikonversi ke °C) |
| LST | *Land Surface Temperature* (suhu permukaan tanah) |
| r_rb | *rank-biserial correlation* (ukuran efek uji Wilcoxon) |

---

# BAB I — PENDAHULUAN

## 1.1 Latar Belakang

### (a) Definisi usulan/kasus penelitian

Band termal Landsat, yaitu `ST_B10` pada produk **Collection 2 Level-2**, menyimpan
suhu kecerahan permukaan dengan resolusi spasial asli sekitar **100 m**, jauh lebih
kasar daripada band reflektifnya yang beresolusi 30 m. Band ini menjadi sumber arus
utama untuk memperoleh **suhu permukaan tanah (Land Surface Temperature, LST)** dari
satelit karena tersedia gratis, konsisten, dan telah dikoreksi secara radiometrik
[8], [18]. Konsekuensinya, satu piksel termal mewakili hamparan sekitar satu hektar:
pada kawasan perkotaan satu piksel bercampur antara jalan, atap, dan pohon; pada
lahan pertanian satu piksel mencampur petak sawah dengan pematang dan saluran
irigasi. Detail panas yang sesungguhnya dibutuhkan untuk diagnosis lingkungan — blok
bangunan terpanas, petak sawah yang paling cepat kering, atau area industri yang
paling menyumbang panas — **hilang di dalam satu angka rata-rata**.

Kasus penelitian ini adalah **rekonstruksi detail spasial citra termal Landsat
dengan super-resolution (SR) berbasis pembelajaran mesin**. Secara formal, diberikan
citra termal resolusi rendah y dan faktor skala s = 4, penelitian ini hendak
mempelajari fungsi yang memulihkan citra resolusi tinggi x dari y, yaitu memetakan
patch masukan 64 × 64 piksel menjadi keluaran **256 × 256 piksel** yang lebih tajam
strukturnya, tanpa menambah sensor baru dan tanpa mengubah data mentah.

Wilayah kajian mengikuti **dataset bersama yang ditetapkan pembimbing**: tiga
kelompok kabupaten/kota yang mewakili karakter pesisir-urban Jawa, yaitu
Bekasi–Karawang–Kota Bekasi (Jawa Barat), Demak–Jepara–Kota Semarang (Jawa Tengah),
dan Gresik–Surabaya–Mojokerto–Sidoarjo (Jawa Timur). Ketiganya adalah kawasan
padat dengan percampuran permukiman, industri, dan lahan pertanian — kondisi yang
membuat pencampuran piksel (mixed pixel) paling terasa.

### (b) Ringkasan permasalahan di tingkat institusi

> **Catatan kejujuran metodologis.** Tugas Akhir ini **tidak dilaksanakan di dalam
> perusahaan atau organisasi mitra**; penelitian berlangsung mandiri dengan data
> satelit terbuka. Karena itu butir **q pada susunan TA (Surat Selesai Riset dari
> Instansi) tidak berlaku** dan perlu dikonfirmasi ke pembimbing. Bagian ini
> membaca "tingkat organisasi" sebagai **kebutuhan institusi pengguna data**
> (pemda/BPBD, BMKG, BIG, BRIN, serta dinas pertanian).

Pada tingkat institusi, permasalahan yang nyata adalah **ketidaksesuaian skala
antara data yang tersedia dan keputusan yang harus diambil**:

1. **Pemetaan panas perkotaan.** Kajian pulau panas perkotaan di Indonesia umumnya
   memakai langsung LST resolusi asli Landsat [17], [21]. Pada resolusi ±100 m,
   variasi suhu antar-blok dalam satu kecamatan tidak terpisah, sehingga arah
   mitigasi (penambahan tutupan pohon, penataan atap) sulit ditargetkan pada blok
   tertentu.
2. **Pemantauan suhu regional dengan sensor kasar.** Studi wilayah Jawa Timur
   memanfaatkan kanal termal Sentinel-3 SLSTR beresolusi ±1 km [16]; pada skala ini
   satu piksel mewakili ratusan hektar.
3. **Rantai ketidakpastian LST.** Penurunan LST dari Landsat masih bergantung pada
   asumsi emisivitas permukaan yang diturunkan dari indeks vegetasi [19]. Institusi
   pengguna memerlukan produk yang lebih tajam **tanpa menambah asumsi baru yang
   tidak terverifikasi**.
4. **Kualitas data yang tidak seragam.** Data termal tropis selalu mengandung awan,
   bayangan awan, dan tepi *scene*. Praktik mengganti nilai awan secara sembarangan
   dapat menghasilkan keputusan salah, misalnya "panas ekstrem" yang sebenarnya
   hanya awan.

Permasalahan di atas bermuara pada satu kebutuhan praktis: **produk suhu permukaan
yang lebih tajam, jujur soal piksel tidak valid, dan dapat diolah pada perangkat
komputasi yang tersedia di institusi maupun laboratorium kampus**.

### (c) Ringkasan penelitian sebelumnya di Indonesia

Penelitian suhu permukaan berbasis penginderaan jauh di Indonesia sudah cukup banyak,
tetapi hampir semuanya bergerak pada **penurunan dan pemetaan LST**, bukan pada
**rekonstruksi resolusi**:

1. **Estimasi LST dari Landsat 9** dilakukan untuk Kabupaten Lamongan dan divalidasi
   terhadap suhu udara pengamatan [18].
2. **Studi variasi LST Jawa Timur** memakai Sentinel-3 SLSTR untuk memetakan pola
   suhu regional [16].
3. **Kajian pulau panas perkotaan Jakarta** menganalisis hubungan tutupan lahan dan
   LST dari citra Landsat [17], sedangkan **kajian Surabaya** menganalisis pola
   distribusi dan perubahan LST antar-tahun [21].
4. **Rekonstruksi variasi spasial LST di Jawa bagian selatan** berbasis Landsat
   OLI/TIRS [20].
5. **Emisivitas permukaan dari NDVI Landsat 8** dianalisis pengaruhnya terhadap
   pembentukan LST [19].
6. **Analisis multitemporal NDVI dan LST** menunjukkan keterkaitan tutupan vegetasi
   dengan suhu permukaan [23].
7. **Peningkatan resolusi spasial LST Indonesia** pernah dilakukan melalui **fusi dua
   sensor** (Sentinel-2 + Landsat) dengan hasil dinilai secara visual dan statistik
   [15] — pendekatan ini memerlukan dua sensor yang tersedia pada waktu hampir
   bersamaan.

Di sisi internasional, upaya menaikkan ketajaman citra termal sudah ditempuh dengan
karakter yang berbeda dari kebutuhan kita: TherISuRNet dikembangkan untuk citra
termal kamera tangan dan tantangan PBVS [5], SR termal **multi-citra** memanfaatkan
beberapa observasi sekaligus [6], tantangan PBVS 2024 merekrut model mutakhir pada
dataset termal kamera [7], *hypersharpening* LST menambahkan band reflektif Landsat
OLI sebagai bahan penajaman [12], *cross-scale diffusion* merekonstruksi LST dengan
model generatif [14], sedangkan literatur SR penginderaan jauh lainnya menyasar band
optik [9], [10]. Pendekatan *downscaling* statistik juga telah lama dipakai untuk
menghaluskan LST perkotaan [11], dan rekonstruksi LST lintas sumber dikembangkan
untuk wilayah dengan data terbatas [13]. Pada data nyata, evaluasi SR Sentinel-2
menunjukkan bahwa performa pada degradasi sintetik **belum tentu** berlanjut pada
degradasi dunia nyata [22].

### (d) Gap penelitian

| Aspek | Penelitian sebelumnya | Penelitian ini |
|---|---|---|
| Data masukan | Kamera termal tangan (PBVS) [5], [6], [7]; multi-sensor [15]; OLI+TIRS [12]; Sentinel-2 [22] | **Satu band termal satelit** Landsat 8 `ST_B10` saja |
| Sasaran | SR citra termal kamera, penajaman dengan bantuan band optik [12], atau penurunan skala statistik [11] | Rekonstruksi struktur termal 4× dari **citra termal itu sendiri** |
| Konteks Indonesia | Penurunan/pemetaan LST resolusi asli [16]–[21], [23]; peningkatan resolusi via **fusi dua sensor** [15] | **Belum ada** SR pembelajaran mesin pada band termal Landsat untuk wilayah sampel Jawa |
| Pembagian data | Umumnya acak per patch atau per tahun | **Spasial per provinsi**, karena area yang sama muncul pada 5 tanggal dengan tumpang tindih 87–98% |
| Perlakuan piksel tidak valid | Sering tidak dibahas eksplisit | Mask wajib: patch < 90% valid dibuang; loss & metrik hanya pada piksel sah |
| Sumber daya komputasi | Model termal mutakhir umumnya puluhan juta parameter | Model ringan **1.182.913 parameter**, terlatih di GPU kelas menengah (RTX 2060, VRAM 12 GB, puncak 0,94 GB) |
| Kejujuran hasil | Sebagian laporan hanya menampilkan contoh terbaik | Kasus **terburuk, median, dan terbaik** dilaporkan; seluruh 904 patch uji dihitung; selisih diuji berpasangan |

Tiga hal yang secara khusus membedakan penelitian ini:

1. **Objeknya band termal satelit, bukan kamera termal.** Literatur SR termal paling
   relevan dibangun di atas citra kamera tangan beresolusi lebih tinggi tetapi
   bercakupan sempit [5], [6], [7]; menerapkannya pada citra satelit termal tropis
   memunculkan masalah baru: awan, uap air, dan pencampuran piksel lintas tutupan
   lahan.
2. **Protokol yang sadar-mask dan sadar-kebocoran.** Piksel dengan suhu di luar
   rentang fisik dibuang, bukan diisi secara semu; loss dan metrik hanya dihitung
   pada piksel sah. Pembagian data dilakukan secara spasial karena satu lokasi dapat
   muncul pada lima tanggal berbeda — tanpa itu, angka evaluasi akan terlalu
   optimistis.
3. **Reproduksibilitas di perangkat terbatas.** Seluruh rantai — praproses,
   pelatihan, evaluasi, sampai purwarupa — dapat dijalankan pada satu GPU kelas
   menengah dan diverifikasi ulang lewat berkas metrik JSON serta skrip yang
   tersedia, bukan hanya lewat gambar.

### (e) Usulan penelitian tugas akhir

Penelitian ini mengusulkan **ResidualThermalSR**, sebuah jaringan *residual
convolutional neural network* dengan **sub-piksel konvolusi (`PixelShuffle`)** untuk
SR 4× citra termal Landsat. Arsitektur ini menggabungkan tiga gagasan yang sudah
mapan: kedalaman residual untuk memudahkan optimasi jaringan dalam [1], [2], [3];
sub-piksel konvolusi agar pembesaran dilakukan di ruang fitur dan bukan di ruang
piksel [4]; dan **kepala residual yang diinisialisasi nol** sehingga keluaran awal
jaringan identik dengan interpolasi bicubic, dan jaringan hanya belajar **koreksi**
di atasnya.

Kebaruan terapan yang diusulkan ada pada **protokol**, bukan pada sensasi
arsitektur: (i) praproses yang menolak piksel dengan suhu di luar rentang fisik
250–345 K dan menolak patch dengan piksel valid di bawah 90%; (ii) loss L1 bermask
dan metrik yang dihitung **hanya pada piksel valid**; (iii) **pembagian data
spasial per provinsi** untuk mencegah kebocoran antar tanggal; dan (iv) penilaian
yang jujur — melaporkan **seluruh** 904 patch uji, menyertakan kasus terburuk, serta
menguji beda antar-model dengan uji berpasangan Wilcoxon.

Hasilnya, pada seluruh **904 patch uji** Jawa Timur dengan degradasi **bicubic 4×**,
model mencapai **PSNR 55,58 dB** berbanding **54,07 dB** untuk bicubic
(**+1,51 dB**), SSIM **0,9904** berbanding 0,9871, dan MAE **0,169 °C** berbanding
**0,212 °C**. Model pembanding pada protokol yang sama — **EDSR** (54,29 dB),
**VDSR** (54,04 dB), dan **ESPCN** (52,89 dB) — menunjukkan bahwa keunggulan ini
tidak otomatis dimiliki arsitektur yang lebih dalam. Uji berpasangan Wilcoxon atas
904 patch memberi **r_rb = 1,000** dengan tingkat kemenangan **100%** terhadap
bicubic (tidak ada patch yang kalah) dan persentil ke-1 selisih masih +0,53 dB,
sehingga keunggulan bersifat sistematis. Selisih positif konsisten pada kelima
tanggal uji (+1,24 sampai +1,56 dB).

## 1.2 Perumusan Masalah

1. Bagaimana merancang arsitektur **ResidualThermalSR** (residual block + sub-piksel
   konvolusi) yang mampu melakukan super-resolution **4×** pada citra termal Landsat
   `ST_B10`, dengan jumlah parameter yang dapat dilatih pada GPU kelas menengah?
2. Bagaimana **menyusun protokol praproses dan pembagian data** yang mencegah dua
   sumber galat sekaligus: piksel dengan suhu tidak wajar yang dianggap sah, dan
   kebocoran data akibat satu lokasi muncul pada beberapa tanggal?
3. Seberapa besar peningkatan kualitas yang dicapai model dibandingkan **interpolasi
   klasik (nearest, bilinear, bicubic)** dan model pembanding **ESPCN**, **VDSR**,
   serta **EDSR** pada seluruh 904 patch uji, diukur dengan PSNR, SSIM, dan MAE?
4. Apakah perbedaan kinerja antar-model bersifat **sistematis** secara statistik
   (bukan kebetulan pengambilan sampel), dan pada bagian mana model masih
   tertinggal?
5. Bagaimana hasil tersebut **disajikan** dalam purwarupa perangkat lunak yang dapat
   diuji, dengan pemisahan tegas antara metrik evaluasi resmi dan angka satu ubin?

## 1.3 Batasan Masalah

1. **Data.** Landsat 8 Collection 2 Level-2 band `ST_B10`, **15 scene** (3 kelompok
   kabupaten × 5 tanggal, 2020–2025) sesuai dataset bersama pembimbing. ERA5-Land
   tersedia pada dataset tetapi **tidak dipakai sebagai masukan model** karena
   ketidaksesuaian skala spasial (±11 km berbanding grid 30 m) — keputusan DEC-028.
2. **Degradasi sintetik.** Pasangan latih dibuat secara **sintetik** dengan penurunan
   skala bicubic 4× (LR 64 × 64 dari HR 256 × 256). Ini adalah kerangka
   *reduced-resolution reconstruction*; penelitian ini **tidak** mengklaim melakukan
   SR fisis dari 100 m ke 25 m pada citra nyata.
3. **Awan.** Penelitian ini **tidak** melakukan *cloud removal* maupun inpainting.
   Nilai piksel tidak valid tetap `NaN` dan tidak ditebak.
4. **Ketiadaan QA_PIXEL.** Berkas dataset yang dipakai **tidak menyertakan band
   `QA_PIXEL`**, sehingga deteksi awan berbasis bit produk USGS tidak dapat
   dijalankan. Mask valid dibangun dari rentang fisik suhu (250–345 K). Karena itu
   **klaim "bebas awan" tidak dibuat** pada laporan ini. Kemampuan masking berbasis
   QA_PIXEL tetap tersedia di dalam kode dan akan diaktifkan bila band tersebut
   tersedia pada ekspor berikutnya.
5. **NDVI tidak dipakai sebagai masukan.** Band NDVI pada dataset mengandung nilai di
   luar rentang fisik [−1, 1] (hingga ±5.800) karena dihitung tanpa *clip* dari
   reflectance yang dapat bernilai negatif, dan band mentah SR_B4/SR_B5 tidak ikut
   diekspor sehingga tidak dapat diperbaiki. Selain itu NDVI beresolusi 30 m identik
   dengan target rekonstruksi, sehingga memakainya sebagai masukan akan membocorkan
   informasi yang justru menjadi tugas model.
6. **Cakupan wilayah tidak merata.** Diukur terhadap kotak kabupaten sampel, cakupan
   area sah adalah 87–99% (Jawa Barat), **10–13% (Jawa Tengah)**, dan 28–87% (Jawa
   Timur). Penyebabnya geometri orbit: satu tanggal hanya melintasi satu jalur
   satelit. Konsekuensinya, **peta mosaik seluruh Pulau Jawa tidak dihasilkan** pada
   penelitian ini.
7. **Evaluasi.** Evaluasi utama memakai degradasi sintetik pada split uji Jawa Timur;
   evaluasi pada degradasi dunia nyata serta pengulangan multi-seed belum dilakukan.
8. **Model.** Penelitian ini tidak mengejar arsitektur tercanggih (mis. SwinIR [25])
   karena keterbatasan VRAM 12 GB. Model pembanding memakai learning rate 1×10⁻⁴ dan
   *gradient clipping* 1,0 karena pada 5×10⁻⁴ tanpa clipping EDSR divergen — 
   pengecualian ini dinyatakan terbuka di Bab III.

## 1.4 Tujuan Penelitian

1. **Merancang** arsitektur ResidualThermalSR (8 residual block, 64 kanal fitur,
   `PixelShuffle` 4×) beserta kepala residual berinisialisasi nol, dan memetakan
   setiap komponen arsitektur ke operator PyTorch yang berkorespondensi dengan
   persamaan matematisnya.
2. **Menerapkan** rangkaian praproses yang jujur: konversi DN ke Celsius, pemaskan
   piksel di luar rentang fisik, penolakan patch dengan piksel valid < 90%,
   normalisasi pada rentang yang sama antara latih dan evaluasi, serta pembagian
   data spasial per provinsi.
3. **Mengukur** kualitas model terhadap tiga baseline interpolasi dan tiga model
   pembanding pada **seluruh** 904 patch uji, memakai PSNR, SSIM, dan MAE — termasuk
   MAE dalam satuan °C.
4. **Menguji** perbedaan antar-model secara statistik dengan uji berpasangan Wilcoxon
   atas patch yang sama, disertai tingkat kemenangan dan ukuran efek.
5. **Membangun** purwarupa perangkat lunak (Streamlit) yang menyajikan hasil SR per
   ubin beserta metriknya, dengan pemisahan tegas antara metrik resmi dan angka satu
   ubin.
6. **Mendokumentasikan** seluruh rantai penelitian (kode, konfigurasi, berkas metrik
   JSON, gambar, dan catatan keputusan) sehingga hasil dapat diperiksa dan diulang.

## 1.5 Manfaat Penelitian

**Manfaat bagi ilmu komputer.** Penelitian ini memberi contoh lengkap bagaimana
persamaan super-resolution diterjemahkan menjadi program PyTorch yang dapat diaudit,
termasuk penanganan piksel tidak valid dan pencegahan kebocoran data — dua hal yang
sering menjadi sumber klaim berlebihan pada literatur SR. Perbandingan empat
arsitektur pada dataset yang sama menambah bukti empiris tentang **kapan
kompleksitas model benar-benar membantu dan kapan tidak**: pada dataset berukuran
kecil, strategi residual terbukti lebih menentukan daripada kedalaman jaringan.

**Manfaat bagi masyarakat (dampak sosial).**

1. **Kesehatan dan kenyamanan kota.** Peta suhu yang lebih tajam memungkinkan
   penargetan penambahan tutupan pohon atau penataan atap pada blok yang benar-benar
   terpanas, bukan pada kecamatan secara umum.
2. **Ketahanan pangan.** Pada lanskap pertanian yang terfragmentasi, detail suhu
   mikro membantu mengidentifikasi petak yang paling cepat tertekan panas dan
   kekeringan.
3. **Mitigasi risiko kebakaran.** Suhu permukaan yang lebih rinci membantu menyusun
   skala prioritas pengawasan pada musim kemarau.
4. **Akses data yang setara.** Karena seluruh rantai berjalan pada GPU kelas menengah
   dengan perangkat lunak bebas (PyTorch, GDAL, Streamlit) dan data terbuka,
   institusi daerah dan perguruan tinggi tanpa pusat data besar dapat memproduksi
   peta suhu resolusinya sendiri.
5. **Edukasi dan keterbukaan.** Purwarupa dengan panel *quality control*
   memperlihatkan secara terbuka piksel mana yang tidak dinilai, sehingga pengguna
   non-ahli tidak salah membaca peta sebagai "citra tanpa awan".

## 1.6 Sistematika Penulisan

**Bab I** memuat latar belakang, perumusan masalah, batasan, tujuan, dan manfaat.
**Bab II** memuat landasan teori LST, super-resolution, arsitektur CNN, SR termal,
masking, dan metrik evaluasi. **Bab III** memuat metodologi: data, praproses,
arsitektur, prosedur pelatihan, metrik, dan keterbatasan. **Bab IV** memuat hasil dan
pembahasan: biaya komputasi, perbandingan kuantitatif, uji berpasangan, analisis
tekstur, konsistensi lintas tanggal, studi kasus, dan ancaman validitas. **Bab V**
memuat kesimpulan, keterbatasan, dan saran.

---

# BAB II — LANDASAN TEORI

Bab ini menyusun dasar konseptual yang dipakai pada Bab III: sifat data termal
Landsat, rumusan masalah super-resolution, arsitektur jaringan yang relevan,
penanganan piksel tidak valid, dan cara menilai hasil secara jujur. Setiap bagian
diakhiri dengan penjelasan mengapa teori tersebut relevan bagi penelitian ini.

## 2.1 Suhu Permukaan Daratan dan Penginderaan Termal

### 2.1.1 Radiasi Termal dan Land Surface Temperature

Semua benda dengan suhu di atas nol mutlak memancarkan radiasi elektromagnetik.
Untuk permukaan bumi pada suhu 250–330 K, puncak pancaran berada pada panjang
gelombang 8–14 µm (inframerah termal). Sensor termal mengukur **radiansi** pada
jendela gelombang tersebut, lalu mengonversinya menjadi **suhu kecerahan**
(*brightness temperature*) dan, setelah koreksi emisivitas serta pengaruh atmosfer,
menjadi **Land Surface Temperature (LST)** [8].

LST berbeda dari suhu udara. Ia menggambarkan suhu kulit permukaan (tanah, atap,
air, tajuk vegetasi) sehingga sangat peka terhadap tutupan lahan: kawasan terbangun
umumnya lebih hangat daripada sawah beririgasi atau hutan pada jam yang sama
[17], [21]. Perbedaan inilah yang membuat LST menjadi indikator penting untuk kajian
*urban heat island*, kekeringan, dan neraca energi permukaan.

### 2.1.2 Landsat 8 dan Band ST_B10

Landsat 8 membawa **TIRS** (*Thermal Infrared Sensor*) dengan dua kanal termal.
Produk **Collection 2 Level-2** menyediakan kanal tunggal **ST_B10** yang telah
dikalibrasi menjadi suhu permukaan dengan skala:

**T(K) = DN × 0,00341802 + 149,0**

Produk ini juga menyertakan **QA_PIXEL**, pita kualitas berisi bit penanda awan,
bayangan, *cirrus*, *fill*, dan saturasi sensor. Keberadaan QA_PIXEL memungkinkan
penyaringan piksel secara eksplisit, bukan menebak dari nilai suhu. **Pada dataset
yang dipakai penelitian ini, band QA_PIXEL tidak ikut diekspor**, sehingga
penyaringan harus dilakukan berdasarkan kriteria fisik (lihat §2.6 dan §3.4.2).
Keterbatasan ini dinyatakan sejak bab teori agar tidak menimbulkan kesan bahwa
penelitian ini melakukan deteksi awan.

Satu hal teknis yang sering disalahpahami: **resolusi radiometrik asli TIRS adalah
±100 m**, sedangkan produk Level-2 menempatkan piksel pada grid 30 m melalui
*resampling*. Penelitian yang mengklaim "Landsat termal 30 m" tanpa penjelasan
berisiko menyesatkan pembaca. Karena itu Bab III menyatakan secara eksplisit bahwa
peningkatan resolusi dalam penelitian ini bersifat **sintetik** (grid 30 m → 7,5 m,
tanpa menambah informasi di bawah resolusi native TIRS ±100 m), bukan peningkatan
kemampuan sensor.

### 2.1.3 Keterbatasan Resolusi Spasial dan Gangguan Awan

Pada grid 30 m, satu piksel mewakili 900 m². Blok kota, sawah petak kecil, dan
koridor jalan tidak dapat dipisahkan; nilai piksel merupakan campuran (*mixed pixel*)
dari berbagai tutupan. Fisher [8] menunjukkan bahwa detail spasial LST menentukan
kegunaannya untuk kajian iklim lokal — inilah alasan ilmiah mengapa peningkatan
resolusi bernilai, bukan sekadar latihan teknis.

Awan tropis menambah dua masalah sekaligus: (i) puncak awan bersuhu jauh lebih
dingin sehingga menyerupai permukaan dingin yang halus, dan (ii) bayangan awan
mendinginkan permukaan di bawahnya. Keduanya menghasilkan nilai yang secara statistik
"mudah diprediksi" tetapi secara fisik salah, sehingga bila tidak dimask akan
menaikkan skor evaluasi secara semu.

### 2.1.4 Geometri Orbit dan Cakupan Data

Satelit Landsat bergerak pada orbit sinkron-matahari dengan jalur (*path*) bernomor
dan baris (*row*) tetap. Konsekuensi yang penting bagi penelitian ini: **pada satu
tanggal, hanya satu jalur yang melintas**. Wilayah yang lebih lebar daripada satu
jalur tidak akan terekam utuh pada tanggal tersebut, meskipun citranya bebas awan.
Pemahaman ini menjadi dasar diagnosis cakupan pada §3.3.3 dan menjadi alasan
mengapa peta mosaik seluruh pulau tidak dihasilkan pada penelitian ini.

## 2.2 Super-Resolution

### 2.2.1 Formulasi Masalah

Diberikan citra resolusi rendah y, super-resolution hendak mencari citra resolusi
tinggi x. Model degradasi yang dipakai adalah:

**y = D(x; k, s) + n**

dengan D operator degradasi (di sini: penskalaan bicubic dengan faktor s = 4), k
kernel degradasi, dan n derau. Karena masalah ini *ill-posed* — banyak x dapat
menghasilkan y yang sama — SR berbasis pembelajaran mesin memilih x yang paling
mungkin dengan mempelajari distribusi pasangan (y, x) dari data latih [1].

Pada penelitian ini s = 4, sehingga pemetaan yang dipelajari adalah 64 × 64 → 256 × 256
piksel. Penting dinyatakan: model mempelajari **invers dari operator degradasi yang
dipakai untuk membentuk data**, bukan invers dari proses fisis sensor. Klaim yang
diajukan karena itu dibatasi pada *reduced-resolution reconstruction*.

### 2.2.2 Protokol Degradasi

Dua protokol degradasi lazim dipakai: (i) *point subsampling*, mengambil setiap
piksel ke-s; dan (ii) penskalaan bicubic dengan *anti-aliasing* [22]. Protokol
pertama tidak meniru proses penginderaan nyata karena tidak ada penyaringan
frekuensi, sehingga pasangan menjadi terlalu mudah ditebak. Penelitian ini memakai
protokol kedua karena dapat diulang persis dan karena baseline bicubic memakai
kernel yang sama untuk menaikkan skala — sehingga perbandingan model terhadap
baseline bersifat *apples-to-apples*: yang diuji adalah kemampuan memperbaiki hasil
interpolasi, bukan perbedaan kernel.

Konsekuensi jujur dari pilihan ini: karena LR dibentuk oleh bicubic, baseline
bicubic bukan pembanding netral. Selisih PSNR yang wajar karena itu kecil, dan
keunggulan yang sangat besar justru mencurigakan (§4.9.1).

### 2.2.3 Dari Interpolasi Klasik ke Pembelajaran Mendalam

Interpolasi nearest, bilinear, dan bicubic menaikkan resolusi dengan bobot yang
ditentukan rumus, tanpa belajar dari data. Ketiganya menghasilkan citra yang lebih
halus tetapi tidak menambah struktur. Jaringan konvolusi mempelajari pemetaan dari
data: lapisan awal menangkap pola lokal, lapisan lebih dalam menangkap struktur, dan
lapisan rekonstruksi menyusun kembali citra [1]. Perkembangan dari SRCNN [1] ke
VDSR [2], ESPCN [4], EDSR [3], RCAN [24], sampai SwinIR [25] terutama menyangkut tiga hal:
kedalaman, efisiensi komputasi, dan mekanisme perhatian.

## 2.3 Arsitektur CNN untuk Super-Resolution

### 2.3.1 SRCNN

SRCNN [1] adalah arsitektur SR berbasis CNN pertama yang mapan: tiga lapisan
konvolusi (ekstraksi patch, pemetaan non-linear, rekonstruksi) yang dijalankan pada
citra yang sudah diperbesar. Kesederhanaannya membuatnya mudah direproduksi, tetapi
biaya komputasinya tinggi karena konvolusi berjalan pada resolusi HR.

### 2.3.2 VDSR dan Pembelajaran Residual

VDSR [2] memperdalam jaringan menjadi 20 lapisan dan memperkenalkan dua gagasan yang
dipakai luas: (i) **pembelajaran residual global**, yaitu jaringan memprediksi selisih
antara HR dan hasil interpolasi, bukan HR itu sendiri; dan (ii) **gradient clipping**
saat pelatihan agar gradien tidak meledak. VDSR memperbesar citra di awal, sehingga
seluruh konvolusi berjalan pada resolusi HR — inilah sebabnya model ini paling mahal
secara komputasi pada penelitian ini (§4.7).

### 2.3.3 ESPCN dan Sub-Piksel Konvolusi

ESPCN [4] memindahkan pekerjaan berat ke ruang resolusi rendah. Konvolusi dijalankan
pada citra LR, lalu lapisan terakhir menghasilkan `s²` kanal yang disusun ulang oleh
**`PixelShuffle`** menjadi citra HR. Hasilnya jauh lebih murah secara komputasi
dengan kualitas setara atau lebih baik. Mekanisme inilah yang dipakai pada lapisan
keluaran ResidualThermalSR.

### 2.3.4 EDSR

EDSR [3] menghapus *batch normalization* dari blok residual dan memperdalam jaringan
(16–32 blok). Penghapusan batch-norm menghemat memori dan, menurut penulisnya,
meningkatkan akurasi. EDSR menjadi pembanding utama pada penelitian ini karena
ukurannya hampir sama dengan model usulan (1.191.568 berbanding 1.182.913 parameter),
sehingga perbandingan mencerminkan perbedaan **strategi**, bukan kapasitas.

### 2.3.5 RCAN dan Mekanisme Perhatian

RCAN [24] memperkenalkan *residual channel attention*: jaringan belajar menimbang kanal
fitur yang penting. Pendekatan berbasis perhatian inilah yang dipakai pada penelitian
pasangan tim (Zharif) untuk dataset yang sama; karena itu protokol pelatihan
disamakan (L1 + AdamW + 5×10⁻⁴) agar perbandingan CNN versus attention bersifat adil.

### 2.3.6 Transformer: SwinIR

SwinIR [25] memakai *self-attention* berbasis jendela dan mencapai hasil terbaik pada
benchmark SR citra natural. Model ini **tidak diuji** pada penelitian ini karena
kebutuhan memori dan waktu latihnya melebihi kapasitas RTX 2060 12 GB dalam anggaran
penelitian. Ketiadaan ini dinyatakan sebagai batasan, bukan diabaikan.

### 2.3.7 GAN dan Trade-off Persepsi

SRGAN [26] menambahkan *adversarial loss* agar hasil terlihat lebih tajam secara persepsi.
Trade-off-nya diketahui luas: PSNR/SSIM dapat **turun** sementara ketajaman visual
naik. Karena metrik utama penelitian ini adalah kedekatan piksel, pendekatan GAN
tidak dipakai — dan bila dipakai, penurunan PSNR tidak boleh ditafsirkan sebagai
kegagalan.

## 2.4 Super-Resolution pada Citra Termal

### 2.4.1 Tantangan PBVS dan TherISuRNet

TherISuRNet [5] dirancang untuk tantangan *Perception Beyond the Visible Spectrum*
(PBVS), dengan citra termal kamera tangan. Karakteristiknya berbeda dari citra
satelit: cakupan sempit, tanpa atmosfer, dan kontras termal tinggi. PBVS 2024 [7]
melanjutkan tantangan ini dengan model mutakhir.

### 2.4.2 SR Termal di Luar Penginderaan Jauh

SR termal **multi-citra** [6] memanfaatkan beberapa observasi untuk merekonstruksi
satu citra resolusi tinggi. Pendekatan ini memerlukan data yang sejajar secara
geometris dan temporal — kondisi yang sulit dipenuhi pada citra satelit tropis yang
sering berawan. Karena itu penelitian ini memakai pendekatan **single-image**.

### 2.4.3 SR pada Data Landsat dan Penginderaan Jauh

Literatur SR penginderaan jauh umumnya menyasar band optik [9], [10] atau
memanfaatkan band reflektif untuk menajamkan termal (*hypersharpening*) [12].
Pendekatan *cross-scale diffusion* [14] dan *downscaling* statistik [11] juga telah
dipakai untuk LST. Perbedaan dengan penelitian ini: masukan yang dipakai hanya
**satu band termal**, tanpa bantuan band reflektif.

Evaluasi pada data nyata menunjukkan bahwa performa pada degradasi sintetik belum
tentu berlanjut pada degradasi dunia nyata [22] — peringatan yang dinyatakan pada
§4.9.5.

## 2.5 Downscaling LST dan Peran Data Bantu

Selain SR, LST dapat dihaluskan melalui *downscaling* statistik yang menghubungkan
LST dengan indeks vegetasi atau tutupan lahan [11], [13], [19]. Keunggulannya:
tidak memerlukan pelatihan jaringan. Kelemahannya: hubungan statistik yang dipakai
mungkin tidak berlaku di luar wilayah latih, dan asumsi emisivitas yang diturunkan
dari NDVI menambah sumber ketidakpastian [19].

Pada penelitian ini, **NDVI tidak dipakai sebagai masukan** karena dua alasan yang
dinyatakan di §3.4.6: nilainya belum sah pada dataset, dan resolusinya identik dengan
target sehingga menimbulkan kebocoran informasi. ERA5-Land juga tidak dipakai karena
ketidaksesuaian skala.

## 2.6 Kualitas Data: Masking Piksel Tidak Sah

Ada dua cara memask piksel yang tidak layak dinilai:

1. **Berbasis bit kualitas (QA_PIXEL).** Bit 0–4 menandai *fill*, *dilated cloud*,
   *cirrus*, *cloud*, dan *cloud shadow*; bitmask 31 membuang kelimanya. Cara ini
   paling tepat karena berasal dari produk USGS, tetapi **mensyaratkan band
   QA_PIXEL tersedia**.
2. **Berbasis rentang fisik.** Piksel dinyatakan sah bila suhunya berada dalam
   rentang yang wajar untuk wilayah kajian. Cara ini tidak mendeteksi awan secara
   langsung, tetapi membuang artefak tepi mask, kesalahan radiometrik, dan nilai
   `NaN`.

Penelitian ini memakai cara kedua karena cara pertama tidak dapat dijalankan pada
dataset yang tersedia. Implikasinya dinyatakan terbuka: **tahap ini bukan cloud
masking**, dan klaim "bebas awan" tidak dibuat. Rentang yang dipakai adalah
**250–345 K** (−23 °C sampai 72 °C), cukup lebar untuk mencakup seluruh variasi
suhu permukaan tropis tetapi cukup sempit untuk membuang nilai yang jelas tidak
fisik.

Selain mask piksel, kualitas patch juga disaring: patch dengan fraksi piksel sah di
bawah **90%** tidak dipakai. Ambang ini lebih ketat daripada penelitian sejenis
(80%) karena mask berbasis suhu tidak menangkap awan secara langsung.

## 2.7 Evaluasi: Metrik dan Uji Statistik

### 2.7.1 PSNR, SSIM, dan MAE

**PSNR** didefinisikan sebagai:

**PSNR = 10 · log₁₀ (MAX² / MSE)**

dengan MAX = `data_range` data. Karena data dinormalisasi ke [0,1], MAX = 1. PSNR
bersifat monoton terhadap MSE sehingga secara matematis **dioptimalkan oleh loss
MSE**, bukan L1 — konsekuensi yang diperiksa secara empiris pada §4.11.

**SSIM** mengukur kemiripan struktur (luminansi, kontras, struktur) dan berkisar
0–1. **MAE** mengukur rata-rata selisih mutlak dan lebih mudah diterjemahkan ke
satuan fisik: pada rentang normalisasi 100 °C, MAE 0,001686 setara **0,169 °C**.

Ketiga metrik dihitung **hanya pada piksel yang lolos mask**, dengan penyebut jumlah
piksel sah. Tanpa aturan ini, satu patch berawan dapat menggeser rata-rata seluruh
evaluasi.

### 2.7.2 Uji Berpasangan

Membandingkan rata-rata saja tidak cukup: sebuah model dapat menang besar di sedikit
patch dan kalah di banyak patch. Uji **Wilcoxon signed-rank** membandingkan pasangan
nilai dari patch yang sama tanpa mengasumsikan normalitas. Ukuran efek dilaporkan
sebagai **rank-biserial correlation** (r_rb), yang berkisar −1 sampai +1: nilai +1
berarti model menang di seluruh patch.

Perlu dinyatakan bahwa patch tidak sepenuhnya independen — patch dari tanggal yang
sama berbagi kondisi atmosfer dan tutupan lahan. Nilai p karena itu cenderung terlalu
optimistis, dan interpretasi dibatasi pada level patch (§4.9.6).

### 2.7.3 Mengapa Baseline Interpolasi Wajib Ada

Tanpa baseline, angka PSNR tidak dapat ditafsirkan: nilai 55 dB bisa berarti "sangat
baik" atau "data memang mudah" tergantung karakter data. Baseline nearest, bilinear,
dan bicubic memberi tiga titik acuan dengan biaya komputasi nol, sehingga keunggulan
model dapat diukur sebagai selisih, bukan sebagai angka absolut. Karena data termal
tropis didominasi area homogen, PSNR absolut mudah menyesatkan; analisis tekstur
(§4.5) ditambahkan untuk memeriksa hal ini.

## 2.8 Penelitian Terkait: Keluarga Pendekatan Peningkatan Resolusi Termal

Literatur yang relevan tidak tersusun sebagai satu garis kemajuan, melainkan sebagai
**delapan keluarga pendekatan** dengan syarat data dan keterbatasan yang berbeda.
Tabel 2.1 memetakannya, karena pilihan pendekatan menentukan apa yang boleh
diklaim pada Bab IV.

**Tabel 2.1** Keluarga pendekatan peningkatan resolusi citra termal dan keterbatasannya

| Keluarga | Wakil | Prinsip | Syarat data | Keterbatasan untuk kasus ini |
|---|---|---|---|---|
| Interpolasi klasik | nearest, bilinear, bicubic | bobot tetap, tanpa belajar | satu citra | tidak menambah struktur; dipakai sebagai **baseline**, bukan solusi |
| *Downscaling* statistik | [11], [13] | hubungan LST dengan indeks vegetasi/tutupan lahan | LST + indeks pendamping | asumsi hubungan stabil di luar wilayah latih; menambah ketidakpastian emisivitas [19] |
| Fusi dua sensor | [15] | Sentinel-2 (tajam) + Landsat (termal) | dua sensor pada waktu hampir sama | memerlukan ketersediaan simultan; diurnal tropis sering berawan |
| *Hypersharpening* | [12] | band reflektif OLI menajamkan TIRS | OLI + TIRS satu scene | memerlukan band reflektif; tidak menguji kemampuan termal berdiri sendiri |
| SR termal multi-citra | [6] | beberapa observasi saling melengkapi | citra sejajar geometris & temporal | sulit dipenuhi pada satelit tropis |
| SR termal *single-image* (kamera) | [5], [7] | satu citra termal, jaringan konvolusi | satu citra | dibangun pada citra kamera tangan: cakupan sempit, tanpa atmosfer, kontras tinggi |
| Generatif / difusi | [14] | prior generatif lintas skala | citra termal + referensi | berisiko menghasilkan detail yang tidak ada — berbahaya bila keluarannya berupa nilai suhu |
| **Penelitian ini** | — | SR *single-image* pada **satu band termal satelit** | satu band `ST_B10` | degradasi sintetik; resolusi native sensor tetap ±100 m |

Dua hal yang perlu dibaca dari tabel tersebut.

**Pertama, pendekatan yang paling akurat secara visual belum tentu yang paling sah
untuk data suhu.** Pendekatan generatif [14] dan berbasis persepsi dapat menghasilkan
tekstur yang meyakinkan tetapi tidak terverifikasi secara radiometrik; untuk keperluan
pemetaan panas, piksel yang "terlihat tajam" tetapi salah nilainya lebih berbahaya
daripada piksel yang jujur tetap kabur. Karena itu penelitian ini memilih metrik
kedekatan piksel (PSNR, SSIM, MAE), bukan metrik persepsi (§2.3.7).

**Kedua, keluarga yang paling banyak dipakai di Indonesia adalah *downscaling*
statistik dan fusi sensor** — keduanya memerlukan data pendamping yang tidak selalu
tersedia. Kajian LST di Indonesia yang paling relevan justru bekerja pada **resolusi
asli** data: estimasi LST Lamongan [18], pola suhu Surabaya [21], pengaruh tutupan
lahan Jakarta [17], variasi suhu Jawa Timur [16], dan variasi spasial Jawa bagian
selatan [20]. Emisivitas dari NDVI [19] serta keterkaitan multitemporal NDVI–LST [23]
melengkapi gambaran bahwa fokus komunitas adalah **penurunan dan pemetaan** LST,
bukan rekonstruksi resolusinya. Satu pengecualian penting adalah peningkatan resolusi
LST melalui fusi Sentinel-2 + Landsat [15], yang memang menaikkan ketajaman tetapi
mensyaratkan dua sensor tersedia berdekatan waktunya.

Dengan demikian celah yang disasar penelitian ini bersifat **operasional**: dapatkah
resolusi dinaikkan bila hanya **satu band termal** yang tersedia, tanpa sensor
pendamping, tanpa citra multi-waktu, dan tanpa prior generatif?

## 2.9 Posisi Penelitian: Celah dan Kebaruan

**Tabel 2.2** Perbandingan penelitian terkait dan posisi penelitian ini

| Penelitian | Data | Kanal | SR 4× | Baseline pembanding | Perlakuan piksel tidak sah | Uji berpasangan |
|---|---|---|---|---|---|---|
| SRCNN [1] | natural | RGB | ya | bicubic | tidak dilaporkan | tidak |
| ESPCN [4] | natural | RGB | ya | bicubic | tidak dilaporkan | tidak |
| EDSR [3] | natural | RGB | ya | bicubic | tidak dilaporkan | tidak |
| TherISuRNet [5] | termal kamera | 1 | ya | bicubic | tidak dilaporkan | tidak |
| Wagner dkk. [9] | Landsat 5 | reflektif | ya | — | tidak dilaporkan | tidak |
| Chang & Luo [10] | penginderaan jauh | multiband | ya | bicubic | tidak dilaporkan | tidak |
| Fusi Sentinel-2 + Landsat [15] | dua sensor | termal + optik | peningkatan resolusi | — | sebagian | tidak |
| Kajian LST Indonesia [16]–[21], [23] | Landsat / Sentinel-3 | termal | **tidak** | — | sebagian | tidak |
| **Penelitian ini** | **Landsat 8 `ST_B10`** | **1 (termal)** | **ya** | **nearest / bilinear / bicubic + ESPCN + VDSR + EDSR** | **ya — rentang fisik 250–345 K, patch ≥ 90 % valid** | **ya (Wilcoxon, r_rb, win-rate)** |

Tiga celah yang diisi penelitian ini:

1. **Domain.** SR 4× pada **satu band termal Landsat** untuk wilayah sampel Jawa
   belum dilaporkan pada literatur yang berhasil ditelusuri penulis. Literatur SR
   termal terdekat dibangun pada citra kamera tangan [5], [6], [7], dan literatur
   Indonesia bergerak pada pemetaan LST resolusi asli [16]–[21], [23] atau fusi dua
   sensor [15].
2. **Protokol yang sadar-keterbatasan data.** Dua hal yang jarang dilaporkan
   bersamaan: (i) pembagian data **spasial per provinsi**, karena satu lokasi muncul
   pada lima tanggal dengan tumpang tindih area sah 87–98 %; dan (ii) metrik yang
   **hanya menghitung piksel sah**, dengan ambang patch ≥ 90 %.
3. **Kejujuran evaluasi.** Seluruh patch uji dihitung (bukan subset), kasus
   **terburuk–median–terbaik** dilaporkan, dan selisih antar-model diuji berpasangan
   dengan ukuran efek — bukan hanya rata-rata dan contoh terbaik.

Perlu dinyatakan terbuka bahwa **protokol masking penelitian ini bukan yang paling
kuat di antara keluarga di atas**: karena dataset yang dipakai tidak menyertakan band
`QA_PIXEL`, mask dibangun dari rentang suhu fisik 250–345 K, bukan dari deteksi awan
produk USGS. Konsekuensinya, klaim "bebas awan" tidak dibuat (§3.4.2), dan penelitian
ini **tidak** menjadikan masking berbasis bit kualitas sebagai kontribusinya.

Kebaruan yang diklaim karena itu bersifat **terapan dan metodologis**, bukan penemuan
arsitektur baru. Model usulan adalah kombinasi yang sadar risiko dari gagasan yang
sudah mapan — *residual learning* [2], [3], sub-piksel konvolusi [4], dan koreksi
terbatas di atas basis bicubic (§3.5.1) — diuji dengan protokol yang dapat
direproduksi dan angka yang dapat ditelusuri ke berkas metrik.

## 2.10 Kerangka Pemikiran

Alur penalaran penelitian ini menghubungkan masalah praktis pada §2.1 sampai pilihan
protokol evaluasi pada §2.7, lalu menutup dengan posisi penelitian pada §2.9:

| Tahap | Pertanyaan | Landasan teori | Terjawab di |
|---|---|---|---|
| Masalah | Mengapa detail LST penting tetapi tidak tersedia? | §2.1 — resolusi termal ±100 m, *mixed pixel*, geometri orbit | §1.1, §3.3.3 |
| Pendekatan | Bagaimana merekonstruksi detail secara sah? | §2.2 — SR *ill-posed*, prior dipelajari dari data | §3.4, §3.5 |
| Alat | Arsitektur apa yang sesuai dengan keterbatasan VRAM? | §2.3 — residual, sub-piksel, tanpa *batch-norm* | §3.5 |
| Konteks | Apa yang sudah dilakukan pada domain serupa? | §2.4–§2.5 — SR termal, *downscaling* LST | §2.8 |
| Kualitas data | Bagaimana memperlakukan piksel tidak sah? | §2.6 — mask rentang fisik, *masked loss* | §3.4.2 |
| Penilaian | Bagaimana mengukur tanpa menipu diri? | §2.7 — PSNR/SSIM/MAE bermask, Wilcoxon | §3.8, §4.4 |
| Kebaruan | Di mana posisi penelitian ini? | §2.9 — celah dan kontribusi | §2.9, §5.1 |

Satu hal yang sengaja **tidak** dimasukkan ke kerangka ini: pemanfaatan ERA5-Land
sebagai kanal masukan. Datanya tersedia pada dataset, tetapi resolusinya ±11 km
berbanding target 30 m, sehingga kontribusinya tidak dapat dipisahkan dari efek
resolusi (DEC-028). Pilihan ini dinyatakan di §3.3.2 dan menjadi usulan pengembangan
pada §5.3, bukan bagian dari klaim hasil.

---

# BAB III — METODOLOGI PENELITIAN

## 3.1 Jenis dan Pendekatan Penelitian

Penelitian ini adalah **penelitian eksperimental kuantitatif** dengan pendekatan
*design science*: sebuah artefak perangkat lunak (arsitektur jaringan dan rantai
praproses) dirancang, diimplementasikan, lalu diukur kinerjanya secara objektif
terhadap pembanding yang terkontrol. Setiap klaim kuantitatif pada Bab IV harus
dapat ditelusuri ke berkas metrik yang tersimpan, bukan ke pengamatan visual.

Tiga prinsip kerja dipegang sepanjang penelitian:

1. **Satu protokol untuk semua model.** Dataset, split, degradasi, seed, dan definisi
   metrik dibuat identik; pengecualian apa pun dinyatakan terbuka.
2. **Metrik hanya pada piksel sah.** Piksel dengan suhu tidak wajar tidak pernah
   dinilai, sehingga angka tidak dapat dinaikkan oleh piksel yang secara fisik salah.
3. **Laporkan seluruh populasi.** Seluruh patch uji dihitung, termasuk kasus terburuk;
   tidak ada pemilihan contoh yang menguntungkan.

## 3.2 Lokasi dan Waktu Penelitian

Penelitian dilaksanakan secara mandiri (tanpa mitra institusi) menggunakan data
satelit terbuka. Komputasi dilakukan pada satu GPU NVIDIA RTX 2060 12 GB. Rentang
waktu pelaksanaan **[BULAN TAHUN] – [BULAN TAHUN]**; tanggal akuisisi citra yang
dianalisis adalah 2020–2025 (lima tanggal musim kemarau per area).

## 3.3 Data Penelitian

### 3.3.1 Citra Termal Landsat 8

Data utama adalah **band termal ST_B10** dari produk **Landsat 8 Collection 2
Level-2** (`LANDSAT/LC08/C02/T1_L2`) yang diakses melalui Google Earth Engine.
Landsat 8 dipakai karena mengikuti dataset bersama yang disediakan pembimbing,
sehingga hasil dapat dibandingkan dengan penelitian lain pada sumber data yang sama.

**Tabel 3.1** Karakteristik data Landsat 8 yang dipakai

| Karakteristik | Nilai |
|---|---|
| Sensor | Operational Land Imager / Thermal Infrared Sensor (OLI/TIRS) |
| Band | ST_B10 (termal, 10,6–11,2 µm) |
| Resolusi radiometrik asli | ±100 m |
| Grid produk Level-2 | 30 m (hasil *resampling* USGS) |
| Skala DN → Kelvin | `K = DN × 0,00341802 + 149,0` |
| Konversi ke Celsius | `°C = K − 273,15` |
| Rentang tahun | 2020–2025, musim kemarau (Juli–September) |

Perlu ditegaskan sejak awal: **resolusi asli band termal adalah ±100 m**, sedangkan
produk Level-2 menempatkannya pada grid 30 m. Penelitian ini menurunkan skala dari
grid 30 m ke 7,5 m (faktor 4) secara sintetik, bukan mengklaim peningkatan resolusi
fisik sensor. Keluaran berada pada grid 7,5 m, tetapi **informasi termal tidak
menjadi lebih halus daripada resolusi native TIRS ±100 m**. Seluruh klaim dirumuskan
sebagai *rekonstruksi detail spasial pada grid yang lebih halus*, bukan penemuan
informasi yang tidak terekam sensor.

### 3.3.2 ERA5-Land

ERA5-Land tersedia pada dataset (resolusi ±0,1°, setara ±11 km) tetapi **tidak
dipakai sebagai kanal masukan model**. Alasannya ketidaksesuaian skala: ERA5
beresolusi kilometer, sedangkan target rekonstruksi beresolusi meter, sehingga
kontribusinya sebagai konteks tidak dapat dipisahkan dari efek resolusi. Keputusan
ini dicatat di `docs/decision_log.md` (DEC-028) agar tidak menimbulkan ambiguitas di
bab hasil. ERA5 tetap dilaporkan karena tersedia pada dataset dan menjadi dasar
usulan pengembangan pada Bab V.

### 3.3.3 Wilayah Sampel dan Pembagian Data

Wilayah kajian bukan seluruh Pulau Jawa, melainkan **tiga kelompok kabupaten/kota**
yang ditetapkan pembimbing melalui berkas `Study Area.gpkg` (sumber: batas
administrasi BIG):

**Tabel 3.2** Wilayah sampel dan pembagian data

| Split | Provinsi | Kabupaten/kota | Jumlah patch | Fungsi |
|---|---|---|---|---|
| Latih | Jawa Barat | Bekasi, Karawang, Kota Bekasi | 1.232 | melatih bobot model |
| Validasi | Jawa Tengah | Demak, Jepara, Kota Semarang | 324 | memilih checkpoint |
| Uji | Jawa Timur | Gresik, Surabaya, Mojokerto, Sidoarjo | 904 | angka yang dilaporkan |

Pembagian data dilakukan **secara spasial per provinsi**, bukan acak per patch.
Alasannya: lokasi yang sama muncul pada lima tanggal berbeda, dengan tumpang tindih
area sah antar tanggal sebesar 87–98% (Jaccard). Pembagian acak akan menempatkan
piksel yang hampir identik pada himpunan latih dan uji, sehingga angka evaluasi
menjadi terlalu optimistis. Pembagian berdasarkan tahun juga tidak memungkinkan
karena rentang tahun antar area tidak seragam (Jawa Barat tidak memiliki data 2022).

**Cakupan area sah tidak merata.** Diukur terhadap kotak kabupaten sampel, cakupan
per tanggal adalah:

| Area | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|
| Jawa Barat | 86,8% | 95,3% | — | 99,2% | 99,5% | 99,0% |
| Jawa Tengah | — | 9,9% | 12,0% | 11,6% | 12,6% | 10,3% |
| Jawa Timur | — | 43,6% | 86,9% | 32,4% | 27,6% | 30,9% |

Penyebabnya bukan tutupan awan, melainkan geometri orbit: satu tanggal akuisisi hanya
melintasi satu jalur satelit (*path/row*), sehingga sebagian wilayah sampel tidak
terekam pada tanggal tersebut (§2.1.4). Keterbatasan ini dinyatakan di §4.9.5 dan
menjadi dasar usulan ekspor ulang pada Bab V. Konsekuensi metodologis yang harus
dipegang: split **validasi** (Jawa Tengah) dibangun dari cakupan terkecil, sehingga
pemilihan checkpoint berdiri di atas dasar yang tipis; split **uji** (Jawa Timur)
memiliki cakupan lebih baik tetapi tidak merata antar tanggal.

### 3.3.4 Jumlah Data

**Tabel 3.3** Spesifikasi dataset patch

| Butir | Nilai |
|---|---|
| Scene diproses | 15 (3 area × 5 tanggal) |
| Patch latih | **1.232** |
| Patch validasi | **324** |
| Patch uji | **904** |
| Ukuran patch HR | 256 × 256 piksel (7,68 km × 7,68 km pada grid 30 m) |
| Ukuran patch LR | 64 × 64 piksel |
| Total pasangan | **2.460** |

Angka pada tabel ini dihasilkan oleh `backend/scripts/preprocess_ee_patches.py` dan
tercatat pada `dataset/processed/ee_patches_256/manifest.json`, sehingga dapat
diperiksa ulang per scene. Daftar ID patch per split disimpan di
`dataset/splits/ee_256_split.json` agar pembagian dapat direproduksi persis.

## 3.4 Praproses Data

### 3.4.1 Konversi DN ke Suhu Permukaan

Konversi DN ke Kelvin dilakukan pada tahap ekspor (Earth Engine), lalu dikonversi ke
Celsius di Python:

**T(K) = DN × 0,00341802 + 149,0** → **T(°C) = T(K) − 273,15**

Piksel dengan nilai tidak valid diubah menjadi `NaN`, bukan nol. Pilihan ini penting:
nol derajat akan terbaca sebagai suhu sah dan merusak statistik serta loss, sedangkan
`NaN` dapat dikenali dan dikecualikan secara eksplisit.

### 3.4.2 Masking Piksel Tidak Valid

Pada dataset ini **band QA_PIXEL tidak tersedia**, sehingga deteksi awan berbasis bit
produk USGS tidak dapat dijalankan. Mask valid dibangun dari kriteria fisik:

**valid = isfinite(LST) ∧ 250 K ≤ LST ≤ 345 K ∧ isfinite(NDVI)**

Ambang 250–345 K (−23 °C sampai 72 °C) dipilih untuk membuang artefak tepi mask dan
kesalahan radiometrik, bukan untuk mendeteksi awan. Konsekuensi yang harus dinyatakan:
**tahap ini bukan cloud masking**, dan klaim "piksel bebas awan" tidak dibuat. Sisa
awan tipis yang suhunya masih dalam rentang fisik dapat ikut ternilai.

Satu patch hanya diterima bila **≥90%** pikselnya valid. Ambang ini lebih ketat
daripada penelitian sejenis (80%) karena mask sekarang berbasis rentang suhu, bukan
deteksi awan; tanpa ambang yang ketat, patch dengan banyak piksel kosong akan lolos.

Kemampuan masking berbasis QA_PIXEL (bitmask 31: *fill*, *dilated cloud*, *cirrus*,
*cloud*, *cloud shadow*) tetap tersedia di kode
(`backend/src/data/cloud_masking.py`, 44 unit test) dan akan diaktifkan kembali bila
band tersebut tersedia pada ekspor berikutnya.

### 3.4.3 Pembentukan Pasangan HR–LR

Pasangan latih dibentuk secara **sintetik**: citra HR (256×256) diturunkan menjadi LR
(64×64) menggunakan **penskalaan bicubic dengan anti-aliasing**
(`skimage.transform.resize`, `order=3`, `anti_aliasing=True`). Sebelum penurunan
skala, piksel tidak valid diisi dengan rata-rata piksel valid patch tersebut agar
nilai `NaN` tidak menyebar ke piksel sah oleh kernel bicubic. Nilai isian ini tidak
pernah dinilai karena loss dan metrik memakai mask.

Protokol ini dipilih karena (a) dapat diulang — kernel degradasi diketahui persis; dan
(b) sesuai dengan pembanding — baseline bicubic memakai kernel yang sama untuk
menaikkan skala, sehingga perbandingan bersifat *apples-to-apples*.

### 3.4.4 Ekstraksi Patch

Grid dipad lebih dulu ke kelipatan 256 (mode `constant`, nilai `NaN`) karena dimensi
raster hasil ekspor tidak habis dibagi 256. Patch kemudian diambil dengan langkah
**128 piksel** (tumpang tindih 50%), lalu disaring oleh aturan fraksi piksel valid
≥90%. Tumpang tindih dipakai karena cakupan area sah tidak merata; tanpa tumpang
tindih, patch di dekat tepi area sah akan hilang meski sebagian besar isinya valid.

Setiap patch menyimpan empat berkas: `hr`, `lr`, `mask` (biner 1 = sah), dan `ndvi`
(band pendamping, **tidak** dipakai sebagai kanal masukan — lihat §3.4.6).

### 3.4.5 Normalisasi

Nilai suhu dinormalisasi ke rentang [0, 1]:

**x′ = (T(°C) − (−10)) / (90 − (−10))**

Rentang latih dan evaluasi **identik** (−10 °C sampai 90 °C, lebar 100 °C). Dengan
normalisasi ini `data_range = 1,0`, sehingga PSNR dapat dibandingkan langsung antar
model. Suhu Celsius dikembalikan saat pelaporan (°C) agar mudah dibaca.

### 3.4.6 NDVI sebagai Band Pendamping, Bukan Kanal Masukan

Dataset menyertakan band NDVI, tetapi **tidak dipakai sebagai kanal masukan model**.
Dua alasan:

1. **Nilainya belum sah.** Terdapat piksel NDVI di luar rentang fisik [−1, 1], hingga
   ±5.800. Penyebabnya NDVI dihitung langsung dari `(nir−red)/(nir+red)` tanpa *clip*,
   sementara nilai reflectance hasil skala (×0,0000275 − 0,2) dapat negatif sehingga
   pembaginya mendekati nol. Perbaikan memerlukan band mentah SR_B4 dan SR_B5 yang
   tidak ikut diekspor.
2. **Kebocoran resolusi.** NDVI beresolusi 30 m identik dengan target rekonstruksi.
   Memberi NDVI 30 m sebagai masukan akan membocorkan informasi yang justru menjadi
   tugas model pelajari, sehingga kenaikan PSNR tidak lagi mencerminkan kemampuan
   model.

NDVI disimpan agar dapat dipakai pada eksperimen ablasi setelah ekspor ulang
menyertakan band mentah.

## 3.5 Perancangan Model ResidualThermalSR

### 3.5.1 Gagasan Dasar: Belajar Koreksi, Bukan Mengganti

Model tidak memprediksi citra HR dari nol. Keluarannya adalah **basis bicubic
ditambah koreksi terbatas yang dipelajari**:

**H(x) = clamp( Bicubic↑(y) + α · tanh(F(y)) , 0, 1 )**, dengan **α = 0,06**

dengan F(y) keluaran jaringan residual sebelum pembatasan, α faktor skala koreksi, dan
`clamp` menjaga keluaran tetap di rentang normalisasi [0, 1]. Persamaan ini adalah
bentuk yang benar-benar diimplementasikan
(`backend/src/models/residual_thermal_sr.py:120–138`), bukan sekadar penjumlahan
residual biasa.

Tiga konsekuensi yang perlu dinyatakan:

1. **Kepala residual diinisialisasi nol** (bobot dan bias `residual_head` di-set 0),
   sehingga pada awal pelatihan F(y) = 0 dan H(x) identik dengan bicubic. Pelatihan
   karena itu hanya mengajarkan koreksi yang benar-benar menurunkan galat, bukan
   membangun ulang citra.
2. **Koreksi dibatasi `α · tanh(·)`**, sehingga nilai yang dapat ditambahkan model
   paling besar **±0,06** pada skala normalisasi 100 °C, yaitu **±6 °C** per piksel.
   Batas ini mencegah model menghasilkan lonjakan suhu yang tidak fisik — penting pada
   data termal, karena kesalahan yang menghasilkan "titik panas" palsu lebih berbahaya
   daripada galat yang kecil tetapi merata.
3. **Model karena itu tidak dapat memperbaiki kesalahan besar**, dan keunggulan
   nominalnya memang kecil. Keunggulan yang sangat besar justru mencurigakan: pada
   arsitektur ini hal itu hanya mungkin terjadi bila batas α dinaikkan.

Pembatasan inilah yang menjelaskan hasil Bab IV: model **tidak pernah memperburuk**
hasil interpolasi pada 904 patch uji (§4.4), karena ruang koreksi yang tersedia
memang sempit dan terbatas di sekitar solusi bicubic.

### 3.5.2 Arsitektur

**Gambar 3.1** Arsitektur ResidualThermalSR

![Gambar 3.1 Arsitektur](gambar/gambar_3_1_arsitektur.png)

Alur jaringan (bersesuaian dengan `backend/src/models/residual_thermal_sr.py:75–138`):

1. **Kepala:** `Conv2d(1 → 64, 3×3, padding=1)`, inisialisasi He/Kaiming, bias nol.
2. **Delapan residual block:** masing-masing `Conv3×3 → ReLU → Conv3×3`, lalu
   `ReLU(out + identity)` — koneksi pintas menambahkan masukan blok ke keluarannya
   (persamaan (2.3) pada §2.3.2).
3. **Lapisan rekonstruksi:** `Conv2d(64 → 64·4² = 1024, 3×3, padding=1)`.
4. **`PixelShuffle(4)`:** menyusun ulang 1024 kanal @64×64 menjadi **64 kanal @256×256**.
   Pembesaran terjadi di ruang fitur, bukan di ruang piksel (mekanisme ESPCN [4]).
5. **Kepala residual:** `Conv2d(64 → 1, 3×3, padding=1)` dengan bobot **dan bias
   diinisialisasi nol**, menghasilkan satu kanal koreksi pada 256×256.
6. **Pembatasan dan penjumlahan:** `out = clamp(Bicubic↑(y) + 0,06 · tanh(correction), 0, 1)`.

Perlu dicatat bahwa `PixelShuffle` **tidak** langsung menghasilkan citra satu kanal;
ia menghasilkan 64 kanal fitur beresolusi tinggi, dan kepala residual-lah yang
memadatkannya menjadi satu kanal suhu. Penulisan ini penting karena deskripsi populer
ESPCN sering menyederhanakan langkah tersebut.

Jumlah parameter **1.182.913**, terverifikasi dari jumlah bobot model
(head 640 + 8 blok × 73.856 + rekonstruksi 590.848 + kepala residual 577), praktis sama
dengan EDSR (1.191.568), sehingga perbandingan terhadap EDSR mencerminkan perbedaan
strategi, bukan kapasitas.

### 3.5.3 Mengapa Residual dan Mengapa Dibatasi

Kedalaman delapan blok dipilih karena tiga pertimbangan: (i) kapasitas cukup untuk
data berukuran sedang (1.232 patch latih); (ii) biaya memori rendah sehingga dapat
dilatih pada GPU kelas menengah (puncak 0,94 GB); dan (iii) waktu pelatihan singkat
(8 menit) sehingga pengulangan eksperimen memungkinkan. Model yang lebih dalam
(EDSR 16 blok, VDSR 20 lapisan) diuji sebagai pembanding dan hasilnya dilaporkan apa
adanya.

## 3.6 Prosedur Pelatihan

**Tabel 3.4** Hyperparameter pelatihan

| Parameter | Nilai | Catatan |
|---|---|---|
| Loss | **L1 (MAE)** | dihitung hanya pada piksel valid |
| Optimizer | **AdamW** | weight decay terpisah dari gradien |
| Weight decay | 1×10⁻⁴ | nilai tidak disebut pembimbing; default lazim literatur SR |
| Learning rate awal | **5×10⁻⁴** | arahan pembimbing |
| Batch size | 8 | patch 256² lebih berat daripada 96² |
| Epoch maksimum | 50 | berhenti pada epoch 30 (*early stopping*) |
| Scheduler | ReduceLROnPlateau | factor 0,5; patience 5; min_lr 1×10⁻⁷ |
| Early stopping | patience 10 | min_delta 1×10⁻⁴ |
| Seed | 42 | |
| Mixed precision | tidak dipakai | jalur validasi AMP menghasilkan val_loss 0 pada uji coba |

Resep ini mengikuti arahan pembimbing agar seluruh mahasiswa memakai prosedur yang
sama, sehingga perbandingan CNN (penelitian ini) dengan model berbasis attention
dapat dilakukan secara adil. Keputusan dicatat sebagai DEC-026.

Loss L1 diimplementasikan menghormati mask: `Σ|pred − target|·mask / Σmask`, dengan
`target` di-`nan_to_num` agar piksel tidak valid tidak menghasilkan loss `NaN`.
Alasan memilih L1 dibanding MSE: L1 tidak mengkuadratkan galat sehingga tepi objek
tidak "dihaluskan" seperti pada MSE, dan L1 adalah loss standar pada literatur SR
(EDSR [3], RCAN [24], SRGAN [26]). Konsekuensi yang diakui: PSNR secara matematis dioptimalkan oleh
MSE, sehingga L1 secara teori dapat memberi PSNR sedikit lebih rendah. Pada data ini
hal itu **tidak terjadi** (§4.11 butir 5).

**Perlakuan khusus model pembanding.** Seluruh model pembanding memakai resep yang
sama kecuali dua hal: learning rate 1×10⁻⁴ dan *gradient clipping* 1,0. Penyesuaian
ini dilakukan setelah uji empiris: pada 5×10⁻⁴ tanpa clipping, EDSR divergen sejak
epoch pertama (PSNR 18,7 dB) dan penurunan learning rate ke 1×10⁻⁴ tidak
memperbaikinya, sedangkan clipping langsung menstabilkan pelatihan. Pengecualian ini
dicatat terbuka karena memengaruhi kesetaraan perlakuan.

## 3.7 Model Pembanding dan Baseline

Empat kelompok pembanding diuji pada dataset, split, dan metrik yang sama:

1. **Baseline interpolasi:** nearest, bilinear, dan bicubic 4×, memakai
   `torch.nn.functional.interpolate`. Biaya komputasi nol dan tidak memerlukan
   pelatihan; fungsinya memberi titik acuan mutlak.
2. **ESPCN** [4] — 47.824 parameter, konvolusi pada resolusi LR, `PixelShuffle` di
   akhir. Mewakili model paling ringan.
3. **VDSR** [2] — 665.921 parameter, 20 lapisan, memperbesar di awal sehingga
   konvolusi berjalan pada resolusi HR. Mewakili model residual dalam.
4. **EDSR** [3] — 1.191.568 parameter, 16 blok tanpa batch-norm. Mewakili model
   residual dalam berkapasitas tinggi.

Baseline interpolasi dihitung pada split uji yang sama dengan normalisasi dan mask
yang sama, sehingga selisih PSNR dapat dibaca langsung sebagai manfaat model.

## 3.8 Metrik Evaluasi dan Uji Statistik

### 3.8.1 Metrik

**Tabel 3.5** Metrik dan maknanya

| Metrik | Rumus / definisi | Makna praktis |
|---|---|---|
| PSNR | `10·log₁₀(1/MSE)` pada data [0,1] | seberapa kecil galat kuadratik; naik 1 dB ≈ galat turun ±11% |
| SSIM | kemiripan luminansi–kontras–struktur | kemiripan struktural (0–1) |
| MAE | rata-rata |selisih| | mudah diterjemahkan ke °C |
| r_rb | korelasi rank-biserial | ukuran efek uji berpasangan; +1 = menang di semua patch |

Semua metrik dihitung pada piksel yang lolos mask, dengan `data_range = 1,0`.
MAE dikonversi ke Celsius dengan mengalikan lebar rentang normalisasi (100 °C).

### 3.8.2 Uji Berpasangan

Setiap patch dibandingkan secara berpasangan memakai uji **Wilcoxon signed-rank**
(dua sisi, `zero_method="wilcox"`). Selain nilai p, dilaporkan: selisih rata-rata,
selisih median, tingkat kemenangan, persentil 1 dan 99, serta nilai terburuk. Nilai p
pada n = 904 akan sangat kecil untuk hampir semua perbedaan, sehingga **ukuran efek
dan arah kemenangan** menjadi pembeda yang lebih informatif.

### 3.8.3 Aturan Anti-Cherry-Pick

Tiga aturan dipegang: (i) seluruh patch uji dihitung, tidak ada subset; (ii) gambar
kualitatif dipilih berdasarkan **besar keuntungan** (terkecil, median, terbesar),
bukan berdasarkan hasil terbaik; dan (iii) model yang kalah dilaporkan di tabel, tidak
dihapus. Aturan ini menyebabkan VDSR dan ESPCN tetap tampil meski berada di bawah
baseline.

## 3.9 Alur Penelitian

**Gambar 3.2** Alur pipeline penelitian (10 tahap, sesuai urutan pada teks berikut)

![Gambar 3.2 Pipeline](gambar/gambar_3_2_pipeline.png)

Alur penelitian berjalan dalam sepuluh tahap yang sama dengan penomoran pada
Gambar 3.2: (1) unduh dataset bersama → (2) audit kualitas (cakupan area, keabsahan
NDVI, satuan suhu) → (3) konversi DN→°C dan masking berbasis rentang fisik →
(4) pad grid dan ekstraksi patch 256 dengan stride 128 → (5) pembentukan LR dengan
degradasi bicubic 4× → (6) split spasial per provinsi → (7) pelatihan empat
arsitektur (satu model usulan dan tiga pembanding) → (8) evaluasi bermask terhadap
tiga baseline interpolasi (nearest, bilinear, bicubic) dan tiga model pembanding →
(9) uji berpasangan Wilcoxon dan analisis tekstur → (10) penyajian pada purwarupa
beserta penyimpanan artefak angka.

Setiap kotak pada Gambar 3.2 mencantumkan berkas atau artefak yang menjadi
sumbernya, sehingga alur pada gambar dapat ditelusuri langsung ke kode. Diagram
dihasilkan oleh `backend/scripts/make_pipeline_diagram.py`, dan angka yang tercetak
di dalamnya (jumlah patch, PSNR) dibaca dari `dataset/splits/ee_256_split.json` serta
`results/exp_004/analisis_bab4.json` — bukan ditulis manual.

## 3.10 Reproduksibilitas dan Lingkungan Komputasi

| Butir | Nilai |
|---|---|
| Perangkat | NVIDIA RTX 2060, 12 GB VRAM |
| Python / PyTorch | venv proyek, CUDA |
| Seed | 42 (Python, NumPy, PyTorch) |
| Konfigurasi | `configs/exp_004.yaml` (utama), `configs/cmp_ee4c_*.yaml` (pembanding) |
| Skrip praproses | `backend/scripts/preprocess_ee_patches.py` |
| Skrip pelatihan | `backend/scripts/train_exp_001.py`, `train_comparison_models.py` |
| Skrip evaluasi | `backend/scripts/evaluate_ee_patches.py` |
| Skrip analisis | `backend/scripts/analisis_ee_bab4.py` |
| Artefak angka | `results/exp_004/analisis_bab4.json` (+ `_perpatch.npz`) |

Seluruh rantai dapat dijalankan ulang dari dataset mentah sampai angka Bab IV dalam
waktu kurang dari satu jam pada perangkat di atas.

**Ketersediaan kode.** Kode penelitian, konfigurasi, unit test, naskah ini, serta tabel
pemetaan persamaan matematis ke fungsi kode (dengan rujukan `path:baris`) tersedia pada
repository privat **https://github.com/Bilgnc/TA-ThermalSR** yang aksesnya dibagikan
kepada pembimbing sebagai *collaborator*. Dataset mentah, checkpoint, dan berkas bobot
tidak disertakan karena ukurannya; semuanya dapat dibangun ulang dengan perintah pada
§3.10 dan `README.md` repository tersebut.

## 3.11 Keterbatasan Metodologi

1. **Degradasi sintetik**, bukan degradasi sensor. Keunggulan model kemungkinan lebih
   besar pada degradasi nyata, tetapi hal itu belum diuji.
2. **Mask berbasis suhu, bukan deteksi awan.** Klaim bebas awan tidak dibuat.
3. **Cakupan tidak merata** (Jawa Tengah 10–13%), sehingga split validasi lemah.
4. **Satu seed**, sehingga selisih di bawah ±0,5 dB belum layak disebut signifikan
   antar resep.
5. **Perlakuan pembanding tidak sepenuhnya setara** (learning rate dan grad-clip
   berbeda; VDSR berhenti pada 17 epoch).
6. **Satu musim per tahun** (Juli–September), sehingga variasi musim hujan tidak
   terwakili.

---

# BAB IV — HASIL DAN PEMBAHASAN

> Seluruh angka pada bab ini dihasilkan oleh `backend/scripts/analisis_ee_bab4.py`
> dan `backend/scripts/evaluate_ee_patches.py`; berkasnya
> `results/exp_004/analisis_bab4.json` (+ `_perpatch.npz`) dan
> `results/exp_004/eval_*.json`. Tidak ada angka yang ditulis manual.

## 4.1 Lingkungan Eksperimen dan Biaya Komputasi

Seluruh pelatihan dan evaluasi dijalankan pada satu GPU NVIDIA RTX 2060 (12 GB VRAM)
dengan PyTorch. Dataset terdiri atas 15 scene (3 area × 5 tanggal) yang dipotong
menjadi **1.232 patch latih, 324 patch validasi, dan 904 patch uji**. Satu patch
berisi citra LR 64×64 dan HR 256×256 piksel, sehingga faktor perbesaran yang diuji
adalah 4×.

**Tabel 4.1** Lingkungan dan biaya komputasi

| Butir | Nilai |
|---|---|
| Perangkat | NVIDIA RTX 2060, 12 GB VRAM |
| Patch latih / validasi / uji | 1.232 / 324 / 904 |
| Ukuran patch HR → LR | 256×256 → 64×64 piksel (faktor 4) |
| Checkpoint terbaik | epoch 19 (val_loss L1 = 0,002341) |
| Parameter model | 1.182.913 |
| Waktu pelatihan model utama | 8,0 menit (30 epoch) |
| Waktu pelatihan EDSR | 8,2 menit (50 epoch) |
| Waktu pelatihan ESPCN | 1,9 menit (50 epoch) |
| Waktu pelatihan VDSR | 19,9 menit (17 epoch, *early stop*) |
| Puncak VRAM saat pelatihan | 0,94 GB dari 12 GB |
| Kecepatan inferensi model utama | 2,20 ms/patch (batch 16) |

Resep pelatihan mengikuti arahan pembimbing dan dipakai sama untuk seluruh model:
loss **L1**, optimizer **AdamW** (weight decay 1×10⁻⁴), learning rate awal **5×10⁻⁴**,
batch 8, seed 42, dengan *ReduceLROnPlateau* (factor 0,5; patience 5) dan
*early stopping* (patience 10). Model utama berhenti pada epoch 30 karena 10 epoch
tanpa perbaikan, dengan bobot terbaik dari epoch 19.

Model pembanding dilatih dengan learning rate 1×10⁻⁴ dan *gradient clipping* 1,0.
Alasannya empiris dan dilaporkan terbuka: pada 5×10⁻⁴ tanpa clipping, EDSR **runtuh
sejak epoch pertama** (PSNR 18,7 dB; keluaran nyaris seragam), dan penurunan learning
rate ke 1×10⁻⁴ tidak memperbaikinya. Setelah *gradient clipping* ditambahkan, EDSR
stabil dan konvergen normal. Model utama tidak memerlukan penyesuaian itu.

## 4.2 Kurva Pelatihan

**Gambar 4.1** Kurva loss pelatihan dan validasi model utama

![Gambar 4.1 Kurva pelatihan](gambar/gambar_4_1_kurva_latih_ee.png)

Kurva validasi mengikuti kurva latih tanpa celah lebar, sehingga tidak ada indikasi
*overfitting* berat. Loss turun tajam pada lima epoch pertama (L1 validasi
0,002838 → 0,002368), lalu melandai. Nilai terendah 0,002341 tercapai pada epoch 19;
setelah itu loss bergerak datar di kisaran 0,002344–0,002346 sampai pelatihan
dihentikan pada epoch 30.

Pelandai yang sangat dini ini konsisten dengan karakter data termal yang didominasi
area homogen: ruang perbaikan yang tersedia memang kecil karena baseline-nya sudah
kuat (§4.9.1). Perbandingan dengan resep sebelumnya menunjukkan hal yang sama dari sisi
biaya: dengan loss gabungan dan learning rate 1×10⁻⁴, model memerlukan 43 epoch dan
34 menit untuk mencapai val_loss setara, sedangkan resep sekarang mencapai titik
terbaiknya pada epoch 19 dan 8 menit.

## 4.3 Perbandingan Kuantitatif pada Seluruh Patch Uji

**Tabel 4.2** Perbandingan kuantitatif seluruh metode pada 904 patch uji

| Metode | Parameter | PSNR (dB) | Median PSNR | SSIM | MAE (°C) | Δ vs bicubic |
|---|---|---|---|---|---|---|
| Nearest | — | 51,73 | 45,86 | 0,9783 | 0,288 | −2,34 |
| Bilinear | — | 52,67 | 46,99 | 0,9836 | 0,261 | −1,40 |
| Bicubic | — | 54,07 | 48,75 | 0,9871 | 0,212 | 0,00 |
| ESPCN | 47.824 | 52,89 | 49,22 | 0,9874 | 0,215 | −1,17 |
| VDSR | 665.921 | 54,04 | 48,74 | 0,9871 | 0,212 | −0,02 |
| EDSR | 1.191.568 | 54,29 | 50,25 | 0,9895 | 0,183 | +0,22 |
| **ResidualThermalSR** | 1.182.913 | **55,58** | **50,61** | **0,9904** | **0,169** | **+1,51** |

> *Catatan:* selisih dihitung dari nilai penuh, bukan dari angka yang telah
> dibulatkan, sehingga penjumlahan angka yang ditampilkan dapat berbeda ±0,01 dB.

Empat hal yang perlu dibaca bersama dari Tabel 4.2:

1. **Urutan metode:** Nearest < Bilinear < ESPCN < VDSR ≈ Bicubic < EDSR <
   ResidualThermalSR. Urutan ini **tidak** sepenuhnya mengikuti literatur SR, dan
   penyebabnya dibahas di §4.9.3 — ini temuan, bukan kekeliruan.
2. **Dua model gagal mengalahkan interpolasi.** ESPCN (52,89 dB) dan VDSR (54,04 dB)
   berada di bawah atau setara bicubic. Keduanya tetap dilaporkan karena menghapus
   hasil yang tidak menguntungkan akan membuat tabel tidak dapat dipercaya.
3. **Penurunan galat nyata meski selisih dB kecil.** MAE turun dari 0,212 °C menjadi
   0,169 °C, yaitu **20,6%**. Pada skala suhu 100 °C, itu berarti sekitar 0,044 °C
   lebih dekat ke nilai acuan per piksel. RMSE setara turun dari 0,198 °C ke 0,166 °C.
4. **Sebaran model tidak lebih sempit.** Simpangan baku PSNR model 10,35 dB
   berbanding 10,34 dB pada bicubic — praktis sama. Model di sini **tidak** lebih
   jarang jatuh pada patch yang sangat buruk; keunggulannya murni berupa pergeseran
   rata-rata.

Bicubic sebagai baseline mencapai 54,07 dB. Nilai setinggi itu wajar pada data ini
karena banyak patch bertekstur rendah dan LR memang dibentuk *oleh* bicubic; tanpa
pembacaan per kelompok tekstur (§4.5), angka tersebut mudah disalahartikan sebagai
"SR sudah hampir sempurna".

**Gambar 4.2** Perbandingan kualitatif: input LR, bicubic, SR model, dan peta galat

![Gambar 4.2 Perbandingan visual](gambar/gambar_4_2_perbandingan_ee.png)

Gambar 4.2 menampilkan tiga patch dari split uji yang dipilih **berdasarkan besar
keuntungan**, bukan berdasarkan hasil terbaik: keuntungan terkecil (+0,24 dB), median
(+1,42 dB), dan terbesar (+3,67 dB). Pemilihan ini disengaja agar pembaca melihat
kasus terburuk, bukan hanya kasus yang menguntungkan.

## 4.4 Uji Berpasangan

Rata-rata saja tidak cukup: model bisa menang besar di sedikit patch dan kalah di
banyak patch. Karena itu setiap patch dibandingkan secara berpasangan dengan Wilcoxon
*signed-rank* pada 904 pasangan.

**Tabel 4.3** Hasil uji berpasangan Wilcoxon antar-metode

| Pasangan | Δ rata-rata (dB) | Δ median (dB) | Menang | p (Wilcoxon) | r_rb |
|---|---|---|---|---|---|
| ResidualThermalSR − Bicubic | **+1,51** | +1,42 | **100,00%** | 1,5×10⁻¹⁴⁹ | ≈1,000 |
| ResidualThermalSR − VDSR | +1,54 | +1,47 | 100,00% | 1,5×10⁻¹⁴⁹ | ≈1,000 |
| ResidualThermalSR − EDSR | +1,29 | +0,50 | 100,00% | 1,5×10⁻¹⁴⁹ | ≈1,000 |
| ResidualThermalSR − ESPCN | +2,69 | +1,61 | 100,00% | 1,5×10⁻¹⁴⁹ | ≈1,000 |
| EDSR − Bicubic | +0,22 | +0,59 | 58,50% | 5,7×10⁻⁹ | +0,224 |
| VDSR − Bicubic | −0,02 | −0,001 | 7,10% | 2,2×10⁻¹³⁰ | −0,933 |
| ESPCN − Bicubic | −1,17 | −0,10 | 48,00% | 2,7×10⁻²⁷ | −0,416 |

Yang paling penting dari tabel ini bukan nilai p — dengan n = 904 hampir semua
perbedaan menjadi "signifikan" — melainkan **ukuran efek dan arah**:

- **Model utama menang di seluruh 904 patch tanpa kecuali** (r_rb = 1,000). Tidak ada
  satu patch pun tempat model kalah dari bicubic.
- **EDSR menang hanya pada 58,5% patch** dan kalah pada 375 patch, dengan selisih
  terburuk −9,05 dB. Rata-ratanya positif, tetapi perilakunya tidak stabil: pada
  sebagian patch ia merusak hasil interpolasi.
- **VDSR praktis identik dengan bicubic** (Δ −0,02 dB) dan kalah pada 93% patch. Model
  ini berhenti pada solusi "salin bicubic" dan tidak belajar koreksi berarti — lihat
  §4.9.3.
- **ESPCN kalah rata-rata** (−1,17 dB) meski menang pada 48% patch; distribusinya
  lebar dengan selisih terburuk −13,67 dB.

**Gambar 4.3** Distribusi selisih PSNR per patch

![Gambar 4.3 Uji berpasangan](gambar/gambar_4_3_uji_berpasangan_ee.png)

Sebaran selisih model − bicubic: rata-rata +1,51 dB, median +1,42 dB, persentil 1
**+0,53 dB**, persentil 99 +2,94 dB, nilai terburuk **+0,24 dB**. Karena persentil 1
masih positif, keunggulan model bukan hasil rata-rata yang tertarik oleh beberapa
patch ekstrem, melainkan berlaku di seluruh sebaran.

## 4.5 Pengaruh Tekstur Patch terhadap PSNR

Analisis ini menjawab pertanyaan yang sering muncul saat membaca PSNR puluhan dB:
apakah angka tinggi berasal dari patch yang memang mudah? Tekstur didekati dengan
simpangan baku suhu patch HR. Analisis memakai 400 patch yang diambil merata (langkah
tetap) dari 904 patch uji.

**Tabel 4.4** PSNR menurut kelompok tekstur patch

| Kelompok tekstur | n | Bicubic | Model | Selisih |
|---|---|---|---|---|
| 20% paling halus | 80 | 66,31 | 67,65 | +1,33 |
| 20–40% | 80 | 63,61 | 65,11 | +1,51 |
| 40–60% | 80 | 50,05 | 51,70 | +1,65 |
| 60–80% | 80 | 45,83 | 47,60 | +1,77 |
| 20% paling bertekstur | 80 | 43,74 | 45,08 | +1,34 |

Korelasi antara tekstur dan PSNR bicubic adalah **ρ = −0,874**: semakin halus patch,
semakin tinggi PSNR. Ini mengonfirmasi bahwa nilai PSNR puluhan dB memang berasal dari
patch halus, dan karena itu tidak boleh dibandingkan langsung dengan literatur SR
citra natural.

Namun korelasi antara tekstur dan **keuntungan model** hanya **ρ = +0,055** — praktis
nol. Selisih model relatif datar di semua kelompok (1,33–1,77 dB), dengan puncak tipis
pada kelompok 60–80%.

Ini **berbeda** dari hasil pada dataset sebelumnya, yang melaporkan ρ = +0,569 (model
jauh lebih unggul di patch bertekstur). Perbedaan tersebut dilaporkan apa adanya.
Penjelasan yang paling masuk akal: dataset sekarang hanya memiliki 1.232 patch latih
(berbanding 29.956 pada dataset sebelumnya), sehingga model belum punya cukup contoh
untuk mengkhususkan diri pada tekstur tinggi; koreksinya cenderung seragam.

Konsekuensi praktisnya: klaim "model paling membantu di area terbangun yang heterogen"
**tidak dapat dipertahankan** pada dataset ini.

### 4.5.1 Konsistensi lintas tanggal

Keunggulan pada rata-rata keseluruhan bisa saja berasal dari satu tanggal yang
kebetulan mudah. Tabel 4.5 memecah hasil menurut tanggal akuisisi.

**Tabel 4.5** PSNR per tanggal uji (5 tanggal, Jawa Timur)

| Tanggal | n patch | PSNR bicubic | PSNR model | Selisih |
|---|---|---|---|---|
| 2021-07-25 | 80 | 56,71 | 58,09 | +1,38 |
| 2022-08-22 | 629 | 52,65 | 54,21 | +1,56 |
| 2023-08-16 | 66 | 57,51 | 58,99 | +1,48 |
| 2024-08-18 | 61 | 57,31 | 58,87 | +1,56 |
| 2025-07-20 | 68 | 57,84 | 59,08 | +1,24 |

Selisih model positif di **semua** tanggal, dengan rentang 1,24–1,56 dB. Tanggal
tersulit (2022-08-22, PSNR bicubic 52,65 dB) memperoleh keuntungan terbesar. Pola ini
menunjukkan keunggulan model bersifat sistematis, bukan artefak satu tanggal.

Perlu dinyatakan terbuka: **629 dari 904 patch uji (69,6%) berasal dari satu tanggal**
(2022-08-22), karena hanya tanggal itu yang cakupan areanya tinggi. Angka agregat
Tabel 4.2 karena itu didominasi tanggal tersebut. Tabel 4.5 disertakan justru untuk
menunjukkan bahwa kesimpulan tidak bergantung pada dominasi itu — keempat tanggal lain
memberi selisih yang sebanding.

## 4.6 Studi Kasus: Terburuk, Median, dan Terbaik

**Tabel 4.6** Tiga patch representatif

| Kasus | Patch | PSNR bicubic | PSNR model | Δ | SSIM bicubic | SSIM model |
|---|---|---|---|---|---|---|
| Terburuk | `EastJava_2022-08-22_r05504c00256` | 32,07 | 32,88 | +0,81 | 0,8867 | 0,9103 |
| Median | `EastJava_2024-08-18_r04864c00128` | 48,77 | 50,61 | +1,84 | 0,9885 | 0,9918 |
| Terbaik | `EastJava_2021-07-25_r03328c00000` | 68,56 | 69,85 | +1,29 | 0,9999 | 0,9999 |

- **Kasus terburuk** memiliki PSNR bicubic 32,07 dB — jauh di bawah rata-rata. Model
  menaikkannya menjadi 32,88 dB dan SSIM dari 0,8867 ke 0,9103. Perbaikan terukur,
  tetapi patch ini tetap buruk secara absolut: pada kondisi seperti ini model **tidak**
  menghilangkan artefak, hanya meredamnya.
- **Kasus median** menunjukkan keuntungan tipikal: +1,84 dB, dengan SSIM sudah sangat
  tinggi pada kedua metode sehingga ruang perbaikannya kecil.
- **Kasus terbaik** hanya naik +1,29 dB karena bicubic sudah hampir sempurna di sana.

Gambaran menyeluruh dari 904 patch:

| Statistik selisih (model − bicubic) | Nilai |
|---|---|
| Rata-rata | +1,51 dB |
| Median | +1,42 dB |
| Persentil 1 | +0,53 dB |
| Persentil 99 | +2,94 dB |
| Patch tempat model kalah | **0 patch (0,00%)** |
| Selisih terkecil | +0,24 dB |

Tidak adanya patch yang kalah penting disebut karena dua alasan: ini bukan hasil
seleksi (seluruh 904 patch dihitung), dan ini menunjukkan koreksi model tidak pernah
memperburuk hasil interpolasi pada data ini.

## 4.7 Efisiensi Komputasi

**Tabel 4.7** Perbandingan ukuran model dan biaya

| Model | Parameter | Waktu latih | ms/patch | Patch/detik |
|---|---|---|---|---|
| ESPCN | 47.824 | 1,9 menit | 0,10 | ±10.000 |
| **ResidualThermalSR** | 1.182.913 | 8,0 menit | 2,20 | **±455** |
| EDSR | 1.191.568 | 8,2 menit | 2,28 | ±439 |
| VDSR | 665.921 | 19,9 menit | 18,38 | ±54 |

Model usulan berukuran hampir sama dengan EDSR (1.182.913 vs 1.191.568 parameter,
selisih kurang dari 1%), sehingga keunggulan +1,29 dB tidak berasal dari kapasitas
yang lebih besar. Sebaliknya ESPCN ±25 kali lebih ringan dan 22 kali lebih cepat,
tetapi harus membayar dengan selisih 2,69 dB.

Perbedaan waktu latih yang mencolok — ESPCN 1,9 menit berbanding VDSR 19,9 menit —
disebabkan **di mana upsampling dilakukan**. ESPCN, EDSR, dan model usulan menjalankan
seluruh konvolusi pada resolusi LR 64×64 dan baru memperbesar di akhir, sedangkan VDSR
memperbesar di awal sehingga 20 lapisannya berjalan pada 256×256 (16× lebih banyak
piksel). VDSR karena itu paling lambat sekaligus paling tidak produktif: 19,9 menit
untuk hasil yang setara bicubic.

Dengan ±455 patch/detik pada RTX 2060, citra satu wilayah kabupaten dapat diproses
dalam hitungan menit, sehingga purwarupa layak dipakai untuk demonstrasi.

## 4.8 Catatan tentang Cakupan Wilayah dan Purwarupa

Dataset ini **tidak dapat** menghasilkan peta mosaik seluruh Pulau Jawa. Cakupan
dataset pembimbing terbatas pada tiga kelompok kabupaten sampel:

| Area | Kabupaten/kota sampel | Cakupan area sah |
|---|---|---|
| Jawa Barat (latih) | Bekasi, Karawang, Kota Bekasi | 87–99% |
| Jawa Tengah (validasi) | Demak, Jepara, Kota Semarang | **10–13%** |
| Jawa Timur (uji) | Gresik, Surabaya, Mojokerto, Sidoarjo | 28–87% |

Angka cakupan diukur terhadap kotak kabupaten sampel, bukan terhadap kotak pembungkus
poligon yang dipakai saat ekspor. Perbedaan keduanya besar: untuk Jawa Tengah, poligon
sampel hanya 2.368 km² sedangkan kotak pembungkusnya 14.178 km² (17%).

Keterbatasan ini bukan kesalahan pemrosesan melainkan konsekuensi cakupan data: satu
tanggal akuisisi hanya melintasi satu jalur satelit (path/row), sehingga sebagian
wilayah sampel tidak terekam pada tanggal tersebut (§2.1.4).

Purwarupa GUI (Streamlit) tetap berfungsi dan menampilkan panel kualitas data, hasil SR
per ubin, serta metrik tile. Metrik resmi pada bab ini dihitung pada 904 patch uji,
bukan pada satu ubin, dan pemisahan ini ditampilkan secara eksplisit di antarmuka.

**Gambar 4.4** Antarmuka purwarupa: hasil SR per ubin dan metrik kualitas

![Gambar 4.4 Antarmuka purwarupa ThermalSR](gambar/gambar_4_4_gui.png)

Tangkapan layar memperlihatkan alur satu ubin: input LR, keluaran SR 4×, dan peta
selisih terhadap HR, beserta metrik tile. Sidebar menampilkan checkpoint dan status
perangkat.

## 4.9 Pembahasan

### 4.9.1 Mengapa selisihnya kecil

Baseline-nya kuat. Model tidak memprediksi citra dari nol, melainkan menambahkan
koreksi terbatas di atas bicubic, dengan lapisan konvolusi terakhir diinisialisasi
nol. Pada awal pelatihan keluaran model **identik** dengan bicubic; pelatihan hanya
mengajarkan koreksi yang benar-benar menurunkan galat.

Ada sebab kedua yang lebih mendasar dan harus dinyatakan: **citra LR dibentuk dari HR
menggunakan bicubic**. Artinya tugas yang dipelajari model adalah membalikkan operasi
yang sama dengan yang dilakukan baseline. Bicubic karena itu bukan pembanding netral,
melainkan pembanding yang "sudah tahu jawabannya". Selisih 1,51 dB adalah hasil yang
wajar untuk kondisi ini, dan justru keunggulan yang sangat besar akan mencurigakan.

### 4.9.2 Mengapa tetap berarti

Tiga alasan:

1. **Konsistensi sempurna.** Model menang pada **seluruh 904 patch**, dengan persentil 1
   masih +0,53 dB. Keunggulan kecil yang selalu terjadi lebih berguna daripada
   keunggulan besar di sedikit patch.
2. **Bukan efek patch mudah.** Keuntungan relatif datar di semua kelompok tekstur
   (ρ = +0,055), sehingga hasil tidak bergantung pada patch halus.
3. **Galat turun lebih banyak daripada PSNR.** MAE turun **20,6%** dan RMSE turun dari
   0,198 °C ke 0,166 °C — sekitar 0,032 °C lebih dekat ke nilai acuan per piksel.

### 4.9.3 Mengapa urutan arsitektur berbeda dari literatur

Pada literatur SR citra natural, urutan yang lazim adalah VDSR < ESPCN < EDSR. Di sini
urutan yang diperoleh ESPCN < VDSR ≈ Bicubic < EDSR < ResidualThermalSR, dengan dua
model di bawah baseline. Ada tiga penjelasan yang saling melengkapi:

1. **Ukuran data latih kecil.** Hanya 1.232 patch. EDSR dan ESPCN harus membangun citra
   HR dari nol, sehingga memerlukan lebih banyak contoh; model residual dan VDSR hanya
   perlu mempelajari koreksi kecil.
2. **VDSR berhenti di solusi identitas.** VDSR yang diinisialisasi dengan layer terakhir
   bernilai nol dapat "memilih" keluaran = bicubic dan berhenti di sana, karena itu
   sudah memberi loss yang rendah. Model utama juga memakai kepala residual, tetapi
   dilatih dengan learning rate lebih tinggi dan arsitektur yang memungkinkan gradien
   mengalir ke seluruh blok. Percobaan menaikkan learning rate VDSR ke 1×10⁻³ dan
   mematikan *gradient clipping* tidak mengubah hasilnya.
3. **Jumlah epoch menentukan untuk model tanpa kepala residual.** EDSR pada 30 epoch
   hanya mencapai 52,09 dB (di bawah bicubic), dan baru menyusul pada 50 epoch
   (54,29 dB). Perbandingan arsitektur pada dataset kecil ini karena itu sensitif
   terhadap anggaran epoch, dan hasilnya harus dibaca dengan catatan tersebut.

Kesimpulan yang diajukan dibatasi: **pada dataset dan protokol ini**, strategi residual
lebih menentukan daripada kedalaman jaringan. Klaim "mengalahkan EDSR secara umum"
tidak dibuat, karena EDSR di sini adalah implementasi ulang dengan 1.232 patch latih.

### 4.9.4 Perbandingan dengan literatur

PSNR SR citra natural pada Set5/Set14 dengan degradasi bicubic umumnya 28–35 dB. Angka
pada penelitian ini jauh lebih tinggi dan **tidak boleh** dibandingkan langsung, karena:
(i) data satu kanal dengan rentang sempit, (ii) banyak patch bertekstur rendah
(ρ = −0,874 antara tekstur dan PSNR), dan (iii) PSNR dihitung pada skala ternormalisasi
[0,1].

Yang sebanding adalah **selisih terhadap baseline pada protokol yang sama** dan
**ukuran efek** pada uji berpasangan.

### 4.9.5 Keterbatasan

1. **Degradasi sintetik.** LR dibuat dengan bicubic + anti-aliasing, bukan degradasi
   sensor TIRS yang sebenarnya. Kinerja pada data nyata bisa berbeda, dan keunggulan
   model kemungkinan lebih besar bila degradasinya tidak identik dengan baseline.
2. **Resolusi termal asli.** ST_B10 disediakan pada grid 30 m tetapi berasal dari kanal
   termal TIRS beresolusi *native* ±100 m. SR 4× **tidak menciptakan informasi termal di
   bawah 100 m**; yang dipertajam adalah representasi spasial pada grid 30 m.
3. **Masking tanpa QA_PIXEL.** Berkas dataset ini **tidak menyertakan band QA_PIXEL**,
   sehingga mask valid dibangun dari rentang fisik suhu (250–345 K) dan bukan dari
   deteksi awan. Konsekuensinya: klaim "piksel bebas awan" **tidak dibuat**, dan sisa
   awan tipis yang suhunya masih dalam rentang fisik dapat ikut ternilai.
4. **NDVI tidak dipakai.** Band NDVI mengandung nilai di luar rentang [−1, 1] (hingga
   ±5.800) karena dihitung tanpa *clip* dari reflectance yang bisa negatif. NDVI karena
   itu tidak dijadikan kanal masukan; memperbaikinya memerlukan band mentah SR_B4/SR_B5
   yang tidak ikut diekspor.
5. **Cakupan tidak merata.** Jawa Tengah (split validasi) hanya 10–13% area sampel yang
   terwakili, dan 69,6% patch uji berasal dari satu tanggal. Generalisasi spasial belum
   diuji.
6. **Seed tunggal pada model pembanding.** Model utama sudah diulang pada tiga seed
   (§4.9.7: 55,583 ± 0,006 dB, selisih +1,516 ± 0,006 dB, menang di seluruh patch pada
   ketiga seed). Yang masih satu kali adalah ESPCN, VDSR, dan EDSR — selisih antar-
   arsitektur karena itu masih mengandung ketidakpastian seed masing-masing. Untuk model
   utama sendiri, selisih 0,006 dB antar-seed membuat keunggulan terhadap bicubic tidak
   dapat dijelaskan oleh pemilihan seed.
7. **Satu musim per tahun.** Lima tanggal per area, semuanya pada musim kemarau
   (Juli–September). Variasi musim hujan tidak terwakili.

### 4.9.6 Ancaman terhadap validitas

**Validitas internal.** Perbandingan memakai dataset, split, dan degradasi yang sama;
seed juga sama (42) untuk seluruh metode pada Tabel 4.2, dan model utama sudah diperiksa
ketahanannya pada tiga seed (§4.9.7). Yang tidak sepenuhnya setara: (a) model pembanding memakai learning rate 1×10⁻⁴ +
*gradient clipping* karena 5×10⁻⁴ membuat EDSR divergen — pengecualian yang
didokumentasikan, bukan perlakuan diam-diam; (b) VDSR berhenti pada 17 epoch karena
*early stopping*, sedangkan model lain 30–50 epoch. Keduanya membatasi klaim pada
perbandingan *relatif* di dalam protokol ini.

**Validitas eksternal.** Seluruh data berasal dari tiga kelompok kabupaten di Jawa pada
2020–2025. Model belum diuji pada wilayah, musim, atau sensor lain.

**Pseudo-replikasi.** Uji Wilcoxon diperlakukan pada 904 patch, padahal patch berasal
dari hanya 5 tanggal dan 3 area. Patch dalam satu tanggal berbagi kondisi atmosfer dan
tutupan lahan, sehingga tidak sepenuhnya independen dan nilai p cenderung terlalu
optimistis. Sebagai pemeriksaan, agregasi pada level tanggal tetap konsisten: selisih
positif di **5 dari 5 tanggal** (Tabel 4.5). Dengan n = 5, uji peringkat level tanggal
tidak punya daya statistik memadai, sehingga pernyataan signifikansi dibatasi pada
level patch.

**Validitas konstruk.** PSNR, SSIM, dan MAE mengukur kedekatan piksel, bukan kegunaan
informasi bagi pengguna. Karena itu bab ini menyertakan analisis tekstur, studi kasus,
dan pembatasan resolusi *native* TIRS, bukan hanya tabel metrik.

### 4.9.7 Ketahanan terhadap Seed Inisialisasi

Pertanyaan yang wajar diajukan penguji: apakah keunggulan **+1,5 dB** adalah sifat model,
atau kebetulan satu undian inisialisasi? Untuk menjawabnya, pelatihan diulang dengan tiga
seed (42, 43, 44), resep identik (L1 + AdamW + 5×10⁻⁴), split dan degradasi yang sama.
Setiap seed menulis ke folder checkpoint terpisah agar hasil utama tidak tertimpa, dan
ketiga berkasnya terbukti berbeda (SHA-256 berbeda, epoch terbaik 19, 10, 15).

**Tabel 4.8** Pengulangan model utama pada tiga seed (904 patch uji yang sama)

| Seed | Epoch terbaik | PSNR (dB) | Δ vs bicubic | SSIM | MAE (°C) | Menang vs bicubic |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 19 | 55,579 | +1,513 | 0,9904 | 0,1686 | 100 % |
| 43 | 10 | 55,580 | +1,513 | 0,9904 | 0,1683 | 100 % |
| 44 | 15 | 55,590 | +1,523 | 0,9904 | 0,1681 | 100 % |
| **Rerata** | — | **55,583** | **+1,516** | **0,9904** | **0,1683** | **100 %** |
| **Simpangan baku** | — | **0,006** | **0,006** | **0,0000** | **0,0002** | **0** |

Baseline bicubic tetap **54,067 dB** karena tidak melalui pelatihan; semua seed
membandingkannya pada patch yang sama.

Yang dapat disimpulkan:

1. **Keunggulan stabil, bukan kebetulan.** Selisih terhadap bicubic +1,516 ± 0,006 dB,
   dengan rentang antar-seed hanya **0,010 dB** (55,579–55,590). Nilai terendah
   (+1,513 dB) tetap jauh di atas nol.
2. **Kemenangan menyeluruh, bukan rata-rata.** Ketiga seed menang pada **seluruh 904 patch**
   (100 %). Tidak ada seed yang menang di sebagian patch saja lalu menutupinya dengan
   kemenangan besar di patch lain.
3. **Ukuran yang dilaporkan tetap sah.** Angka resmi (Tabel 4.2) memakai seed 42 — dipilih
   sebelum pengulangan ini dijalankan, bukan dipilih karena hasilnya terbaik. Kebetulan
   seed 44 memberi PSNR 55,590 dB, tertinggi di antara ketiganya; angka itu **tidak**
   dipakai sebagai angka utama justru karena alasan ini.
4. **Sebaran sangat kecil dibanding selisih antar-arsitektur.** Simpangan baku 0,006 dB jauh
   lebih kecil daripada jarak model utama ke EDSR (+1,298 dB), sehingga urutan
   arsitektur pada Tabel 4.2 tidak berubah oleh pemilihan seed.

Pengulangan ini **tidak** menghapus batasan pada §4.9.5 butir 6: model pembanding
(ESPCN, VDSR, EDSR) tetap dilatih satu kali. Karena itu klaim yang dibuat terbatas pada
model utama, sedangkan selisih antar-arsitektur masih mengandung ketidakpastian seed
masing-masing model pembanding.


## 4.10 Implikasi Praktis

1. **Untuk pemetaan panas permukaan**, model dapat dipakai sebagai pasca-pemrosesan
   ringan atas produk ST_B10: biaya inferensi 2,20 ms/patch, tidak mengubah nilai
   rata-rata secara agresif, dan berjalan pada GPU konsumen.
2. **Untuk peringatan dini panas perkotaan**, klaim bahwa model paling membantu di area
   heterogen **tidak didukung** data ini (ρ = +0,055). Yang dapat diklaim: koreksi
   bersifat merata dan tidak pernah memperburuk hasil interpolasi.
3. **Untuk penelitian lanjutan**, tiga arah paling masuk akal: (a) ekspor ulang dataset
   dengan band QA_PIXEL dan cakupan area yang lengkap, (b) pengulangan multi-seed untuk
   mengukur varians, (c) pembanding berbasis attention untuk melengkapi tabel.

## 4.11 Ringkasan Temuan

1. ResidualThermalSR mencapai **55,58 dB** pada 904 patch uji, dibandingkan bicubic
   **54,07 dB** (selisih **+1,51 dB**), dan menang pada **seluruh 904 patch**.
2. Model mengungguli seluruh pembanding *deep learning*: EDSR (54,29 dB), VDSR
   (54,04 dB), dan ESPCN (52,89 dB). Dua yang terakhir berada di bawah atau setara
   baseline interpolasi.
3. Keuntungan model relatif **merata** di semua tingkat tekstur (ρ = +0,055) — berbeda
   dari dataset sebelumnya yang melaporkan ρ = +0,569. Klaim "lebih unggul di patch
   bertekstur" tidak dipertahankan pada dataset ini.
4. MAE turun **20,6%** (0,212 °C → 0,169 °C) dan RMSE turun dari 0,198 °C ke 0,166 °C.
   Tidak ada satu pun patch tempat model kalah dari bicubic.
5. Resep pembimbing (L1 + AdamW + 5×10⁻⁴) mencapai kualitas setara resep sebelumnya
   dengan waktu pelatihan **4× lebih singkat** (8 menit berbanding 34 menit), meskipun
   PSNR secara matematis dioptimalkan oleh MSE, bukan L1.
6. Seluruh selisih signifikan secara statistik pada level patch, tetapi signifikansi
   dibatasi pada level patch karena patch tidak sepenuhnya independen (5 tanggal,
   3 area).
7. Keunggulan tersebut **tidak bergantung pada satu seed**: tiga pengulangan memberi
   55,583 ± 0,006 dB (selisih +1,516 ± 0,006 dB), menang di seluruh 904 patch
   pada ketiga seed, dengan rentang antar-seed hanya 0,010 dB.

---

# BAB V — PENUTUP

## 5.1 Kesimpulan

Penelitian ini merancang, melatih, dan mengevaluasi **ResidualThermalSR** untuk
super-resolution 4× citra termal Landsat `ST_B10` pada tiga kelompok kabupaten/kota
sampel di Pulau Jawa, memakai dataset bersama yang ditetapkan pembimbing. Kesimpulan
disusun mengikuti lima rumusan masalah pada Bab I.

**Pertama, arsitektur yang diusulkan layak secara komputasi.** ResidualThermalSR
menggabungkan delapan *residual block* (64 kanal) dengan *sub-pixel convolution*
(`PixelShuffle`) dan sebuah *residual head* yang diinisialisasi nol di atas basis
bicubic. Model berukuran **1.182.913 parameter** — praktis sama dengan EDSR
(1.191.568) — dan dapat dilatih pada GPU kelas menengah (RTX 2060 12 GB, puncak VRAM
**0,94 GB**) dalam **8,0 menit** untuk 30 epoch. Inisialisasi nol membuat keluaran
model pada awal pelatihan identik dengan bicubic, sehingga pelatihan hanya menambahkan
koreksi yang benar-benar menurunkan galat.

**Kedua, protokol praproses dan pembagian data berhasil mencegah dua sumber galat
sekaligus.** (a) Piksel dengan suhu di luar rentang fisik 250–345 K diubah menjadi
`NaN` dan dikecualikan dari loss maupun metrik, sehingga angka tidak dapat dinaikkan
oleh piksel yang secara fisik salah. (b) Pembagian data dilakukan **secara spasial per
provinsi** — 1.232 patch latih (Jawa Barat), 324 validasi (Jawa Tengah), dan 904 uji
(Jawa Timur) — karena area yang sama muncul pada lima tanggal dengan tumpang tindih
87–98%; pembagian acak akan membuat angka evaluasi terlalu optimistis. Perlu
dinyatakan terbuka bahwa karena band `QA_PIXEL` tidak tersedia pada dataset, tahap
pertama **bukan deteksi awan**, sehingga klaim "piksel bebas awan" tidak dibuat.

**Ketiga, peningkatan kualitas terukur dan konsisten.** Pada seluruh 904 patch uji,
model mencapai **PSNR 55,579 dB** berbanding **54,067 dB** untuk bicubic
(**+1,513 dB**), dengan SSIM **0,9904** berbanding 0,9871 dan MAE **0,169 °C**
berbanding **0,212 °C** (**turun 20,6%**). Model mengungguli seluruh pembanding
*deep learning*: **EDSR 54,285 dB** (+1,294 dB), **VDSR 54,043 dB** (+1,537 dB), dan
**ESPCN 52,894 dB** (+2,685 dB). Dua pembanding terakhir justru berada di bawah atau
setara baseline interpolasi — temuan yang dilaporkan apa adanya, dan dibahas sebagai
konsekuensi ukuran data latih yang kecil (1.232 patch) serta strategi inisialisasi
yang dipakai masing-masing arsitektur.

**Keempat, keunggulan bersifat sistematis dan tidak bergantung pada patch mudah.**
Uji Wilcoxon *signed-rank* berpasangan menghasilkan r_rb = **1,000** terhadap bicubic,
dengan model menang pada **seluruh 904 patch tanpa kecuali** dan persentil ke-1 selisih
masih **+0,53 dB**. Keunggulan juga konsisten pada **kelima tanggal uji**
(+1,24 sampai +1,56 dB). Namun analisis tekstur menunjukkan korelasi antara tekstur
patch dan keuntungan model hanya **ρ = +0,055**, artinya keuntungan bersifat
**merata** — berbeda dari dataset sebelumnya yang melaporkan ρ = +0,569. Klaim bahwa
model paling membantu di area bertekstur tinggi karena itu **tidak dipertahankan**
pada penelitian ini. Model juga **tidak** lebih jarang jatuh pada patch sulit
(simpangan baku PSNR 10,35 dB berbanding 10,34 dB pada bicubic); keunggulannya berupa
pergeseran rata-rata yang konsisten. Keunggulan itu juga **tidak bergantung pada satu
undian inisialisasi**: tiga pengulangan dengan seed berbeda (42, 43, 44) memberi
**55,583 ± 0,006 dB** dengan selisih **+1,516 ± 0,006 dB** terhadap bicubic, dan menang
di seluruh 904 patch pada ketiga seed — rentang antar-seed hanya 0,010 dB (§4.9.7).

**Kelima, hasil dapat disajikan dan rantai penelitian dapat direproduksi.** Purwarupa
Streamlit menampilkan hasil SR per ubin, peta selisih terhadap HR, dan metrik tile,
dengan pemisahan tegas antara metrik evaluasi resmi (904 patch) dan angka satu ubin.
Seluruh rantai — dari dataset mentah sampai angka Bab IV — dapat dijalankan ulang dalam
kurang dari satu jam pada perangkat yang dipakai, dengan artefak angka tersimpan di
`results/exp_004/analisis_bab4.json`.

Sebagai temuan tambahan yang bersifat metodologis: **resep pelatihan yang disepakati
(L1 + AdamW + 5×10⁻⁴) mencapai kualitas setara resep sebelumnya dengan waktu pelatihan
4× lebih singkat** (8 menit berbanding 34 menit; PSNR 55,579 berbanding 55,565 dB).
Kekhawatiran bahwa loss L1 akan menurunkan PSNR — karena PSNR secara matematis
dioptimalkan oleh MSE — tidak terbukti pada data ini.

## 5.2 Keterbatasan

1. **Cakupan wilayah tidak merata dan tidak lengkap.** Diukur terhadap kotak kabupaten
   sampel, cakupan area sah adalah 87–99% (Jawa Barat), **10–13% (Jawa Tengah)**, dan
   28–87% (Jawa Timur). Penyebabnya geometri orbit: satu tanggal hanya melintasi satu
   jalur satelit. Konsekuensi metodologis: split **validasi** dibangun dari cakupan
   terkecil, sehingga pemilihan checkpoint berdiri di atas dasar yang tipis. Karena
   cakupan itu pula, **peta mosaik seluruh Pulau Jawa tidak dihasilkan** pada
   penelitian ini, dan 69,6% patch uji berasal dari satu tanggal.
2. **Tidak ada band QA_PIXEL.** Masking dilakukan berdasarkan rentang suhu fisik, bukan
   deteksi awan dari produk USGS. Sisa awan tipis yang suhunya masih dalam rentang
   fisik dapat ikut ternilai.
3. **NDVI tidak dapat dipakai.** Nilainya di luar rentang [−1, 1] (hingga ±5.800)
   karena dihitung tanpa *clip* dari reflectance yang dapat negatif, dan band mentah
   SR_B4/SR_B5 tidak tersedia untuk memperbaikinya.
4. **Degradasi sintetik.** LR dibentuk dengan bicubic 4×, bukan degradasi sensor TIRS.
   Karena baseline bicubic memakai kernel yang sama, perbaikan yang terukur wajar
   berskala kecil; pada degradasi nyata keunggulan model kemungkinan lebih besar, tetapi
   hal itu belum diuji.
5. **Seed tunggal pada pembanding, dan satu musim per tahun.** Model utama sudah diulang
   pada tiga seed dengan hasil stabil (55,583 ± 0,006 dB; §4.9.7), tetapi ESPCN, VDSR, dan
   EDSR masih dilatih satu kali. Seluruh data juga berasal dari lima tanggal musim kemarau
   (Juli–September), sehingga variasi musim hujan tidak terwakili.
6. **Perlakuan pembanding tidak sepenuhnya setara.** Model pembanding memakai learning
   rate 1×10⁻⁴ dan *gradient clipping* 1,0 karena pada 5×10⁻⁴ EDSR divergen; VDSR
   berhenti pada 17 epoch karena *early stopping*. Pengecualian ini membatasi klaim pada
   perbandingan relatif di dalam protokol ini.
7. **Resolusi termal asli tetap ±100 m.** SR 4× tidak menciptakan informasi termal di
   bawah resolusi *native* TIRS; yang dipertajam adalah representasi spasial pada grid
   30 m.
8. **Arsitektur berbasis perhatian dan transformer tidak diuji** pada penelitian ini
   karena batas VRAM dan anggaran waktu. Perbandingan CNN versus attention pada dataset
   yang sama dilakukan pada penelitian pasangan tim.

## 5.3 Saran

**Untuk perbaikan dataset.** Prioritas pertama adalah **ekspor ulang** dengan tiga
perbaikan: (a) `region` berupa **poligon wilayah sampel**, bukan kotak pembungkusnya;
(b) **mosaik beberapa tanggal** (mis. jendela ±8 hari) agar seluruh jalur satelit
tercakup; dan (c) menyertakan **band mentah** `SR_B4`, `SR_B5`, `ST_B10`, dan
`QA_PIXEL`. Skrip untuk keperluan ini sudah tersedia
(`backend/scripts/export_ee_v2.py`, `download_ee_v2.py`, dan adaptor
`preprocess_ee_patches.py --mode raw`), sehingga eksekusinya hanya memerlukan
persetujuan atas definisi "satu tanggal". Dengan band mentah, NDVI dapat dihitung ulang
dengan benar dan masking berbasis QA_PIXEL dapat diaktifkan kembali.

**Untuk penguatan klaim.** Tiga langkah, dua di antaranya berbiaya rendah:
(a) **pengulangan multi-seed untuk model pembanding** — model utama sudah dilakukan
(§4.9.7), pembanding belum, dan itu yang paling cepat ditutup; (b) **validasi silang
spasial** antar provinsi (tiga lipatan) agar angka tidak bergantung pada satu pembagian;
dan (c) **evaluasi pada degradasi nyata**, misalnya LR yang diturunkan dari resolusi asli
TIRS, untuk menguji apakah keunggulan bertahan di luar protokol sintetik.

**Untuk pengembangan model.** Dua arah paling menjanjikan: (a) menambahkan **kanal
pemandu pada resolusi LR** (mis. NDVI yang didegradasi ke 64×64, bukan NDVI 30 m) agar
tidak terjadi kebocoran informasi; dan (b) membandingkan dengan **arsitektur berbasis
perhatian** (RCAN [24]) pada dataset dan protokol yang sama, sehingga pertanyaan "apakah
perhatian membantu pada citra termal" dapat dijawab secara empiris.

**Untuk pemanfaatan praktis.** Model dapat dipakai sebagai pasca-pemrosesan ringan atas
produk `ST_B10` pada wilayah dengan cakupan data memadai. Namun karena keuntungan
model bersifat merata dan tidak terkonsentrasi pada area bertekstur, model ini **bukan**
alat khusus untuk area terbangun heterogen; klaim tersebut memerlukan dukungan data
tambahan.

---

# DAFTAR PUSTAKA

[1] Dong, C., Loy, C. C., He, K., & Tang, X. (2014/2016). *Image Super-Resolution
Using Deep Convolutional Networks*. ECCV 2014 / IEEE TPAMI. arXiv:1501.00092.

[2] Kim, J., Lee, J. K., & Lee, K. M. (2016). *Accurate Image Super-Resolution Using
Very Deep Convolutional Networks*. CVPR 2016, 1646–1654. DOI: `10.1109/cvpr.2016.182`.

[3] Lim, B., Son, S., Kim, H., Nah, S., & Lee, K. M. (2017). *Enhanced Deep Residual
Networks for Single Image Super-Resolution*. CVPRW 2017. DOI:
`10.1109/cvprw.2017.151`.

[4] Shi, W., Caballero, J., Huszár, F., dkk. (2016). *Real-Time Single Image and Video
Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network*. CVPR 2016.
DOI: `10.1109/cvpr.2016.207`.

[5] Chudasama, V., Patel, H., Prajapati, K., dkk. (2020). *TherISuRNet — A
Computationally Efficient Thermal Image Super-Resolution Network*. CVPRW 2020 (PBVS),
388–397. DOI: `10.1109/cvprw50498.2020.00051`.

[6] Rivadeneira, R., Sappa, A., & Vintimilla, B. (2022). *Multi-Image Super-Resolution
for Thermal Images*. VISAPP 2022, 635–642. DOI: `10.5220/0010899500003124`.

[7] Rivadeneira, R. E., Sappa, A. D., Wang, C., dkk. (2024). *Thermal Image
Super-Resolution Challenge Results — PBVS 2024*. CVPRW 2024, 3113–3122. DOI:
`10.1109/cvprw63382.2024.00317`.

[8] Fisher, J. (2004). *High spatial resolution sea surface climatology from Landsat
thermal infrared data*. Remote Sensing of Environment, 90, 293–307. DOI:
`10.1016/j.rse.2004.01.008`.

[9] Wagner, F. H., Joyce, P., Brienen, R., dkk. (2021). *Increasing Landsat 5 TM
Spatial Resolution to 15 m Using a Super-Resolution Deep Learning Model*. IGARSS 2021,
3877–3880. DOI: `10.1109/igarss47720.2021.9553862`.

[10] Chang, Y., & Luo, B. (2019). *Bidirectional Convolutional LSTM Neural Network for
Remote Sensing Image Super-Resolution*. Remote Sensing, 11(20), 2333. DOI:
`10.3390/rs11202333`.

[11] Bonafoni, S., Anniballe, R., & Pierdicca, N. (2015). *Downscaling of the Land
Surface Temperature over Urban Area Using Landsat Data*. IGARSS 2015, 1144–1147. DOI:
`10.1109/igarss.2015.7325973`.

[12] Alparone, L., & Garzelli, A. (2024). *Downscaling Land Surface Temperature via
Assimilation of Landsat 8/9 OLI and TIRS Data and Hypersharpening*. Remote Sensing,
16(24), 4694. DOI: `10.3390/rs16244694`.

[13] Güngör Şahin, O., & Gündüz, O. (2024). *A novel land surface temperature
reconstruction method and its application for downscaling*. Journal of Hydrology, 634,
131051. DOI: `10.1016/j.jhydrol.2024.131051`.

[14] Chen, J., Jia, L., Zhang, J., dkk. (2024). *Super-Resolution for Land Surface
Temperature Retrieval Images via Cross-Scale Diffusion*. Remote Sensing, 16(8), 1356.
DOI: `10.3390/rs16081356`.

[15] Tiara Rahmi, A., Wijayanti, P., & Dhani Pratiwi, I. (2026). *Peningkatan Resolusi
Spasial Suhu Permukaan Daratan (LST) Menggunakan Fusi Data Sentinel-2 dan Landsat*.
Syntax Literate: Jurnal Ilmiah Indonesia, 10(12), 12747–12765. DOI:
`10.36418/syntax-literate.v10i12.63477`.

[16] Kurnyawati, P., Handoko, E. Y., & Syariz, M. A. (2025). *Studi Variasi Suhu
Permukaan Tanah di Wilayah Jawa Timur Menggunakan Sentinel-3 SLSTR*. Jurnal
Penginderaan Jauh Indonesia, 4(1), 30–37. DOI: `10.12962/jpji.v4i1.3390`.

[17] Muzaky, H., & Jaelani, L. M. (2022). *Analisis Pengaruh Tutupan Lahan terhadap
Distribusi Suhu Permukaan: Kajian Urban Heat Island di Jakarta*. Jurnal Penginderaan
Jauh Indonesia, 1(2), 45–51. DOI: `10.12962/jpji.v1i2.258`.

[18] Noraini, A., & Sudiasa, I. N. (2024). *Land Surface Temperature Estimation Using
Landsat 9 Satellite Imagery in Lamongan Regency, Indonesia*. Buletin Poltanesa, 25(2),
263–268. DOI: `10.51967/tanesa.v25i2.2228`.

[19] Nurgiantoro, N., & Aris, A. (2022). *Analisis Land Surface Emissivity menggunakan
Data NDVI Landsat 8 dan Pengaruhnya terhadap Formasi Land Surface Temperature*. Jurnal
Penginderaan Jauh Indonesia, 1(2), 39–44. DOI: `10.12962/jpji.v1i2.257`.

[20] Sholihah, R. I., & Shibata, S. (2019). *Retrieving Spatial Variation of Land
Surface Temperature Based on Landsat OLI/TIRS: A Case of Southern Part of Java*. IOP
Conference Series: Earth and Environmental Science, 362, 012125. DOI:
`10.1088/1755-1315/362/1/012125`.

[21] Azhali, F. M., & Jaelani, L. M. (2020). *Analisis Pola Distribusi dan Pola
Perubahan Suhu Permukaan Tanah di Kota Surabaya Menggunakan Citra Landsat*. Geoid,
15(2), 264. DOI: `10.12962/j24423998.v15i2.7724`.

[22] Mühlhaus, F., Jangir, M., Curreli, A., dkk. (2026). *Evaluating Super-Resolution
Models for Real-World Sentinel-2 Applications: A Case Study*. ISPRS Annals XI-3-2026,
215. DOI: `10.5194/isprs-annals-xi-3-2026-215-2026`.

[23] Putra, N. L. (2026). *Analisis Multitemporal Perubahan Indeks Vegetasi (NDVI) dan
Suhu Permukaan Lahan (LST) serta Hubungan Keduanya*. Jurnal Penginderaan Jauh
Indonesia, 5(2). DOI: `10.12962/jpji.v5i2.10101`.

[24] Zhang, Y., Li, K., Li, K., Wang, L., Zhong, B., & Fu, Y. (2018). *Image
Super-Resolution Using Very Deep Residual Channel Attention Networks*. ECCV 2018,
Lecture Notes in Computer Science. DOI: `10.1007/978-3-030-01234-2_18`.

[25] Liang, J., Cao, J., Sun, G., Zhang, K., Van Gool, L., & Timofte, R. (2021).
*SwinIR: Image Restoration Using Swin Transformer*. ICCVW 2021. DOI:
`10.1109/iccvw54120.2021.00210`.

[26] Ledig, C., Theis, L., Huszár, F., Caballero, J., Cunningham, A., Acosta, A.,
dkk. (2017). *Photo-Realistic Single Image Super-Resolution Using a Generative
Adversarial Network*. CVPR 2017. DOI: `10.1109/cvpr.2017.19`.

> Seluruh DOI di atas telah diverifikasi melalui Crossref API (lihat
> [[📚 INDEX - Referensi Jurnal]] dan [[Paper Corpus]]).


---

# LAMPIRAN

## Lampiran A — Pemetaan Persamaan Matematis ke Implementasi Kode

| Persamaan / konsep | Implementasi | Berkas:baris |
|---|---|---|
| Konversi DN → Kelvin → Celsius | `landsat_dn_to_celsius` | `backend/src/data/preprocessing.py:20` |
| Degradasi bicubic 4× (LR) | `make_lr(..., mode="bicubic")` | `backend/src/data/preprocessing.py:156` |
| Mask berbasis rentang fisik | `build_valid_mask` | `backend/scripts/preprocess_ee_patches.py` |
| Normalisasi `[-10, 90]` | `hr = (hr - temp_min) / (temp_max - temp_min)` | `backend/src/data/cached_dataset.py:107–108` |
| Loss L1 bermask | `_MaskedL1.forward` | `backend/src/training/trainer.py:57` |
| Optimizer AdamW + weight decay | `if _opt == "adamw"` | `backend/src/training/trainer.py:222` |
| Kepala residual inisialisasi nol | `nn.init.zeros_(self.residual_head.weight)` | `backend/src/models/residual_thermal_sr.py:100–101` |
| `PixelShuffle` 4× | `nn.PixelShuffle(upscale_factor)` | `backend/src/models/residual_thermal_sr.py:92` |
| Koreksi terbatas + basis bicubic | `residual_scale * torch.tanh(raw)`; `base + residual`; `clamp` | `backend/src/models/residual_thermal_sr.py:127–138` |
| PSNR/SSIM/MAE bermask | `calculate_metrics(valid_mask=...)` | `backend/src/evaluation/evaluator.py:8` |
| Uji Wilcoxon + rank-biserial | `wilcoxon_p` | `backend/scripts/analisis_ee_bab4.py` |

## Lampiran B — Daftar Berkas Artefak

| Kategori | Berkas |
|---|---|
| Dataset patch | `dataset/processed/ee_patches_256/{train,val,test}/{hr,lr,mask,ndvi}` |
| Manifest praproses | `dataset/processed/ee_patches_256/manifest.json` |
| Daftar split | `dataset/splits/ee_256_split.json` |
| Konfigurasi | `configs/exp_004.yaml`, `configs/cmp_ee4c_{edsr,vdsr,espcn}.yaml` |
| Checkpoint | `outputs/checkpoints/exp_004/`, `cmp_ee4c_*/` |
| Metrik agregat | `results/exp_004/analisis_bab4.json` |
| Metrik per patch | `results/exp_004/analisis_bab4_perpatch.npz` |
| Metrik per arsitektur | `results/exp_004/eval_{test,cmp_edsr,cmp_vdsr,cmp_espcn}.json` |
| Gambar | `Obsidian/10_Paper/gambar/gambar_4_*_ee.png`, `results/perbandingan_*_ee.png` |
| Catatan keputusan | `docs/decision_log.md` (DEC-022…DEC-026) |
| Audit dataset | `docs/analisa_dataset_EE_20261117.md` |

---

## Kaitan Dokumen

- Dataset & audit: [[Analisa Dataset EE 2026-11-17]]
- Catatan bimbingan: [[Meet TA 03 - Bimbingan (2026-11-16)]]
- Angka resmi: [[ANGKA RESMI]]
- Keputusan: `docs/decision_log.md`
- Bab III & IV versi terpisah: [[Laporan TA - Revisi Bab III (Dataset EE)]] ·
  [[Laporan TA - Bab IV Hasil dan Pembahasan (Dataset EE)]]
- Versi dataset lama (Landsat 9): [[Laporan TA - Bab I-V]]




