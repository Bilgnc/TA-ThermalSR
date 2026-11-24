"""Bangun notebook TA final: akuisisi data Pulau Jawa + baseline + training.

Notebook disusun linear dan dapat dijalankan dengan Run All. Setiap sel
kode diberi judul "CELL NN - NAMA PROSES" dan setiap tahap penting
didahului penjelasan Markdown.

Jalankan: python scripts/build_notebook.py
"""
import json
import os

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "notebooks", "TA_Final_Thermal_SR.ipynb")


def _lines(text):
    """Ubah teks menjadi daftar baris dengan newline di akhir tiap baris.

    nbformat menyatukan elemen 'source' secara langsung (tanpa penambah
    pemisah), sehingga setiap baris kecuali baris terakhir WAJIB diakhiri
    karakter newline. Bila tidak, seluruh kode akan tergabung menjadi satu
    baris dan notebook gagal dijalankan.
    """
    baris = text.strip("\n").split("\n")
    if not baris:
        return [""]
    return [b + "\n" for b in baris[:-1]] + [baris[-1]]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": _lines(text)}


def src(text):
    """Alias lama, dipertahankan agar tidak memutus pemanggilan yang ada."""
    return _lines(text)


cells = []

# ============================================================
# 1. JUDUL
# ============================================================
cells.append(md(r'''
# Thermal Image Super Resolution — Notebook Tugas Akhir

**Judul penelitian:** Peningkatan Resolusi Citra Termal Satelit dengan Deep Learning
**Skema:** Joint Undergraduate Thesis Supervision — Universitas Budi Luhur × Institut Teknologi Bandung, Tahun Akademik 2026/2027 (Topic 1)
**Penulis:** BILAL HIBATULLOH — FTI Universitas Budi Luhur
**Wilayah studi:** Pulau Jawa
**Data:** Landsat 8/9 Collection 2 Level-2 `ST_B10` (utama) + ERA5 `t2m` (pendamping)
**Metode:** Deep Learning — Residual CNN dengan residual head inisialisasi nol

---

## Tujuan notebook

Notebook ini adalah versi final program TA. Isinya:

1. Akuisisi data Landsat dan ERA5 untuk wilayah Pulau Jawa.
2. Pencocokan temporal dan pemeriksaan kualitas data.
3. Preprocessing dan pembentukan dataset patch.
4. Pembagian data berdasarkan tahun dan wilayah.
5. Baseline interpolasi (nearest, bilinear, bicubic).
6. Pelatihan model Residual CNN.
7. Evaluasi dan perbandingan dengan baseline.
8. Visualisasi hasil dan ekspor artefak.

## Batas klaim (penting)

Hasil notebook ini adalah **rekonstruksi reduced-resolution dengan degradasi
sintetis faktor 4**. Bukan peningkatan resolusi termal fisik dari 120 m ke
30 m, karena target berasal dari produk Landsat yang sama sebelum degradasi,
bukan observasi termal independen beresolusi lebih tinggi.

## Landasan

| Dokumen | Peran |
|---|---|
| `PANDUAN-TOPIK-TUGASAKHIR-TI-...pdf` | Aturan akademik FTI: struktur, bobot sidang, format |
| `Joint Undergraduate Supervision 2026-2027.pdf` | Identitas & lingkup penelitian |
| Notebook Colab | Referensi teknis, bukan sumber kebenaran |

## Cara menjalankan

Jalankan sel dari atas ke bawah (`Run All`). Sel akuisisi memerlukan
autentikasi Earth Engine. Bila data sudah pernah diunduh, sel tersebut
akan melewati proses unduh dan memakai berkas yang ada di `data/raw/`.
'''))

# ============================================================
# 2. RINGKASAN DAN SCOPE
# ============================================================
cells.append(md(r'''
## 1. Ringkasan dan Ruang Lingkup Penelitian

### 1.1 Masalah

Citra termal satelit resolusi tinggi sangat dibutuhkan untuk analisis suhu
permukaan, tetapi sensor termal umumnya memiliki resolusi spasial lebih kasar
daripada sensor reflektif. Landsat `ST_B10` memiliki resolusi native 100 m
yang di-resample ke grid 30 m. Data reanalisis ERA5 jauh lebih kasar lagi
(≈28 km).

### 1.2 Pertanyaan penelitian

1. Bagaimana merancang pipeline super-resolution untuk citra termal satelit
   pada wilayah Pulau Jawa?
2. Bagaimana performa model deep learning dibandingkan baseline interpolasi?
3. Bila ERA5 dipakai sebagai masukan pendamping, apakah memberi perubahan
   performa yang terukur?

### 1.3 Ruang lingkup

| Aspek | Ketentuan |
|---|---|
| Wilayah | Pulau Jawa (lon 105,0–115,0; lat -9,0 sampai -5,4) |
| Periode | 2022–2026 |
| Data utama | Landsat 8/9 Collection 2 Level-2 `ST_B10` |
| Data pendamping | ERA5 `t2m` |
| Faktor skala | 4 |
| Model | Residual CNN, residual head zero-init |
| Metrik utama | MAE dan RMSE (Kelvin) |
| Metrik pelengkap | PSNR, SSIM, R² |

### 1.4 Experiment ID

Seluruh hasil notebook ini dicatat di bawah **EXP-TA-001**.
'''))

# ============================================================
# 3. INSTALASI
# ============================================================
cells.append(md(r'''
## 2. Instalasi dan Pemeriksaan Lingkungan

Bagian ini memastikan seluruh pustaka tersedia. Pada lingkungan lokal
(G:\\TA\\Anthel), pustaka sudah dipasang melalui `setup_env.bat`, sehingga
sel instalasi cukup memeriksa ketersediaannya.

PyTorch dipasang dari indeks CUDA agar GPU terpakai. Versi CPU tidak akan
memanfaatkan GPU sama sekali.
'''))

cells.append(code(r'''
# ============================================
# CELL 1 - PEMERIKSAAN LINGKUNGAN
# ============================================

import sys
import importlib

print("Python :", sys.version.split()[0])

wajib = {
    "torch": "PyTorch (pembelajaran mendalam)",
    "numpy": "Operasi array",
    "rasterio": "Pembacaan GeoTIFF",
    "xarray": "Pembacaan NetCDF ERA5",
    "skimage": "Metrik dan resampling",
    "matplotlib": "Visualisasi",
    "pandas": "Tabel dan manifest",
}

kurang = []
for nama, keterangan in wajib.items():
    try:
        mod = importlib.import_module(nama)
        print(f"  OK  {nama:12} {getattr(mod, '__version__', '?')}   ({keterangan})")
    except ImportError:
        print(f"  --  {nama:12} BELUM TERPASANG   ({keterangan})")
        kurang.append(nama)

if kurang:
    print("\nPasang pustaka yang kurang:")
    print("  pip install " + " ".join(kurang))
else:
    print("\nSeluruh pustaka tersedia.")
'''))

cells.append(code(r'''
# ============================================
# CELL 2 - PEMERIKSAAN GPU
# ============================================

import torch

print("PyTorch        :", torch.__version__)
print("CUDA tersedia  :", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU            :", torch.cuda.get_device_name(0))
    properti = torch.cuda.get_device_properties(0)
    print("VRAM           : %.1f GB" % (properti.total_memory / 1024**3))
    print("Compute cap.   : %d.%d" % (properti.major, properti.minor))
    DEVICE = "cuda"
else:
    print("GPU tidak terdeteksi. Pelatihan akan berjalan di CPU dan jauh lebih lambat.")
    DEVICE = "cpu"

print("\nPerangkat yang dipakai:", DEVICE)
'''))

# ============================================================
# 4. IMPORT DAN SEED
# ============================================================
cells.append(md(r'''
## 3. Import Pustaka, Seed, dan Konfigurasi

Seluruh eksperimen memakai **satu berkas konfigurasi** dan **seed tetap**.
Tujuannya agar hasil dapat direproduksi: siapa pun yang menjalankan notebook
dengan konfigurasi yang sama akan memperoleh hasil yang sama.
'''))

cells.append(code(r'''
# ============================================
# CELL 3 - IMPORT PUSTAKA
# ============================================

import os
import json
import random
import hashlib
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import rasterio
import xarray as xr

from skimage.transform import resize
from skimage.metrics import structural_similarity

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Gaya visual konsisten untuk seluruh gambar
plt.rcParams.update({
    "figure.dpi": 110,
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "font.size": 10,
})

print("Pustaka berhasil diimpor.")
'''))

cells.append(code(r'''
# ============================================
# CELL 4 - SEED DAN PENGATURAN DETERMINISTIK
# ============================================

SEED = 42

def set_seed(seed: int = SEED):
    """Tetapkan seed pada seluruh pustaka acak yang dipakai."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)

# Operasi deterministik. Sedikit memperlambat, tetapi membuat hasil
# dapat direproduksi.
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

print("Seed ditetapkan:", SEED)
print("cudnn.deterministic:", torch.backends.cudnn.deterministic)
'''))

cells.append(code(r'''
# ============================================
# CELL 5 - KONFIGURASI EKSPERIMEN
# ============================================

KONFIG = {
    # Identitas eksperimen
    "experiment_id": "EXP-TA-001",
    "skema": "Joint Supervision Universitas Budi Luhur x Institut Teknologi Bandung",
    "wilayah_studi": "Pulau Jawa",

    # Wilayah studi (batas Pulau Jawa termasuk Madura)
    "aoi": {
        "lon_min": 105.0,
        "lon_max": 115.0,
        "lat_min": -9.0,
        "lat_max": -5.4,
    },

    # Periode penelitian
    "periode": {
        "train": ("2022-01-01", "2023-12-31"),
        "validasi": ("2024-01-01", "2024-12-31"),
        "dev_test": ("2025-01-01", "2025-12-31"),
        "blind_test": ("2026-01-01", "2026-12-31"),
    },

    # Data
    "landsat": {
        "koleksi": "LANDSAT/LC08/C02/T1_L2 dan LANDSAT/LC09/C02/T1_L2",
        "band": "ST_B10",
        "resolusi_native_m": 100,
        "resolusi_grid_m": 30,
    },
    "era5": {
        "koleksi": "ECMWF/ERA5_LAND/HOURLY",
        "variabel": "temperature_2m",
        "resolusi_derajat": 0.1,
    },

    # Akuisisi
    # Batas jumlah scene yang diunduh per kelompok agar tidak memakan
    # waktu dan ruang berlebihan. Naikkan bila ingin data lebih banyak.
    "akuisisi": {
        "maks_scene_per_kelompok": 6,
        "max_awan_persen": 30,
        "skala_unduh": 30,       # meter per piksel
        "folder_unduh": "landsat",
    },

    # Dataset
    "scale_factor": 4,
    "ukuran_patch": 64,
    "stride_patch": 32,
    "min_valid_fraction": 0.80,

    # Model
    # Kanal masukan = 2: kanal 0 basis bicubic, kanal 1 LR (nearest).
    # Nilai ini disesuaikan dengan kanal yang benar-benar tersedia pada
    # dataset. Bila data pendamping (ERA5/indeks) ditambahkan nanti,
    # jumlah kanal dinaikkan mengikuti.
    "model": {
        "in_channels": 2,
        "num_blocks": 8,
        "features": 64,
        "residual_scale": 0.06,
    },

    # Pelatihan
    "training": {
        "batch_size": 16,
        "learning_rate": 1e-4,
        "epochs": 60,
        "patience": 12,
        "w_mae": 0.60,
        "w_mse": 0.20,
        "w_grad": 0.20,
    },

    # Metrik
    "metrik_utama": ["MAE", "RMSE"],
    "metrik_pelengkap": ["PSNR", "SSIM", "R2"],
}

# Folder keluaran
ROOT = Path("..") if Path.cwd().name == "notebooks" else Path(".")
DIR_DATA = ROOT / "dataset"
DIR_RAW = DIR_DATA / "raw"
DIR_PATCH = DIR_DATA / "processed" / "patches"
DIR_META = DIR_DATA / "metadata"
DIR_MODEL = ROOT / "results" / "checkpoints" / "ta_final"
DIR_METRIK = ROOT / "results" / "metrics"
DIR_FIG = ROOT / "results" / "figures" / "ta_final"

for d in (DIR_RAW / "landsat", DIR_RAW / "era5", DIR_PATCH,
          DIR_META, DIR_MODEL, DIR_METRIK, DIR_FIG):
    d.mkdir(parents=True, exist_ok=True)

print("Konfigurasi eksperimen:", KONFIG["experiment_id"])
print("Wilayah studi        :", KONFIG["wilayah_studi"])
print("AOI                  :", KONFIG["aoi"])
print("Faktor skala         :", KONFIG["scale_factor"])
'''))

cells.append(code(r'''
# ============================================
# CELL 6 - KONFIGURASI EARTH ENGINE
# ============================================

# Project ID Earth Engine. Isi sesuai project milik Anda.
# Pada Colab, project ini sudah pernah dipakai: "thermal-image-super-resolution".
GEE_PROJECT = "thermal-image-super-resolution"

try:
    import ee
    EE_TERSEDIA = True
    print("Pustaka earthengine-api tersedia.")
except ImportError:
    EE_TERSEDIA = False
    print("Pustaka earthengine-api belum terpasang.")
    print("Pasang dengan: pip install earthengine-api geemap")

# Inisialisasi hanya bila pustaka tersedia.
EE_AKTIF = False
if EE_TERSEDIA:
    try:
        ee.Initialize(project=GEE_PROJECT)
        EE_AKTIF = True
        print("Earth Engine aktif dengan project:", GEE_PROJECT)
    except Exception as exc:
        print("Earth Engine belum terautentikasi.")
        print("Jalankan pada sel berikutnya untuk autentikasi.")
        print("Pesan:", exc)
'''))

cells.append(code(r'''
# ============================================
# CELL 7 - AUTENTIKASI EARTH ENGINE (bila perlu)
# ============================================

# Jalankan sel ini HANYA bila sel sebelumnya menyatakan belum terautentikasi.
# Proses ini membuka jendela browser untuk memilih akun Google.

if EE_TERSEDIA and not EE_AKTIF:
    try:
        ee.Authenticate()
        ee.Initialize(project=GEE_PROJECT)
        EE_AKTIF = True
        print("Autentikasi berhasil. Earth Engine aktif.")
    except Exception as exc:
        print("Autentikasi gagal:", exc)
else:
    print("Tidak perlu autentikasi. Status Earth Engine:", EE_AKTIF)
'''))

# ============================================================
# 5. AOI
# ============================================================
cells.append(md(r'''
## 4. Area of Interest — Pulau Jawa

Wilayah studi ditetapkan oleh dokumen pembimbing *Joint Undergraduate Thesis
Supervision 2026/2027* sebagai **Java Island**. Batas yang dipakai mencakup
seluruh Pulau Jawa termasuk Madura.

Sel ini membuat objek geometri AOI dan menghitung perkiraan jumlah scene
Landsat yang dibutuhkan untuk menutup wilayah tersebut.
'''))

cells.append(code(r'''
# ============================================
# CELL 8 - AREA OF INTEREST PULAU JAWA
# ============================================

aoi_konf = KONFIG["aoi"]

# Kotak pembatas wilayah studi
AOI_BOUNDS = [aoi_konf["lon_min"], aoi_konf["lat_min"],
              aoi_konf["lon_max"], aoi_konf["lat_max"]]

print("Batas wilayah studi (Pulau Jawa)")
print(f"  Longitude : {aoi_konf['lon_min']} .. {aoi_konf['lon_max']}")
print(f"  Latitude  : {aoi_konf['lat_min']} .. {aoi_konf['lat_max']}")
print(f"  Rentang   : {aoi_konf['lon_max']-aoi_konf['lon_min']:.1f} x "
      f"{aoi_konf['lat_max']-aoi_konf['lat_min']:.1f} derajat")

luas_km2 = ((aoi_konf["lon_max"]-aoi_konf["lon_min"]) * 111.32 *
            (aoi_konf["lat_max"]-aoi_konf["lat_min"]) * 111.32)
print(f"  Luas kotak: ~{luas_km2:,.0f} km2")

# Objek geometri Earth Engine (bila tersedia)
AOI = None
if EE_AKTIF:
    AOI = ee.Geometry.Rectangle(AOI_BOUNDS)
    print("\nObjek AOI Earth Engine dibuat.")

# Perkiraan kebutuhan scene Landsat (satu scene ~185 x 180 km)
n_scene_lon = int(np.ceil((aoi_konf["lon_max"]-aoi_konf["lon_min"]) * 111.32 / 185))
n_scene_lat = int(np.ceil((aoi_konf["lat_max"]-aoi_konf["lat_min"]) * 111.32 / 180))
print(f"\nPerkiraan scene Landsat untuk menutup Jawa: ~{n_scene_lon * n_scene_lat} per tanggal")
print(f"  (kombinasi WRS-2 path 116-122, row 64-66)")

# Perkiraan grid ERA5 (resolusi 0.1 derajat)
n_e5_lon = int(np.ceil((aoi_konf["lon_max"]-aoi_konf["lon_min"]) / KONFIG["era5"]["resolusi_derajat"]))
n_e5_lat = int(np.ceil((aoi_konf["lat_max"]-aoi_konf["lat_min"]) / KONFIG["era5"]["resolusi_derajat"]))
print(f"\nPerkiraan grid ERA5: {n_e5_lon} x {n_e5_lat} = {n_e5_lon * n_e5_lat} sel")
'''))

cells.append(code(r'''
# ============================================
# CELL 9 - PETA WILAYAH STUDI
# ============================================

fig, ax = plt.subplots(figsize=(12, 4.5))

# Kotak wilayah studi
ax.add_patch(plt.Rectangle(
    (aoi_konf["lon_min"], aoi_konf["lat_min"]),
    aoi_konf["lon_max"] - aoi_konf["lon_min"],
    aoi_konf["lat_max"] - aoi_konf["lat_min"],
    fill=False, edgecolor="crimson", linewidth=2,
    label="Wilayah studi (Pulau Jawa)"))

# Penanda provinsi utama sebagai acuan posisi
kota = {
    "Banten": (106.15, -6.12),
    "Jakarta": (106.85, -6.20),
    "Bandung": (107.61, -6.91),
    "Semarang": (110.42, -6.97),
    "Yogyakarta": (110.36, -7.80),
    "Surabaya": (112.75, -7.25),
    "Malang": (112.63, -7.98),
    "Madura": (113.50, -7.05),
}
for nama, (lo, la) in kota.items():
    ax.plot(lo, la, "o", color="steelblue", markersize=5)
    ax.annotate(nama, (lo, la), textcoords="offset points",
                xytext=(5, 5), fontsize=8)

ax.set_xlim(104.5, 115.5)
ax.set_ylim(-9.5, -5.0)
ax.set_xlabel("Longitude (derajat)")
ax.set_ylabel("Latitude (derajat)")
ax.set_title("Wilayah Studi: Pulau Jawa\n"
             "Joint Undergraduate Thesis Supervision BL x ITB 2026/2027")
ax.legend(loc="upper right", fontsize=9)
ax.set_aspect("equal")
plt.tight_layout()
plt.savefig(DIR_FIG / "01_wilayah_studi.png", bbox_inches="tight")
plt.show()

print("Peta wilayah studi disimpan:", DIR_FIG / "01_wilayah_studi.png")
'''))

# ============================================================
# 6. AKUISISI LANDSAT
# ============================================================
cells.append(md(r'''
## 5. Akuisisi Data Landsat Thermal

Landsat 8 dan 9 Collection 2 Level-2 menyediakan band `ST_B10`
(*Surface Temperature*) yang merupakan suhu permukaan dalam Kelvin setelah
dikonversi memakai `SCALE_FACTOR` dan `ADD_OFFSET`.

Tahap ini mengumpulkan scene Landsat untuk wilayah Pulau Jawa pada periode
penelitian. Setiap scene dicatat ID produknya secara persis agar dapat
dilacak kembali.
'''))

cells.append(code(r'''
# ============================================
# CELL 10 - FUNGSI AKUISISI LANDSAT
# ============================================

def landsat_collection(aoi, tanggal_mulai, tanggal_akhir, max_awan=60):
    """Kumpulkan scene Landsat 8/9 Level-2 untuk AOI dan rentang tanggal."""
    if not EE_AKTIF:
        return None

    def siapkan(koleksi):
        return (ee.ImageCollection(koleksi)
                .filterBounds(aoi)
                .filterDate(tanggal_mulai, tanggal_akhir)
                .filter(ee.Filter.lte("CLOUD_COVER", max_awan)))

    l8 = siapkan("LANDSAT/LC08/C02/T1_L2")
    l9 = siapkan("LANDSAT/LC09/C02/T1_L2")
    return l8.merge(l9)


def ke_suhu_celsius(image):
    """Konversi band ST_B10 ke derajat Celsius."""
    suhu_kelvin = (image.select("ST_B10")
                   .multiply(0.00341802)
                   .add(149.0))
    return (suhu_kelvin.subtract(273.15)
            .rename("suhu_celsius")
            .copyProperties(image, image.propertyNames()))


def inventaris_scene(koleksi, label):
    """Ambil daftar scene sebagai tabel agar dapat diperiksa."""
    if koleksi is None:
        return pd.DataFrame()

    info = koleksi.getInfo()
    baris = []
    for fitur in info["features"]:
        p = fitur["properties"]
        baris.append({
            "scene_id": p.get("LANDSAT_PRODUCT_ID", p.get("system:index")),
            "tanggal": datetime.utcfromtimestamp(
                p["system:time_start"] / 1000).strftime("%Y-%m-%d"),
            "awan_persen": p.get("CLOUD_COVER"),
            "path": p.get("WRS_PATH"),
            "row": p.get("WRS_ROW"),
            "satelit": p.get("SPACECRAFT_ID"),
            "kelompok": label,
        })
    return pd.DataFrame(baris)


print("Fungsi akuisisi Landsat siap dipakai.")
'''))

cells.append(code(r'''
# ============================================
# CELL 11 - KUMPULKAN SCENE LANDSAT PER TAHUN
# ============================================

# Hanya dijalankan bila Earth Engine aktif.
if EE_AKTIF:
    kerangka = []
    for kelompok, (mulai, akhir) in KONFIG["periode"].items():
        kol = landsat_collection(AOI, mulai, akhir)
        jumlah = kol.size().getInfo()
        print(f"  {kelompok:10} {mulai[:4]}-{akhir[:4]} : {jumlah} scene")
        df = inventaris_scene(kol, kelompok)
        if len(df):
            kerangka.append(df)

    if kerangka:
        df_scene = pd.concat(kerangka, ignore_index=True)
        df_scene = df_scene.sort_values(["kelompok", "tanggal"])
        df_scene.to_csv(DIR_META / "inventaris_scene_landsat.csv", index=False)
        print(f"\nTotal scene terkumpul: {len(df_scene)}")
        print("Inventaris disimpan:", DIR_META / "inventaris_scene_landsat.csv")
        display(df_scene.groupby(["kelompok", "satelit"]).size()
                .rename("jumlah_scene").reset_index())
    else:
        print("Tidak ada scene ditemukan.")
else:
    print("Earth Engine tidak aktif. Sel ini dilewati.")
    print("Bila sudah punya berkas di data/raw/landsat, lanjut ke sel berikutnya.")
'''))

# ============================================================
# 7. AKUISISI ERA5
# ============================================================
cells.append(md(r'''
## 6. Akuisisi Data ERA5

ERA5 adalah data reanalisis dengan resolusi spasial kasar (≈28 km pada ERA5
global, ≈11 km pada ERA5-Land). Karena resolusinya jauh lebih kasar daripada
Landsat, ERA5 **tidak menambah detail spasial baru**. Perannya adalah sebagai
**masukan pendamping** yang memberi konteks atmosfer.

Sel ini mengambil ERA5 untuk periode yang sama dengan Landsat.
'''))

cells.append(code(r'''
# ============================================
# CELL 12 - AKUISISI ERA5
# ============================================

def era5_bulanan(aoi, tahun):
    """Ambil ERA5 bulanan untuk satu tahun, rata-rata per bulan."""
    if not EE_AKTIF:
        return None

    koleksi = (ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY")
               .filterBounds(aoi)
               .filterDate(f"{tahun}-01-01", f"{tahun}-12-31")
               .select("temperature_2m"))

    bulan = []
    for m in range(1, 13):
        awal = f"{tahun}-{m:02d}-01"
        if m == 12:
            akhir = f"{tahun+1}-01-01"
        else:
            akhir = f"{tahun}-{m+1:02d}-01"
        rata = koleksi.filterDate(awal, akhir).mean()
        bulan.append(rata.set("bulan", m).set("tahun", tahun))
    return ee.ImageCollection(bulan)


if EE_AKTIF:
    for tahun in range(2022, 2027):
        kol = era5_bulanan(AOI, tahun)
        print(f"  ERA5 {tahun}: {kol.size().getInfo()} bulan siap")
    print("\nObjek ERA5 bulanan siap dipakai untuk pencocokan dengan Landsat.")
else:
    print("Earth Engine tidak aktif. Sel ini dilewati.")
    print("Bila sudah punya berkas ERA5 di data/raw/era5, lanjut ke sel berikutnya.")
'''))

# ============================================================
# 7. UNDUH DATA
# ============================================================
cells.append(md(r'''
## 7. Unduh Data dari Earth Engine

Inventaris scene saja belum cukup: citranya harus benar-benar diunduh agar
dapat dipakai. Sel ini mengunduh sejumlah scene **paling bebas awan** dari
setiap kelompok tahun ke `data/raw/landsat/`.

Jumlah scene per kelompok dibatasi agar proses tidak berjalan terlalu lama.
Ubah `maks_scene_per_kelompok` pada konfigurasi bila ingin lebih banyak.

Bila berkas sudah ada, unduhan dilewati sehingga sel ini aman dijalankan
berulang kali.
'''))

cells.append(code(r'''
# ============================================
# CELL 13 - UNDUH SCENE LANDSAT (SUBDIVISI ADAPTIF)
# ============================================

# Earth Engine memiliki dua batas unduhan:
#   1. Grid maksimum 32.768 piksel per sisi.
#   2. Ukuran permintaan maksimum 48 MB (50.331.648 byte).
#
# Karena itu petak tidak hanya dibatasi jumlah piksel, tetapi juga dibagi
# ulang secara otomatis bila unduhan gagal karena ukuran permintaan.

BATAS_PIKSEL_EE = 20000        # jauh di bawah batas 32768
BATAS_BYTE_EE = 48 * 1024 * 1024


def _petak_dari_bounds(lon0, lon1, lat0, lat1, n_lon, n_lat, prefix=""):
    """Bagi satu kotak menjadi n_lon x n_lat petak."""
    petak = []
    for a in range(n_lon):
        for b in range(n_lat):
            pl = lon0 + a * (lon1 - lon0) / n_lon
            pr = lon0 + (a + 1) * (lon1 - lon0) / n_lon
            pb = lat0 + b * (lat1 - lat0) / n_lat
            pt = lat0 + (b + 1) * (lat1 - lat0) / n_lat
            petak.append({
                "id": f"{prefix}{a}_{b}",
                "bounds": [pl, pb, pr, pt],
            })
    return petak


def buat_petak(aoi_konf, skala_m, maks_piksel=BATAS_PIKSEL_EE):
    """Bagi AOI menjadi petak yang aman terhadap batas piksel Earth Engine."""
    lon0, lon1 = aoi_konf["lon_min"], aoi_konf["lon_max"]
    lat0, lat1 = aoi_konf["lat_min"], aoi_konf["lat_max"]

    # 1 derajat bujur pada lintang Jawa (~-7) sekitar 110.500 m
    m_per_deg_lon = 111320 * np.cos(np.radians(abs((lat0 + lat1) / 2)))
    m_per_deg_lat = 110574

    maks_deg_lon = maks_piksel * skala_m / m_per_deg_lon
    maks_deg_lat = maks_piksel * skala_m / m_per_deg_lat

    n_lon = max(1, int(np.ceil((lon1 - lon0) / maks_deg_lon)))
    n_lat = max(1, int(np.ceil((lat1 - lat0) / maks_deg_lat)))

    return _petak_dari_bounds(lon0, lon1, lat0, lat1, n_lon, n_lat)


def _unduh_satu(gambar, keluar, geom, skala):
    """Unduh satu citra. Mengembalikan (berhasil, pesan)."""
    try:
        geemap.ee_export_image(gambar, filename=str(keluar), scale=skala,
                               region=geom, file_per_band=False)
        if keluar.exists() and keluar.stat().st_size > 0:
            mb = keluar.stat().st_size / 1e6
            return True, f"{mb:.1f} MB"
        if keluar.exists():
            keluar.unlink()
        return False, "berkas kosong"
    except Exception as exc:
        pesan = str(exc)
        if keluar.exists():
            keluar.unlink()
        if "request size" in pesan or "must be less than" in pesan:
            return False, "TERLALU_BESAR"
        return False, pesan[:80]


def _unduh_rekursif(gambar, pid, awan, petak, tujuan, skala, kedalaman=0):
    """Unduh satu petak; bila terlalu besar, bagi 4 dan ulangi.

    Mengembalikan daftar berkas yang berhasil diunduh.
    """
    if kedalaman > 4:
        print(f"      [menyerah] {petak['id']} setelah 4 kali pembagian")
        return []

    keluar = tujuan / f"{pid}_{petak['id']}_ST_B10.TIF"

    if keluar.exists() and keluar.stat().st_size > 0:
        print(f"      [ada]   {petak['id']:12} {keluar.name[:40]}")
        return [keluar]

    geom = ee.Geometry.Rectangle(petak["bounds"])
    berhasil, pesan = _unduh_satu(gambar, keluar, geom, skala)

    if berhasil:
        print(f"      [unduh] {petak['id']:12} {keluar.name[:40]} ({pesan})")
        return [keluar]

    if pesan == "TERLALU_BESAR":
        # Bagi petak menjadi 4 bagian dan coba lagi
        lo, la, hi, ta = petak["bounds"]
        anak = _petak_dari_bounds(lo, hi, la, ta, 2, 2,
                                  prefix=f"{petak['id']}x")
        hasil = []
        for a in anak:
            hasil += _unduh_rekursif(gambar, pid, awan, a, tujuan,
                                     skala, kedalaman + 1)
        return hasil

    print(f"      [gagal] {petak['id']:12} {pesan}")
    return []


def unduh_scene_petak(aoi_konf, tanggal_mulai, tanggal_akhir, tujuan,
                      maks_scene=6, max_awan=30, skala=30):
    """Unduh scene Landsat terpilih untuk seluruh petak AOI."""
    if not EE_AKTIF:
        return []

    tujuan.mkdir(parents=True, exist_ok=True)
    petak_awal = buat_petak(aoi_konf, skala)
    hasil = []

    print(f"    AOI dibagi menjadi {len(petak_awal)} petak awal")

    for pk in petak_awal:
        geom = ee.Geometry.Rectangle(pk["bounds"])

        def siapkan(koleksi):
            return (ee.ImageCollection(koleksi)
                    .filterBounds(geom)
                    .filterDate(tanggal_mulai, tanggal_akhir)
                    .filter(ee.Filter.lte("CLOUD_COVER", max_awan)))

        gabungan = siapkan("LANDSAT/LC08/C02/T1_L2").merge(
            siapkan("LANDSAT/LC09/C02/T1_L2"))

        if gabungan.size().getInfo() == 0:
            continue

        daftar = gabungan.sort("CLOUD_COVER").toList(maks_scene)
        n = daftar.size().getInfo()

        for k in range(n):
            img = ee.Image(daftar.get(k))
            pid = img.get("LANDSAT_PRODUCT_ID").getInfo()
            awan = img.get("CLOUD_COVER").getInfo()

            celsius = (img.select("ST_B10")
                       .multiply(0.00341802).add(149.0).subtract(273.15)
                       .rename("suhu_celsius"))

            hasil += _unduh_rekursif(celsius, pid, awan, pk, tujuan,
                                     skala)

    return hasil


if EE_AKTIF:
    try:
        import geemap
        GEEMAP_TERSEDIA = True
    except ImportError:
        GEEMAP_TERSEDIA = False
        print("geemap belum terpasang. Pasang dengan:")
        print("  pip install geemap earthengine-api")

    if GEEMAP_TERSEDIA:
        tujuan_unduh = DIR_RAW / KONFIG["akuisisi"]["folder_unduh"]
        maks = KONFIG["akuisisi"]["maks_scene_per_kelompok"]
        skala = KONFIG["akuisisi"]["skala_unduh"]

        petak_uji = buat_petak(KONFIG["aoi"], skala)
        print(f"Wilayah Pulau Jawa dibagi menjadi {len(petak_uji)} petak awal")
        print(f"Petak yang terlalu besar akan dibagi otomatis (maks 4 tingkat)")
        print(f"Maksimum {maks} scene per kelompok per petak")
        print(f"Tujuan: {tujuan_unduh}\n")

        for nama, (mulai, akhir) in KONFIG["periode"].items():
            print(f"  Kelompok {nama} ({mulai[:4]}-{akhir[:4]}):")
            unduh_scene_petak(KONFIG["aoi"], mulai, akhir, tujuan_unduh,
                              maks_scene=maks,
                              max_awan=KONFIG["akuisisi"]["max_awan_persen"],
                              skala=skala)

        daftar_berkas = sorted(tujuan_unduh.glob("*.TIF"))
        total_mb = sum(f.stat().st_size for f in daftar_berkas) / 1e6
        print(f"\nUnduhan selesai.")
        print(f"  Berkas tersedia: {len(daftar_berkas)}")
        print(f"  Total ukuran   : {total_mb:.1f} MB")
else:
    print("Earth Engine tidak aktif. Unduhan dilewati.")
    print("Data yang sudah ada di data/raw/landsat akan dipakai.")
'''))

cells.append(md(r'''
### Catatan tentang hasil unduhan

Setelah sel ini dijalankan, berkas Landsat akan tersedia di
`data/raw/landsat/`. Sel pemindaian berikutnya akan mendeteksinya, dan
seluruh tahap setelahnya memakai data nyata tersebut.

Bila unduhan gagal karena kuota Earth Engine, jalankan ulang sel ini pada
waktu lain. Unduhan yang sudah selesai tidak akan diulang.
'''))

# ============================================================
# 8. BERKAS LOKAL
# ============================================================
cells.append(md(r'''
## 7. Pemeriksaan Berkas Lokal

Bila data sudah pernah diunduh ke `data/raw/`, notebook memakai berkas
tersebut tanpa perlu mengunduh ulang. Sel ini memeriksa berkas apa saja yang
tersedia dan menampilkan metadatanya.

Pemeriksaan ini memakai modul yang sama dengan GUI (`upload_validator`),
sehingga aturan validasi konsisten antara notebook dan aplikasi.
'''))

cells.append(code(r'''
# ============================================
# CELL 14 - PEMINDAIAN BERKAS LOKAL
# ============================================

import sys
sys.path.insert(0, str(ROOT.resolve()))

try:
    from src.data.upload_validator import (
        validate_landsat_upload, validate_era5_upload, validate_pairing,
        describe_supported_uploads,
    )
    VALIDATOR_TERSEDIA = True
    print("Modul validator tersedia.")
except ImportError as exc:
    VALIDATOR_TERSEDIA = False
    print("Modul validator tidak ditemukan:", exc)


def pindai_berkas(folder, ekstensi):
    """Pindai berkas tanpa duplikasi.

    Di Windows, glob tidak membedakan huruf besar/kecil, sehingga pola
    '*.TIF' dan '*.tif' mengembalikan berkas yang sama. Fungsi ini
    menghilangkan duplikat berdasarkan path yang sudah dinormalkan.
    """
    ditemukan = {}
    for pola in ekstensi:
        for f in folder.glob(pola):
            if f.is_file():
                ditemukan[str(f.resolve()).lower()] = f
    return [ditemukan[k] for k in sorted(ditemukan)]


berkas_landsat = pindai_berkas(DIR_RAW / "landsat", ["*.TIF", "*.tif", "*.TIFF"])
berkas_era5 = pindai_berkas(DIR_RAW / "era5", ["*.nc", "*.nc4", "*.NC"])

print(f"\nBerkas Landsat : {len(berkas_landsat)}")
for b in berkas_landsat[:10]:
    print("   ", b.name, f"({b.stat().st_size/1e6:.1f} MB)")

print(f"\nBerkas ERA5    : {len(berkas_era5)}")
for b in berkas_era5[:10]:
    print("   ", b.name, f"({b.stat().st_size/1e6:.1f} MB)")

if not berkas_landsat and not berkas_era5:
    print("\nBelum ada berkas lokal. Jalankan sel akuisisi, atau unggah")
    print("berkas manual melalui GUI (start.bat -> Upload Manual).")
'''))

cells.append(code(r'''
# ============================================
# CELL 15 - VALIDASI BERKAS LOKAL
# ============================================

if VALIDATOR_TERSEDIA and berkas_landsat:
    print("=" * 70)
    print("VALIDASI LANDSAT")
    print("=" * 70)
    laporan_landsat = []
    for b in berkas_landsat:
        rep = validate_landsat_upload(str(b))
        laporan_landsat.append(rep)
        status = "OK" if rep.usable else "GAGAL"
        print(f"\n{b.name}")
        print(f"  Status   : {status}")
        print(f"  Error    : {len(rep.errors)} | Peringatan: {len(rep.warnings)}")
        if "java_overlap" in rep.summary:
            print(f"  Cakupan Jawa: {rep.summary['java_overlap']*100:.1f}%")
        for f in rep.errors:
            print(f"  [ERROR] {f.title}")
        for f in rep.warnings:
            print(f"  [PERINGATAN] {f.title}")
else:
    print("Tidak ada berkas Landsat untuk divalidasi.")
'''))

cells.append(code(r'''
# ============================================
# CELL 16 - VALIDASI PASANGAN LANDSAT + ERA5
# ============================================

if VALIDATOR_TERSEDIA and berkas_landsat and berkas_era5:
    print("=" * 70)
    print("PEMERIKSAAN PASANGAN LANDSAT + ERA5")
    print("=" * 70)

    rep_l = validate_landsat_upload(str(berkas_landsat[0]))
    rep_e = validate_era5_upload(str(berkas_era5[0]))

    # Tanggal diambil dari nama berkas Landsat bila mengikuti pola produk.
    nama = berkas_landsat[0].stem
    bagian = nama.split("_")
    tgl_l = None
    for p in bagian:
        if len(p) == 8 and p.isdigit():
            tgl_l = f"{p[:4]}-{p[4:6]}-{p[6:8]}"
            break

    tgl_e = rep_e.summary.get("time_start", "")[:10] or None

    print(f"  Tanggal Landsat : {tgl_l}")
    print(f"  Periode ERA5    : {rep_e.summary.get('time_start')} .. "
          f"{rep_e.summary.get('time_end')}")

    pasangan = validate_pairing(rep_l, rep_e, tgl_l, tgl_e)
    print(f"\n  Status  : {'SIAP' if pasangan.usable else 'BELUM SIAP'}")
    for f in pasangan.findings:
        tanda = {"error": "[ERROR]", "warning": "[PERINGATAN]",
                 "info": "[INFO]"}[f.level]
        print(f"  {tanda} {f.title}")
        print(f"           {f.detail}")

    # Simpan laporan
    with open(DIR_META / "laporan_validasi.json", "w") as f:
        json.dump({
            "landsat": rep_l.as_dict(),
            "era5": rep_e.as_dict(),
            "pasangan": pasangan.as_dict(),
        }, f, indent=2, default=str)
    print("\nLaporan validasi disimpan:", DIR_META / "laporan_validasi.json")
else:
    print("Berkas belum lengkap untuk diperiksa.")
'''))

# ============================================================
# 9. EDA
# ============================================================
cells.append(md(r'''
## 8. Eksplorasi Data Awal

Sebelum data dipakai, kita perlu memahami isinya: sebaran suhu, jumlah piksel
valid, dan berapa banyak data yang hilang. Tahap ini memastikan tidak ada
nilai aneh (misalnya 0 Kelvin atau nilai fill) yang ikut masuk ke pelatihan.
'''))

cells.append(code(r'''
# ============================================
# CELL 17 - EKSPLORASI DATA LANDSAT
# ============================================

def baca_landsat_celsius(path):
    """Baca GeoTIFF Landsat dan konversi ke Celsius.

    Piksel tidak valid (nodata dan nilai di luar rentang wajar) ditandai NaN,
    bukan diganti nol, agar statistik tidak terdistorsi.
    """
    with rasterio.open(path) as src:
        dn = src.read(1)
        meta = {
            "crs": str(src.crs),
            "bounds": [src.bounds.left, src.bounds.bottom,
                       src.bounds.right, src.bounds.top],
            "shape": (src.height, src.width),
            "transform": src.transform,
            "nodata": src.nodata,
        }
        tags = dict(src.tags())

    skala = float(tags.get("SCALE_FACTOR", 0.00341802))
    offset = float(tags.get("ADD_OFFSET", 149.0))

    kelvin = dn.astype(np.float64) * skala + offset
    if meta["nodata"] is not None:
        kelvin = np.where(dn == meta["nodata"], np.nan, kelvin)
    celsius = kelvin - 273.15

    # Mask nilai di luar rentang suhu permukaan yang wajar
    wajar = np.isfinite(celsius) & (celsius >= -10) & (celsius <= 60)
    celsius = np.where(wajar, celsius, np.nan)

    meta["valid_fraction"] = float(np.count_nonzero(wajar) / dn.size)
    return celsius, meta


if berkas_landsat:
    celsius, meta_l = baca_landsat_celsius(str(berkas_landsat[0]))
    valid = np.isfinite(celsius)

    print("Berkas      :", berkas_landsat[0].name)
    print("Bentuk      :", celsius.shape)
    print("CRS         :", meta_l["crs"])
    print("Piksel valid: %.2f%%" % (meta_l["valid_fraction"] * 100))
    print("Suhu        : %.2f .. %.2f C" % (np.nanmin(celsius), np.nanmax(celsius)))
    print("Rata-rata   : %.2f C" % np.nanmean(celsius))
    print("Simpangan   : %.2f C" % np.nanstd(celsius))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

    im = ax[0].imshow(celsius, cmap="RdYlBu_r")
    plt.colorbar(im, ax=ax[0], label="Suhu (C)")
    ax[0].set_title("Suhu Permukaan")
    ax[0].set_xlabel("Kolom")
    ax[0].set_ylabel("Baris")

    ax[1].imshow(valid, cmap="viridis")
    ax[1].set_title(f"Mask Valid ({meta_l['valid_fraction']*100:.1f}%)")
    ax[1].set_xlabel("Kolom")

    ax[2].hist(celsius[valid].ravel(), bins=60, color="steelblue",
               edgecolor="black", alpha=0.8)
    ax[2].set_title("Sebaran Suhu")
    ax[2].set_xlabel("Suhu (C)")
    ax[2].set_ylabel("Frekuensi")

    plt.suptitle("Eksplorasi Data Landsat — " + berkas_landsat[0].name[:40])
    plt.tight_layout()
    plt.savefig(DIR_FIG / "02_eda_landsat.png", bbox_inches="tight")
    plt.show()
else:
    print("Tidak ada berkas Landsat. Sel ini dilewati.")
'''))

cells.append(code(r'''
# ============================================
# CELL 18 - EKSPLORASI DATA ERA5
# ============================================

if berkas_era5:
    ds = xr.open_dataset(berkas_era5[0])
    nama_var = "t2m" if "t2m" in ds.data_vars else list(ds.data_vars)[0]
    data = ds[nama_var]

    print("Berkas     :", berkas_era5[0].name)
    print("Variabel   :", nama_var)
    print("Bentuk     :", data.shape)
    print("Dimensi    :", list(data.dims))
    print("Satuan     :", data.attrs.get("units", "tidak tercatat"))

    nilai = data.values
    celsius_e5 = nilai - 273.15 if float(np.nanmax(nilai)) > 100 else nilai

    print("Suhu       : %.2f .. %.2f C" % (np.nanmin(celsius_e5),
                                            np.nanmax(celsius_e5)))
    print("Rata-rata  : %.2f C" % np.nanmean(celsius_e5))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))

    cuplikan = celsius_e5[0] if celsius_e5.ndim == 3 else celsius_e5
    im = ax[0].imshow(cuplikan, cmap="RdYlBu_r")
    plt.colorbar(im, ax=ax[0], label="Suhu (C)")
    ax[0].set_title("ERA5 — Langkah Waktu Pertama")
    ax[0].set_xlabel("Kolom (grid kasar)")
    ax[0].set_ylabel("Baris (grid kasar)")

    ax[1].hist(celsius_e5.ravel(), bins=40, color="darkorange",
               edgecolor="black", alpha=0.8)
    ax[1].set_title("Sebaran Suhu ERA5")
    ax[1].set_xlabel("Suhu (C)")
    ax[1].set_ylabel("Frekuensi")

    plt.suptitle("Eksplorasi Data ERA5")
    plt.tight_layout()
    plt.savefig(DIR_FIG / "03_eda_era5.png", bbox_inches="tight")
    plt.show()

    ds.close()
else:
    print("Tidak ada berkas ERA5. Sel ini dilewati.")
'''))

# ============================================================
# 10. PREPROCESSING & DATASET
# ============================================================
cells.append(md(r'''
## 9. Preprocessing dan Pembentukan Dataset

### 9.1 Degradasi sintetis

Target pelatihan dibentuk dengan **degradasi sintetis**:

1. Citra Landsat dianggap sebagai acuan (HR).
2. HR diturunkan menjadi LR dengan faktor 4.
3. LR dinaikkan kembali secara bicubic menjadi basis.
4. Model belajar menambahkan koreksi terhadap basis tersebut.

### 9.2 Mengapa cara ini dipakai

Protokol ini dipakai karena tidak tersedia observasi termal independen
beresolusi lebih tinggi sebagai acuan. Konsekuensinya, hasil penelitian ini
harus disebut sebagai **rekonstruksi reduced-resolution**, bukan peningkatan
resolusi termal fisik.

### 9.3 Patch

Citra dipotong menjadi patch 64×64 dengan tumpang tindih. Hanya patch yang
cukup bersih (piksel valid di atas ambang) yang dipakai.
'''))

cells.append(code(r'''
# ============================================
# CELL 19 - FUNGSI DEGRADASI DAN PEMBENTUKAN PATCH
# ============================================

def normalisasi_minmax(arr):
    """Normalisasi ke [0, 1] memakai min/max dari data valid."""
    a = arr.astype(np.float32)
    lo, hi = np.nanmin(a), np.nanmax(a)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(a), (lo, hi)
    return np.clip((a - lo) / (hi - lo), 0, 1), (lo, hi)


def degradasi_sintetis(hr, scale=4):
    """Turunkan HR menjadi LR kecil.

    Hanya penurunan yang dilakukan di sini. Proses menaikkan kembali
    dilakukan saat dipakai (fungsi naikkan()), supaya baseline dan model
    benar-benar memakai LR kecil yang sama sebagai titik awal.

    Args:
        hr: Citra acuan (H, W) ternormalisasi.
        scale: Faktor penurunan.

    Returns:
        Citra LR berukuran (H/scale, W/scale).
    """
    h, w = hr.shape[:2]
    lr_h, lr_w = max(1, h // scale), max(1, w // scale)
    lr = resize(hr, (lr_h, lr_w), order=1,
                anti_aliasing=True, preserve_range=True)
    return lr.astype(np.float32)


def naikkan(lr, target, metode="bicubic"):
    """Naikkan citra LR ke ukuran target.

    metode: 'nearest' (order 0), 'bilinear' (order 1), 'bicubic' (order 3).
    """
    order = {"nearest": 0, "bilinear": 1, "bicubic": 3}[metode]
    return resize(lr, target, order=order, preserve_range=True,
                  anti_aliasing=False).astype(np.float32)


def buat_patch(hr_norm, lr_kecil, ukuran=64, stride=32, min_valid=0.8):
    """Potong citra menjadi patch berpasangan (target HR, LR kecil).

    Args:
        hr_norm: Citra acuan ternormalisasi (H, W).
        lr_kecil: Citra LR hasil degradasi, ukuran 1/scale dari hr_norm.
        ukuran: Ukuran patch pada grid HR.
        stride: Langkah pergeseran patch.
        min_valid: Ambang minimum proporsi piksel bernilai > 0.

    Returns:
        (target, lr) dengan bentuk (N, 1, ukuran, ukuran) dan
        (N, 1, ukuran/scale, ukuran/scale).
    """
    h, w = hr_norm.shape
    scale = max(1, h // lr_kecil.shape[0])
    ukuran_lr = max(1, ukuran // scale)

    target, masukan = [], []

    for i in range(0, h - ukuran + 1, stride):
        for j in range(0, w - ukuran + 1, stride):
            pot_hr = hr_norm[i:i+ukuran, j:j+ukuran]

            # Lewati patch yang terlalu banyak piksel tidak valid
            if np.count_nonzero(pot_hr > 0) / pot_hr.size < min_valid:
                continue

            # Ambil padanan LR-nya pada grid kecil
            li, lj = i // scale, j // scale
            pot_lr = lr_kecil[li:li+ukuran_lr, lj:lj+ukuran_lr]

            if pot_lr.shape != (ukuran_lr, ukuran_lr):
                continue

            target.append(pot_hr[None, :, :])
            masukan.append(pot_lr[None, :, :])

    if not target:
        return (np.empty((0, 1, ukuran, ukuran), np.float32),
                np.empty((0, 1, ukuran_lr, ukuran_lr), np.float32))

    return (np.stack(target).astype(np.float32),
            np.stack(masukan).astype(np.float32))


def susun_masukan(lr_kecil, target_ukuran, n_kanal=2):
    """Susun tensor masukan model dari LR kecil.

    Kanal 0 selalu basis bicubic, karena arsitektur memakai kanal ini
    sebagai acuan. Kanal 1 (bila diminta) adalah basis nearest, yang
    memberi sudut pandang interpolasi berbeda.
    """
    basis = naikkan(lr_kecil, target_ukuran, "bicubic")
    if n_kanal == 1:
        return basis[None, :, :]
    nearest = naikkan(lr_kecil, target_ukuran, "nearest")
    return np.stack([basis, nearest], axis=0)


print("Fungsi degradasi dan pembentukan patch siap.")
'''))

cells.append(code(r'''
# ============================================
# CELL 20 - UJI FUNGSI PADA SATU BERKAS
# ============================================

if berkas_landsat:
    hr_norm, (lo, hi) = normalisasi_minmax(celsius)
    lr_kecil = degradasi_sintetis(hr_norm, KONFIG["scale_factor"])
    basis_bicubic = naikkan(lr_kecil, hr_norm.shape, "bicubic")

    print("Citra asli (HR)   :", hr_norm.shape)
    print("LR setelah degradasi:", lr_kecil.shape)
    print("Basis bicubic     :", basis_bicubic.shape)
    print("Rentang suhu      : %.2f .. %.2f C" % (lo, hi))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

    ax[0].imshow(lr_kecil, cmap="RdYlBu_r")
    ax[0].set_title(f"LR setelah degradasi\n{lr_kecil.shape[0]}x{lr_kecil.shape[1]} px")

    ax[1].imshow(basis_bicubic, cmap="RdYlBu_r")
    ax[1].set_title(f"Basis bicubic\n{basis_bicubic.shape[0]}x{basis_bicubic.shape[1]} px")

    ax[2].imshow(hr_norm, cmap="RdYlBu_r")
    ax[2].set_title(f"Target (HR)\n{hr_norm.shape[0]}x{hr_norm.shape[1]} px")

    for a in ax:
        a.set_xticks([]); a.set_yticks([])

    plt.suptitle("Alur Degradasi Sintetis - faktor 4")
    plt.tight_layout()
    plt.savefig(DIR_FIG / "04_degradasi_sintetis.png", bbox_inches="tight")
    plt.show()

    # Contoh patch
    p_hr, p_lr = buat_patch(hr_norm, lr_kecil,
                            KONFIG["ukuran_patch"], KONFIG["stride_patch"])
    print(f"\nJumlah patch dari satu berkas: {len(p_hr)}")
    print(f"  Bentuk target : {p_hr.shape}")
    print(f"  Bentuk LR     : {p_lr.shape}")

    if len(p_lr):
        print(f"  Patch LR kecil {p_lr.shape[-1]}x{p_lr.shape[-1]} -> "
              f"target {p_hr.shape[-1]}x{p_hr.shape[-1]} (faktor "
              f"{p_hr.shape[-1]//p_lr.shape[-1]})")
else:
    print("Tidak ada berkas Landsat. Sel ini dilewati.")
'''))

cells.append(code(r'''
# ============================================
# CELL 21 - BANGUN DATASET PER KELOMPOK TAHUN
# ============================================

def tahun_berkas(path):
    """Ambil tahun akuisisi dari nama berkas Landsat (pola YYYYMMDD)."""
    for bagian in path.stem.split("_"):
        if len(bagian) == 8 and bagian.isdigit():
            return int(bagian[:4])
    return None


def kelompok_tahun(tahun):
    """Petakan tahun ke kelompok data."""
    if tahun is None:
        return None
    if tahun in (2022, 2023):
        return "train"
    if tahun == 2024:
        return "validasi"
    if tahun == 2025:
        return "dev_test"
    if tahun >= 2026:
        return "blind_test"
    return None


def bangun_dataset_kelompok(daftar_berkas):
    """Bentuk patch (HR, LR kecil) untuk satu kelompok berkas."""
    semua_hr, semua_lr, catatan = [], [], []

    for b in daftar_berkas:
        try:
            cels, meta_b = baca_landsat_celsius(str(b))
        except Exception as exc:
            print(f"    lewati {b.name[:40]}: {exc}")
            continue

        if meta_b["valid_fraction"] < KONFIG["min_valid_fraction"]:
            print(f"    lewati {b.name[:40]}: piksel valid "
                  f"{meta_b['valid_fraction']*100:.1f}% < "
                  f"{KONFIG['min_valid_fraction']*100:.0f}%")
            continue

        # NaN diganti nilai tengah agar degradasi tidak menghasilkan artefak
        tengah = np.nanmedian(cels)
        bersih = np.where(np.isfinite(cels), cels, tengah)

        norm, _ = normalisasi_minmax(bersih)
        lr_kecil = degradasi_sintetis(norm, KONFIG["scale_factor"])
        p_hr, p_lr = buat_patch(norm, lr_kecil,
                                KONFIG["ukuran_patch"], KONFIG["stride_patch"],
                                KONFIG["min_valid_fraction"])

        if len(p_hr) == 0:
            print(f"    lewati {b.name[:40]}: tidak ada patch valid")
            continue

        semua_hr.append(p_hr)
        semua_lr.append(p_lr)
        catatan.append({
            "berkas": b.name,
            "tahun": tahun_berkas(b),
            "jumlah_patch": len(p_hr),
            "valid_fraction": round(meta_b["valid_fraction"], 4),
            "suhu_min_c": round(float(np.nanmin(cels)), 2),
            "suhu_max_c": round(float(np.nanmax(cels)), 2),
        })
        print(f"    {b.name[:42]:44} {len(p_hr):5} patch")

    if not semua_hr:
        v = KONFIG["ukuran_patch"]
        vl = max(1, v // KONFIG["scale_factor"])
        return (np.empty((0, 1, v, v), np.float32),
                np.empty((0, 1, vl, vl), np.float32), pd.DataFrame())

    return (np.concatenate(semua_hr), np.concatenate(semua_lr),
            pd.DataFrame(catatan))


# Susun berkas per kelompok tahun. Pembagian memakai tahun agar tidak
# terjadi kebocoran data: patch dari tanggal yang sama tidak muncul
# sekaligus di data latih dan data uji.
if berkas_landsat:
    berkas_kelompok = {"train": [], "validasi": [],
                       "dev_test": [], "blind_test": []}
    for b in berkas_landsat:
        k = kelompok_tahun(tahun_berkas(b))
        if k:
            berkas_kelompok[k].append(b)

    print("Berkas per kelompok tahun:")
    for nama, daftar in berkas_kelompok.items():
        tahun_list = sorted({tahun_berkas(x) for x in daftar})
        print(f"  {nama:11}: {len(daftar)} berkas {tahun_list}")

    DATA = {}
    catatan_semua = []
    for nama, daftar in berkas_kelompok.items():
        v = KONFIG["ukuran_patch"]
        vl = max(1, v // KONFIG["scale_factor"])
        if not daftar:
            DATA[nama] = (np.empty((0, 1, v, v), np.float32),
                          np.empty((0, 1, vl, vl), np.float32))
            continue
        print(f"\nMembentuk patch kelompok '{nama}':")
        hr_k, lr_k, cat_k = bangun_dataset_kelompok(daftar)
        DATA[nama] = (hr_k, lr_k)
        if len(cat_k):
            cat_k["kelompok"] = nama
            catatan_semua.append(cat_k)
        print(f"    -> {len(hr_k)} patch")

    if catatan_semua:
        df_patch = pd.concat(catatan_semua, ignore_index=True)
        df_patch.to_csv(DIR_META / "ringkasan_patch.csv", index=False)

    print("\n" + "=" * 70)
    print("RINGKASAN DATASET PER KELOMPOK")
    print("=" * 70)
    for nama, (hr_k, lr_k) in DATA.items():
        print(f"  {nama:11}: {len(hr_k):6} patch")
else:
    DATA = {}
    df_patch = pd.DataFrame()
    print("Tidak ada berkas Landsat. Sel ini dilewati.")
'''))

# ============================================================
# 11. SPLIT
# ============================================================
cells.append(md(r'''
## 10. Pembagian Data

Pembagian dilakukan berdasarkan **tahun** dan **wilayah**, bukan acak per
patch. Cara ini mencegah kebocoran data: patch dari tanggal yang sama tidak
muncul sekaligus di data latih dan data uji.

| Tahun | Peran |
|---|---|
| 2022–2023 | Latih |
| 2024 | Validasi (pemilihan model) |
| 2025 | Uji pengembangan (sudah dipakai di Colab) |
| 2026 | Uji buta (belum pernah dilihat) |

Data uji **hanya dipakai satu kali** di akhir, setelah model dipilih.
'''))

cells.append(code(r'''
# ============================================
# CELL 22 - PEMERIKSAAN PEMBAGIAN DATA
# ============================================

if DATA:
    print("=" * 70)
    print("PEMBAGIAN DATA BERDASARKAN TAHUN")
    print("=" * 70)
    print("  2022-2023 -> latih")
    print("  2024      -> validasi (pemilihan model)")
    print("  2025      -> uji pengembangan (sudah dipakai di Colab)")
    print("  2026      -> uji buta (belum pernah dilihat)")
    print()

    n_train = len(DATA["train"][0])
    n_val = len(DATA["validasi"][0])
    n_dev = len(DATA["dev_test"][0])
    n_blind = len(DATA["blind_test"][0])

    for nama, n in [("train", n_train), ("validasi", n_val),
                    ("dev_test", n_dev), ("blind_test", n_blind)]:
        tanda = "" if n else "  <- BELUM ADA DATA"
        print(f"  {nama:11}: {n:6} patch{tanda}")

    print()
    if n_train == 0:
        print("PERINGATAN PENTING:")
        print("  Data latih tahun 2022-2023 belum tersedia.")
        print("  Pelatihan berikutnya akan berjalan sebagai UJI COBA TEKNIS,")
        print("  bukan hasil penelitian. Hasilnya ditandai 'DRY RUN'.")
        print("  Untuk hasil yang sah, unduh scene Landsat tahun 2022-2024")
        print("  dari Earth Engine terlebih dahulu.")
    else:
        print("Data latih tersedia. Pelatihan dapat dijalankan secara sah.")

    if n_blind == 0:
        print("\nCatatan: data uji buta (2026) belum tersedia, sehingga")
        print("evaluasi akhir belum dapat dilakukan. Angka tidak akan dikarang.")
else:
    print("Dataset belum dibentuk.")
'''))

# ============================================================
# 12. BASELINE
# ============================================================
cells.append(md(r'''
## 11. Baseline Interpolasi

Sebelum menilai model, kita perlu acuan pembanding. Baseline yang dipakai:

1. **Nearest neighbor** — menyalin piksel terdekat.
2. **Bilinear** — interpolasi linear dua arah.
3. **Bicubic** — interpolasi kubik, biasanya paling halus.

Model deep learning harus dibandingkan dengan baseline ini. Bila model tidak
mengalahkan baseline, itu temuan yang harus dilaporkan apa adanya.
'''))

cells.append(code(r'''
# ============================================
# CELL 23 - BASELINE INTERPOLASI
# ============================================

# Baseline dihitung dari LR kecil (mis. 16x16) lalu dinaikkan ke ukuran
# target (64x64). Inilah yang membuat perbandingan bermakna: tanpa
# penurunan ini, ketiga metode akan menghasilkan angka identik karena
# yang dinaikkan sudah berukuran penuh.
if berkas_landsat:
    # Hitung ulang secara mandiri agar tidak bergantung pada sel EDA
    cels_b, meta_b = baca_landsat_celsius(str(berkas_landsat[0]))
    tengah_b = np.nanmedian(cels_b)
    bersih_b = np.where(np.isfinite(cels_b), cels_b, tengah_b)
    hr_norm, _ = normalisasi_minmax(bersih_b)
    lr_kecil = degradasi_sintetis(hr_norm, KONFIG["scale_factor"])
    ukuran = hr_norm.shape

    hasil = {
        "Nearest": naikkan(lr_kecil, ukuran, "nearest"),
        "Bilinear": naikkan(lr_kecil, ukuran, "bilinear"),
        "Bicubic": naikkan(lr_kecil, ukuran, "bicubic"),
    }

    # Tunjukkan bahwa ketiga metode kini benar-benar berbeda
    print("Perbedaan antar metode (selisih maksimum antar piksel):")
    kunci = list(hasil)
    for a in range(len(kunci)):
        for b in range(a + 1, len(kunci)):
            d = float(np.max(np.abs(hasil[kunci[a]] - hasil[kunci[b]])))
            print(f"  {kunci[a]:9} vs {kunci[b]:9}: {d:.6f}")
    print()

    fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))
    ax[0].imshow(hr_norm, cmap="RdYlBu_r")
    ax[0].set_title("Target (HR)")
    for i, (nama, img) in enumerate(hasil.items(), start=1):
        ax[i].imshow(img, cmap="RdYlBu_r")
        ax[i].set_title(nama)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    plt.suptitle("Perbandingan Baseline Interpolasi")
    plt.tight_layout()
    plt.savefig(DIR_FIG / "05_baseline.png", bbox_inches="tight")
    plt.show()
else:
    print("Tidak ada berkas Landsat. Sel ini dilewati.")
'''))

# ============================================================
# 13. MODEL
# ============================================================
cells.append(md(r'''
## 12. Model Residual CNN

Model memakai **residual learning**: alih-alih memprediksi citra penuh, model
memprediksi **koreksi kecil** yang ditambahkan ke basis bicubic.

Bagian terpenting: **residual head diinisialisasi nol**. Akibatnya pada awal
pelatihan output model sama persis dengan bicubic, lalu model belajar
menambahkan koreksi. Cara ini mencegah keruntuhan model seperti yang terjadi
pada eksperimen awal di Colab.

```
masukan (4 kanal) → Conv 64 → 8 x ResidualBlock → Conv 1 (zero-init)
                  → residual_scale * tanh(.) → ditambah basis bicubic
```
'''))

cells.append(code(r'''
# ============================================
# CELL 24 - DEFINISI MODEL
# ============================================

class ResidualBlock(nn.Module):
    """Dua konvolusi 3x3 dengan koneksi pintas."""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        nn.init.kaiming_normal_(self.conv1.weight, nonlinearity="relu")
        nn.init.kaiming_normal_(self.conv2.weight, nonlinearity="relu")
        nn.init.zeros_(self.conv1.bias)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x):
        identitas = x
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        return self.relu(out + identitas)


class ResidualThermalSR(nn.Module):
    """Jaringan residual untuk rekonstruksi citra termal."""

    def __init__(self, in_channels=4, num_blocks=8, features=64,
                 residual_scale=0.06):
        super().__init__()
        self.in_channels = in_channels
        self.residual_scale = residual_scale

        self.head = nn.Conv2d(in_channels, features, 3, padding=1)
        nn.init.kaiming_normal_(self.head.weight, nonlinearity="relu")
        nn.init.zeros_(self.head.bias)

        self.blocks = nn.Sequential(
            *[ResidualBlock(features) for _ in range(num_blocks)])

        # Residual head sengaja NOL supaya output awal = bicubic
        self.residual_head = nn.Conv2d(features, 1, 3, padding=1)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)

    def forward(self, x):
        basis = x[:, 0:1, :, :]
        fitur = F.relu(self.head(x))
        fitur = self.blocks(fitur)
        mentah = self.residual_head(fitur)
        residual = self.residual_scale * torch.tanh(mentah)
        return torch.clamp(basis + residual, 0.0, 1.0)


class ThermalSRLoss(nn.Module):
    """Kerugian gabungan: MAE + MSE + kemiripan gradien."""

    def __init__(self, w_mae=0.60, w_mse=0.20, w_grad=0.20):
        super().__init__()
        self.w_mae, self.w_mse, self.w_grad = w_mae, w_mse, w_grad

    @staticmethod
    def _sobel(x):
        kx = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]],
                          dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
        ky = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]],
                          dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
        gx = F.conv2d(x, kx, padding=1)
        gy = F.conv2d(x, ky, padding=1)
        return torch.sqrt(gx**2 + gy**2 + 1e-6)

    def forward(self, pred, target):
        mae = F.l1_loss(pred, target)
        mse = F.mse_loss(pred, target)
        grad = F.l1_loss(self._sobel(pred), self._sobel(target))
        return self.w_mae * mae + self.w_mse * mse + self.w_grad * grad


MODEL = ResidualThermalSR(**KONFIG["model"]).to(DEVICE)
n_param = sum(p.numel() for p in MODEL.parameters() if p.requires_grad)

print("Model          : ResidualThermalSR")
print("Jumlah parameter: %s" % f"{n_param:,}")
print("Perangkat      :", DEVICE)

# Verifikasi sifat zero-init: output awal harus sama dengan basis bicubic
uji = torch.rand(2, KONFIG["model"]["in_channels"], 32, 32, device=DEVICE)
with torch.no_grad():
    keluaran = MODEL(uji)
    basis = torch.clamp(uji[:, 0:1], 0, 1)

selisih = float((keluaran - basis).abs().max())
print(f"\nSelisih output awal vs basis bicubic: {selisih:.2e}")
print("Zero-init berfungsi." if selisih < 1e-6 else "PERIKSA: seharusnya mendekati nol.")
'''))

# ============================================================
# 14. DATASET TORCH
# ============================================================
cells.append(md(r'''
## 13. Dataset dan DataLoader

Kelas Dataset ini menyajikan patch berpasangan (masukan, target) ke proses
pelatihan. Augmentasi yang dipakai hanya pencerminan, karena citra termal
tidak boleh dirotasi sembarang tanpa pertimbangan orientasi medan.
'''))

cells.append(code(r'''
# ============================================
# CELL 25 - DATASET PYTORCH
# ============================================

class PatchThermalDataset(Dataset):
    """Dataset patch untuk super-resolution citra termal."""

    def __init__(self, masukan, target, augmentasi=False):
        self.masukan = masukan
        self.target = target
        self.augmentasi = augmentasi

    def __len__(self):
        return len(self.target)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.masukan[idx])
        y = torch.from_numpy(self.target[idx])

        if self.augmentasi:
            if random.random() < 0.5:
                x = torch.flip(x, dims=[2])
                y = torch.flip(y, dims=[2])
            if random.random() < 0.5:
                x = torch.flip(x, dims=[1])
                y = torch.flip(y, dims=[1])

        return x, y


print("Kelas PatchThermalDataset siap.")
'''))

# ============================================================
# 15. TRAINING
# ============================================================
cells.append(md(r'''
## 14. Pelatihan Model

Prosedur pelatihan mengikuti kaidah yang benar:

1. Model dipilih berdasarkan **data validasi**, bukan data uji.
2. Ada **early stopping**: pelatihan berhenti bila validasi tidak membaik.
3. Checkpoint terbaik disimpan berdasarkan kerugian validasi.
4. Data uji **tidak disentuh** selama pelatihan.

Bila jumlah data masih sedikit, pelatihan tetap berjalan tetapi hasilnya
harus ditafsirkan dengan hati-hati.
'''))

cells.append(code(r'''
# ============================================
# CELL 26 - FUNGSI PELATIHAN
# ============================================

def latih_model(model, loader_latih, loader_val, konf, device,
                direktori_simpan):
    """Latih model dengan early stopping dan simpan checkpoint terbaik."""
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=konf["learning_rate"])
    kriteria = ThermalSRLoss(konf["w_mae"], konf["w_mse"], konf["w_grad"])
    penjadwal = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5)

    riwayat = {"epoch": [], "loss_latih": [], "loss_val": [],
               "mae_val": [], "rmse_val": []}
    terbaik = float("inf")
    sabar = 0

    for epoch in range(1, konf["epochs"] + 1):
        # --- Pelatihan ---
        model.train()
        total = 0.0
        for x, y in loader_latih:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = kriteria(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item()
        loss_latih = total / max(len(loader_latih), 1)

        # --- Validasi ---
        model.eval()
        total_val, mae_val, se_val = 0.0, 0.0, 0.0
        with torch.no_grad():
            for x, y in loader_val:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                total_val += kriteria(pred, y).item()
                mae_val += F.l1_loss(pred, y).item()
                se_val += F.mse_loss(pred, y).item()
        n_val = max(len(loader_val), 1)
        loss_val = total_val / n_val
        mae_val /= n_val
        rmse_val = float(np.sqrt(se_val / n_val))

        riwayat["epoch"].append(epoch)
        riwayat["loss_latih"].append(loss_latih)
        riwayat["loss_val"].append(loss_val)
        riwayat["mae_val"].append(mae_val)
        riwayat["rmse_val"].append(rmse_val)

        penjadwal.step(loss_val)

        tanda = ""
        if loss_val < terbaik:
            terbaik = loss_val
            sabar = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "loss_val": loss_val,
                "konfigurasi": konf,
            }, os.path.join(direktori_simpan, "best_model.pth"))
            tanda = "  <- terbaik"
        else:
            sabar += 1

        if epoch % 5 == 0 or tanda:
            print(f"Epoch {epoch:3d}/{konf['epochs']} | "
                  f"latih {loss_latih:.5f} | val {loss_val:.5f} | "
                  f"MAE {mae_val:.5f} | RMSE {rmse_val:.5f}{tanda}")

        if sabar >= konf["patience"]:
            print(f"\nEarly stopping pada epoch {epoch} "
                  f"(tidak membaik {konf['patience']} epoch).")
            break

    # Muat kembali bobot terbaik
    ckpt = torch.load(os.path.join(direktori_simpan, "best_model.pth"),
                      map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"\nBobot terbaik dimuat dari epoch {ckpt['epoch']} "
          f"(loss val {ckpt['loss_val']:.5f})")

    return model, pd.DataFrame(riwayat)


print("Fungsi pelatihan siap.")
'''))

cells.append(code(r'''
# ============================================
# CELL 27 - JALANKAN PELATIHAN
# ============================================

X_train_hr, X_train_lr = DATA.get("train", (np.empty((0,)), np.empty((0,))))
X_val_hr, X_val_lr = DATA.get("validasi", (np.empty((0,)), np.empty((0,))))

# Bila data latih belum ada, jangan mengarang hasil. Pelatihan dijalankan
# sebagai uji teknis memakai kelompok yang tersedia, dan hasilnya ditandai
# DRY RUN agar tidak disalahartikan sebagai hasil penelitian.
DRY_RUN = len(X_train_hr) == 0

if DRY_RUN:
    kandidat = [k for k in ("dev_test", "blind_test")
                if len(DATA.get(k, (np.empty((0,)),))[0]) > 0]
    if kandidat:
        sumber = kandidat[0]
        X_train_hr, X_train_lr = DATA[sumber]
        print("PERINGATAN: data latih 2022-2023 belum ada.")
        print(f"Pelatihan dijalankan sebagai UJI TEKNIS memakai '{sumber}'.")
        print("Hasil ini BUKAN hasil penelitian dan ditandai DRY RUN.")
    else:
        print("Tidak ada data sama sekali. Pelatihan dilewati.")
        X_train_hr = np.empty((0,))

if len(X_train_hr) > 0:
    print(f"\nJumlah patch untuk pelatihan: {len(X_train_hr)}")

    if len(X_train_hr) < 50:
        print("PERINGATAN: jumlah patch sangat sedikit, hasil belum stabil.")

    # Bagi menjadi latih dan validasi. Bila data validasi tersedia dari
    # tahun terpisah, pakai itu. Bila tidak, bagi acak dari data latih.
    if len(X_val_hr) > 0:
        print(f"Validasi memakai tahun terpisah: {len(X_val_hr)} patch")
    else:
        idx = np.random.permutation(len(X_train_hr))
        n_val = max(1, int(0.2 * len(X_train_hr)))
        idx_val, idx_latih = idx[:n_val], idx[n_val:]
        X_val_hr, X_val_lr = X_train_hr[idx_val], X_train_lr[idx_val]
        X_train_hr, X_train_lr = X_train_hr[idx_latih], X_train_lr[idx_latih]
        print(f"Validasi dibagi acak dari data latih: {len(X_val_hr)} patch")

    # Susun tensor masukan model (kanal 0 bicubic, kanal 1 nearest)
    def susun_batch(lr_batch):
        return np.stack([
            susun_masukan(lr_batch[i, 0], X_train_hr.shape[-2:],
                          KONFIG["model"]["in_channels"])
            for i in range(len(lr_batch))
        ])

    X_train_in = susun_batch(X_train_lr)
    X_val_in = susun_batch(X_val_lr)

    ds_latih = PatchThermalDataset(X_train_in, X_train_hr, augmentasi=True)
    ds_val = PatchThermalDataset(X_val_in, X_val_hr, augmentasi=False)

    loader_latih = DataLoader(ds_latih,
                              batch_size=KONFIG["training"]["batch_size"],
                              shuffle=True, num_workers=0, pin_memory=True)
    loader_val = DataLoader(ds_val,
                            batch_size=KONFIG["training"]["batch_size"],
                            shuffle=False, num_workers=0, pin_memory=True)

    print(f"  Bentuk masukan model : {X_train_in.shape[1:]}")
    print(f"  Patch latih          : {len(ds_latih)}")
    print(f"  Patch validasi       : {len(ds_val)}")
    print(f"  Batch size           : {KONFIG['training']['batch_size']}")
    print(f"  Epoch maksimum       : {KONFIG['training']['epochs']}")

    MODEL, riwayat = latih_model(MODEL, loader_latih, loader_val,
                                 KONFIG["training"], DEVICE, str(DIR_MODEL))

    riwayat["dry_run"] = DRY_RUN
    riwayat.to_csv(DIR_METRIK / "riwayat_pelatihan.csv", index=False)
    print("\nRiwayat pelatihan disimpan:",
          DIR_METRIK / "riwayat_pelatihan.csv")

    if DRY_RUN:
        print("\nCatatan: hasil di atas adalah UJI TEKNIS (DRY RUN),")
        print("bukan hasil penelitian. Unduh data 2022-2024 untuk hasil sah.")
else:
    print("Tidak ada data untuk dilatih.")
'''))

cells.append(code(r'''
# ============================================
# CELL 28 - KURVA PELATIHAN
# ============================================

if 'riwayat' in dir() and len(riwayat):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))

    ax[0].plot(riwayat["epoch"], riwayat["loss_latih"], label="Latih")
    ax[0].plot(riwayat["epoch"], riwayat["loss_val"], label="Validasi")
    ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Kerugian")
    ax[0].set_title("Kerugian Pelatihan dan Validasi")
    ax[0].legend()

    ax[1].plot(riwayat["epoch"], riwayat["mae_val"], color="darkorange")
    ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("MAE")
    ax[1].set_title("MAE Validasi")

    ax[2].plot(riwayat["epoch"], riwayat["rmse_val"], color="crimson")
    ax[2].set_xlabel("Epoch"); ax[2].set_ylabel("RMSE")
    ax[2].set_title("RMSE Validasi")

    plt.suptitle("Riwayat Pelatihan Model")
    plt.tight_layout()
    plt.savefig(DIR_FIG / "06_riwayat_pelatihan.png", bbox_inches="tight")
    plt.show()
else:
    print("Belum ada riwayat pelatihan.")
'''))

# ============================================================
# 16. EVALUASI
# ============================================================
cells.append(md(r'''
## 15. Evaluasi

Metrik utama adalah **MAE** dan **RMSE** dalam satuan Kelvin, karena keduanya
paling mudah ditafsirkan secara fisik: seberapa besar kesalahan suhu dalam
derajat. Metrik PSNR, SSIM, dan R² ditampilkan sebagai pelengkap.

Karena data yang dipakai sudah dinormalisasi, MAE dan RMSE juga dilaporkan
dalam bentuk ternormalisasi, lalu dikonversi ke Kelvin memakai rentang suhu
yang tercatat.
'''))

cells.append(code(r'''
# ============================================
# CELL 29 - FUNGSI METRIK
# ============================================

def hitung_metrik(pred, target, data_range=1.0):
    """Hitung MAE, RMSE, PSNR, SSIM, dan R2 pada piksel valid."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    valid = np.isfinite(pred) & np.isfinite(target)
    if pred.ndim == 3:
        valid = np.all(valid, axis=-1)
    if not np.any(valid):
        return {}

    selisih = (pred - target)[valid]
    mae = float(np.mean(np.abs(selisih)))
    rmse = float(np.sqrt(np.mean(selisih ** 2)))

    mse = float(np.mean(selisih ** 2))
    psnr = float("inf") if mse == 0 else float(10 * np.log10(data_range**2 / mse))

    try:
        ssim = float(structural_similarity(target, pred, data_range=data_range,
                                           channel_axis=-1 if pred.ndim == 3 else None))
    except TypeError:
        ssim = float(structural_similarity(target, pred, data_range=data_range,
                                           multichannel=(pred.ndim == 3)))

    y = target[valid]; p = pred[valid]
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {"MAE": mae, "RMSE": rmse, "PSNR": psnr, "SSIM": ssim, "R2": r2}


def evaluasi_metode(model, X_masukan, X_target, device, batch=16):
    """Jalankan model pada seluruh patch dan hitung metrik."""
    model.eval()
    prediksi = []
    with torch.no_grad():
        for i in range(0, len(X_masukan), batch):
            xb = torch.from_numpy(X_masukan[i:i+batch]).to(device)
            prediksi.append(model(xb).cpu().numpy())
    pred = np.concatenate(prediksi) if prediksi else np.empty((0,))
    return hitung_metrik(pred[:, 0], X_target[:, 0]), pred


print("Fungsi metrik siap.")
'''))

cells.append(code(r'''
# ============================================
# CELL 30 - PERBANDINGAN MODEL DENGAN BASELINE
# ============================================

# Pakai data validasi bila ada; bila tidak, pakai sebagian data latih.
if len(X_val_hr) > 0:
    Xe_hr, Xe_lr = X_val_hr, X_val_lr
    sumber_eval = "validasi"
else:
    n_eval = min(len(X_train_hr), 100)
    Xe_hr, Xe_lr = X_train_hr[:n_eval], X_train_lr[:n_eval]
    sumber_eval = "sebagian data latih (validasi belum tersedia)"

if len(Xe_hr) > 0:
    print(f"Evaluasi memakai {len(Xe_hr)} patch dari {sumber_eval}.\n")
    target_ukuran = Xe_hr.shape[-2:]
    n_kanal = KONFIG["model"]["in_channels"]

    hasil = {}

    # Baseline: naikkan LR kecil ke ukuran target
    for nama, metode in [("Nearest", "nearest"),
                         ("Bilinear", "bilinear"),
                         ("Bicubic", "bicubic")]:
        pred = np.stack([
            naikkan(Xe_lr[i, 0], target_ukuran, metode)[None, :, :]
            for i in range(len(Xe_lr))
        ])
        hasil[nama] = hitung_metrik(pred[:, 0], Xe_hr[:, 0])

    # Model: susun tensor masukan seperti saat pelatihan
    Xe_in = np.stack([
        susun_masukan(Xe_lr[i, 0], target_ukuran, n_kanal)
        for i in range(len(Xe_lr))
    ])
    metrik_model, _ = evaluasi_metode(MODEL, Xe_in, Xe_hr, DEVICE)
    hasil["Residual CNN"] = metrik_model

    df_hasil = pd.DataFrame(hasil).T
    df_hasil.index.name = "Metode"

    print("=" * 78)
    print(f"PERBANDINGAN METODE (data {sumber_eval})")
    if 'DRY_RUN' in dir() and DRY_RUN:
        print("STATUS: DRY RUN - bukan hasil penelitian")
    print("=" * 78)
    display(df_hasil.round(5))

    df_hasil.to_csv(DIR_METRIK / "perbandingan_metode.csv")
    print("\nHasil disimpan:", DIR_METRIK / "perbandingan_metode.csv")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for a, m in zip(ax, ["MAE", "RMSE", "SSIM"]):
        if m not in df_hasil.columns:
            continue
        nilai = df_hasil[m].values
        warna = ["steelblue"] * (len(nilai) - 1) + ["crimson"]
        a.bar(df_hasil.index, nilai, color=warna, edgecolor="black", alpha=0.85)
        a.set_title(m)
        a.tick_params(axis="x", rotation=20)
    plt.suptitle("Perbandingan Metrik antar Metode")
    plt.tight_layout()
    plt.savefig(DIR_FIG / "07_perbandingan_metrik.png", bbox_inches="tight")
    plt.show()
else:
    print("Tidak ada patch untuk dievaluasi.")
'''))

# ============================================================
# 17. VISUALISASI
# ============================================================
cells.append(md(r'''
## 16. Visualisasi Hasil

Angka metrik saja tidak cukup. Kita perlu melihat hasilnya secara visual:
apakah model benar-benar mempertajam detail, atau hanya menghaluskan gambar.
Sel ini juga menampilkan peta kesalahan agar terlihat bagian mana yang paling
sulit direkonstruksi.
'''))

cells.append(code(r'''
# ============================================
# CELL 31 - VISUALISASI HASIL DAN PETA KESALAHAN
# ============================================

if len(Xe_hr) > 0:
    n_contoh = min(3, len(Xe_hr))
    idx_contoh = np.random.choice(len(Xe_hr), n_contoh, replace=False)
    n_kanal = KONFIG["model"]["in_channels"]

    for k, i in enumerate(idx_contoh, 1):
        target = Xe_hr[i, 0]
        lr_kecil = Xe_lr[i, 0]
        basis = naikkan(lr_kecil, target.shape, "bicubic")

        xt = torch.from_numpy(
            susun_masukan(lr_kecil, target.shape, n_kanal)[None, ...]
        ).to(DEVICE)
        with torch.no_grad():
            hasil_model = MODEL(xt).cpu().numpy()[0, 0]

        fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))

        ax[0].imshow(basis, cmap="RdYlBu_r")
        ax[0].set_title("Masukan (basis bicubic)")

        ax[1].imshow(hasil_model, cmap="RdYlBu_r")
        ax[1].set_title("Hasil Model")

        ax[2].imshow(target, cmap="RdYlBu_r")
        ax[2].set_title("Target (HR)")

        err = np.abs(hasil_model - target)
        im = ax[3].imshow(err, cmap="magma")
        plt.colorbar(im, ax=ax[3], label="Selisih")
        ax[3].set_title(f"Peta Kesalahan\nMAE={np.mean(err):.4f}")

        for a in ax[:3]:
            a.set_xticks([]); a.set_yticks([])

        plt.suptitle(f"Contoh Hasil {k} - patch #{i}")
        plt.tight_layout()
        plt.savefig(DIR_FIG / f"08_hasil_contoh_{k}.png", bbox_inches="tight")
        plt.show()
else:
    print("Tidak ada patch untuk divisualisasikan.")
'''))

# ============================================================
# 18. ABLATION
# ============================================================
cells.append(md(r'''
## 17. Ablation: Thermal Saja vs Thermal + Data Pendamping

Pertanyaan penelitian ketiga menuntut pembuktian apakah data pendamping
(ERA5 dan indeks spektral) benar-benar memberi manfaat. Karena itu, kita
membandingkan dua konfigurasi masukan:

| Konfigurasi | Kanal |
|---|---|
| Thermal saja | basis bicubic + LR |
| Thermal + pendamping | basis + LR + kanal tambahan |

Bila konfigurasi tambahan tidak lebih baik, itu **temuan yang sah** dan harus
dilaporkan apa adanya, bukan disembunyikan.
'''))

cells.append(code(r'''
# ============================================
# CELL 32 - ABLATION KONFIGURASI MASUKAN
# ============================================

# Ablation membandingkan dua konfigurasi masukan:
#   - thermal saja : kanal 0 (basis bicubic) saja
#   - lengkap      : kanal 0 + kanal 1 (basis nearest)
#
# Kedua model dibangun dengan jumlah kanal yang sesuai, dan data masukan
# disusun dengan fungsi yang sama seperti pelatihan utama.

if len(X_train_hr) > 0:
    n_kanal_utama = KONFIG["model"]["in_channels"]
    dir_ablation = DIR_MODEL / "ablation_thermal"
    dir_ablation.mkdir(parents=True, exist_ok=True)
    target_ukuran = X_train_hr.shape[-2:]

    # --- Model thermal-saja (1 kanal) ---
    model_thermal = ResidualThermalSR(
        in_channels=1, num_blocks=KONFIG["model"]["num_blocks"],
        features=KONFIG["model"]["features"],
        residual_scale=KONFIG["model"]["residual_scale"]).to(DEVICE)

    X_th_latih = np.stack([susun_masukan(X_train_lr[i, 0], target_ukuran, 1)
                           for i in range(len(X_train_lr))])
    X_th_val = np.stack([susun_masukan(X_val_lr[i, 0], target_ukuran, 1)
                         for i in range(len(X_val_lr))])

    dl_latih = DataLoader(
        PatchThermalDataset(X_th_latih, X_train_hr, augmentasi=True),
        batch_size=KONFIG["training"]["batch_size"],
        shuffle=True, num_workers=0, pin_memory=True)
    dl_val = DataLoader(
        PatchThermalDataset(X_th_val, X_val_hr),
        batch_size=KONFIG["training"]["batch_size"],
        shuffle=False, num_workers=0, pin_memory=True)

    print("Melatih model thermal-saja (1 kanal) untuk ablation...")
    konf_ablasi = {**KONFIG["training"],
                   "epochs": min(30, KONFIG["training"]["epochs"])}
    model_thermal, _ = latih_model(model_thermal, dl_latih, dl_val,
                                   konf_ablasi, DEVICE, str(dir_ablation))

    m_th, _ = evaluasi_metode(model_thermal, X_th_val, X_val_hr, DEVICE)
    m_full, _ = evaluasi_metode(MODEL, X_val_in, X_val_hr, DEVICE)

    df_ablasi = pd.DataFrame({
        "Thermal saja (1 kanal)": m_th,
        f"Lengkap ({n_kanal_utama} kanal)": m_full,
    }).T
    df_ablasi.index.name = "Konfigurasi"

    print("\n" + "=" * 78)
    print("HASIL ABLATION (data validasi)")
    if 'DRY_RUN' in dir() and DRY_RUN:
        print("STATUS: DRY RUN - bukan hasil penelitian")
    print("=" * 78)
    display(df_ablasi.round(5))

    df_ablasi.to_csv(DIR_METRIK / "ablation_masukan.csv")

    # Simpulkan secara jujur, apa pun hasilnya
    selisih_mae = m_th["MAE"] - m_full["MAE"]
    print(f"\nSelisih MAE (thermal-saja dikurangi lengkap): {selisih_mae:+.5f}")
    if selisih_mae > 0:
        print("Kesimpulan: kanal tambahan memperbaiki MAE pada data ini.")
    elif selisih_mae < 0:
        print("Kesimpulan: kanal tambahan TIDAK memperbaiki MAE pada data ini.")
        print("Ini temuan yang sah dan harus dilaporkan apa adanya.")
    else:
        print("Kesimpulan: tidak ada perbedaan MAE pada data ini.")
else:
    print("Data latih belum tersedia. Ablation dilewati.")
'''))

# ============================================================
# 19. UJI BUTA
# ============================================================
cells.append(md(r'''
## 18. Evaluasi Akhir pada Data Uji

Data uji hanya dipakai **satu kali**, setelah seluruh keputusan model
ditetapkan. Ini menjaga agar hasil akhir benar-benar mencerminkan performa
model pada data yang belum pernah dilihat, bukan hasil pemilihan berulang.

Bila belum tersedia data uji tahun 2026, sel ini akan menjelaskannya dan
tidak mengarang angka.
'''))

cells.append(code(r'''
# ============================================
# CELL 33 - EVALUASI AKHIR DATA UJI BUTA
# ============================================

X_blind_hr, X_blind_lr = DATA.get("blind_test",
                                  (np.empty((0,)), np.empty((0,))))

if len(X_blind_hr) > 0:
    print(f"Patch uji buta (2026): {len(X_blind_hr)}")
    n_kanal = KONFIG["model"]["in_channels"]
    target_ukuran = X_blind_hr.shape[-2:]

    X_blind_in = np.stack([
        susun_masukan(X_blind_lr[i, 0], target_ukuran, n_kanal)
        for i in range(len(X_blind_lr))
    ])
    m_uji, _ = evaluasi_metode(MODEL, X_blind_in, X_blind_hr, DEVICE)

    print("\n" + "=" * 78)
    print("HASIL EVALUASI DATA UJI BUTA")
    if 'DRY_RUN' in dir() and DRY_RUN:
        print("STATUS: DRY RUN - model belum dilatih pada data yang sah")
    print("=" * 78)
    for k, v in m_uji.items():
        print(f"  {k:6}: {v:.5f}")

    with open(DIR_METRIK / "hasil_uji_buta.json", "w") as f:
        json.dump({
            "experiment_id": KONFIG["experiment_id"],
            "status": "DRY_RUN" if ('DRY_RUN' in dir() and DRY_RUN) else "SAH",
            "metrik": m_uji,
            "jumlah_patch": int(len(X_blind_hr)),
        }, f, indent=2)
    print("\nHasil disimpan:", DIR_METRIK / "hasil_uji_buta.json")
else:
    print("Belum ada berkas data uji buta (tahun 2026).")
    print("Hasil uji akhir belum dapat dihitung, dan tidak akan dikarang.")
    print("Unduh scene Landsat tahun 2026 untuk melengkapi evaluasi.")
'''))

# ============================================================
# 20. EKSPOR
# ============================================================
cells.append(md(r'''
## 19. Ekspor Artefak dan Verifikasi

Semua artefak penting disimpan dan dicatat checksum-nya. Tujuannya agar hasil
penelitian dapat diverifikasi ulang: bila checksum berubah, berarti berkas
telah berubah.
'''))

cells.append(code(r'''
# ============================================
# CELL 34 - EKSPOR ARTEFAK DAN CHECKSUM
# ============================================

def checksum(path, ukuran_blok=65536):
    """Hitung SHA-256 sebuah berkas."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(ukuran_blok), b""):
            h.update(blok)
    return h.hexdigest()


print("=" * 70)
print("ARTEFAK YANG DIHASILKAN")
print("=" * 70)

artefak = []
for folder in (DIR_MODEL, DIR_METRIK, DIR_FIG, DIR_META):
    if folder.exists():
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                artefak.append({
                    "berkas": str(p.relative_to(ROOT)),
                    "ukuran_kb": round(p.stat().st_size / 1024, 1),
                    "sha256": checksum(p)[:16] + "...",
                })

df_artefak = pd.DataFrame(artefak)
if len(df_artefak):
    display(df_artefak)
    df_artefak.to_csv(DIR_META / "daftar_artefak.csv", index=False)
    print(f"\nTotal artefak: {len(df_artefak)}")
    print("Daftar disimpan:", DIR_META / "daftar_artefak.csv")
else:
    print("Belum ada artefak.")
'''))

# ============================================================
# 21. KESIMPULAN
# ============================================================
cells.append(md(r'''
## 20. Kesimpulan dan Keterbatasan

### 20.1 Ringkasan

Notebook ini menjalankan pipeline lengkap: akuisisi data Pulau Jawa,
pencocokan temporal, pemeriksaan kualitas, preprocessing, pembentukan dataset,
baseline, pelatihan model residual, evaluasi, dan ekspor artefak.

### 20.2 Keterbatasan yang wajib dinyatakan

1. **Batas klaim.** Hasil ini adalah rekonstruksi reduced-resolution dengan
   degradasi sintetis. Bukan peningkatan resolusi termal fisik.
2. **Jumlah data.** Bila jumlah scene masih sedikit, model belum tentu
   menggeneralisasi ke wilayah atau musim lain.
3. **ERA5 kasar.** Resolusi ERA5 jauh lebih kasar daripada Landsat, sehingga
   perannya hanya sebagai konteks, bukan sumber detail.
4. **Awan tropis.** Indonesia sering berawan; banyak scene harus dibuang.
5. **Cakupan wilayah.** Model dilatih pada wilayah Pulau Jawa, sehingga klaim
   hanya berlaku untuk wilayah tersebut.

### 20.3 Langkah lanjutan

1. Menambah jumlah scene dari Earth Engine untuk memperkaya data latih.
2. Melengkapi data uji tahun 2026.
3. Mengulang pelatihan dengan beberapa seed untuk melihat kestabilan hasil.
4. Menyusun Bab III dan Bab IV berdasarkan pipeline di notebook ini.
'''))

cells.append(code(r'''
# ============================================
# CELL 35 - RINGKASAN AKHIR EKSPERIMEN
# ============================================

print("=" * 74)
print("RINGKASAN EKSPERIMEN", KONFIG["experiment_id"])
print("=" * 74)
print(f"Wilayah studi     : {KONFIG['wilayah_studi']}")
print(f"Periode           : 2022-2026")
print(f"Faktor skala      : {KONFIG['scale_factor']}")
print(f"Ukuran patch      : {KONFIG['ukuran_patch']} px")
print(f"Model             : Residual CNN ({n_param:,} parameter)")
print(f"Perangkat         : {DEVICE}")
print()
print("Berkas Landsat    :", len(berkas_landsat))
print("Berkas ERA5       :", len(berkas_era5))
if 'X_hr' in dir():
    print("Jumlah patch      :", len(X_hr))
if 'df_hasil' in dir():
    print("\nHasil perbandingan metrik:")
    print(df_hasil.round(4).to_string())
print()
print("Status metodologi : rekonstruksi reduced-resolution (degradasi sintetis)")
print("Batas klaim       : BUKAN peningkatan resolusi termal fisik")
print("=" * 74)
'''))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": "3.14"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

n_md = sum(1 for c in cells if c["cell_type"] == "markdown")
n_code = sum(1 for c in cells if c["cell_type"] == "code")
print(f"Notebook dibuat: {OUT}")
print(f"  Sel Markdown: {n_md}")
print(f"  Sel kode    : {n_code}")
print(f"  Total       : {len(cells)}")
