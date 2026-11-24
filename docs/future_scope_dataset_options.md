# Rancangan Opsi Dataset Masa Depan (FUTURE_SCOPE)

> Status dokumen: **FUTURE_SCOPE / PENDING_SUPERVISOR_APPROVAL**
> **Belum diimplementasikan.** Dokumen ini hanya rancangan arsitektur +
> kontrak modul, supaya implementasi nanti tidak mengganggu alur cloud masking.
>
> Batasan yang mengikat: jangan menyebut proses ini "scraping Google Earth" —
> yang dipakai adalah **Google Earth Engine API resmi**. Jangan memulai
> autentikasi GEE, mengirim data, membuat task ekspor, atau mengubah scope
> penelitian tanpa persetujuan pengguna/pembimbing.

## 1. Latar belakang

Ruang lingkup penelitian saat ini: **Pulau Jawa**, Landsat 9 C2 L2 `ST_B10`
(+ `QA_PIXEL`), periode 2023–2024, AOI 105,0–115,0° E / −9,0–−5,4° S.

Dua pilihan dataset diusulkan untuk pengembangan berikutnya. Keduanya adalah
perluasan dari scope Pulau Jawa, **bukan** metode penelitian final, dan tidak
mengubah cloud masking yang sudah berjalan.

## 2. Opsi 1 — Dataset dinamis dari Google Earth Engine

Alur yang diinginkan di GUI:

```
negara → provinsi → kota/kabupaten → kecamatan
        → periode tanggal → batas cloud cover → pencarian scene
        → pemilihan otomatis scene terbaik
```

### Kontrak modul (rancangan, belum ada implementasi)

```python
# backend/src/data/aoi_resolver.py            (FUTURE)
@dataclass(frozen=True)
class AdminBoundary:
    level: str            # "country" | "province" | "city" | "district"
    code: str             # kode resmi/versioned
    name: str
    source: str           # sumber resmi + versi, mis. "BPS 2023 v1"
    geometry_geojson: dict

def resolve_boundary(level: str, code: str) -> AdminBoundary: ...
def list_children(parent: AdminBoundary) -> list[AdminBoundary]: ...

# backend/src/data/scene_search.py            (FUTURE)
@dataclass(frozen=True)
class SceneQuery:
    boundary: AdminBoundary
    start_date: str
    end_date: str
    max_cloud_cover: float
    collections: tuple[str, ...]         # ("LANDSAT/LC09/C02/T1_L2", ...)

@dataclass(frozen=True)
class SceneCandidate:
    scene_id: str
    date: str
    cloud_cover: float
    valid_fraction_estimate: float | None   # dihitung dari QA_PIXEL, bukan tebakan

def search_scenes(q: SceneQuery) -> list[SceneCandidate]: ...
def pick_best(cands, rule: str = "max_valid_fraction") -> SceneCandidate: ...
```

Aturan:

* pencarian scene memakai **GEE API resmi** (`ee.ImageCollection.filterBounds`,
  `filterDate`, `filter(ee.Filter.lte("CLOUD_COVER", ...))`);
* pemilihan "scene terbaik" harus memakai **valid fraction dari `QA_PIXEL`**,
  bukan hanya metadata `CLOUD_COVER`;
* data batas administrasi **wajib** dari sumber resmi/tercatat dan *versioned*
  (kode + nama sumber disimpan di laporan ekspor);
* batas kecamatan → **FUTURE_SCOPE**; negara Indonesia → perluasan scope.

## 3. Opsi 2 — Dataset arsip Indonesia

* Memakai koleksi/arsip nasional yang sudah disiapkan (perlu daftar resmi
  penyedia + lisensi).
* Arsip tersedia ≠ seluruh Indonesia menjadi wilayah penelitian final.
* Wilayah studi tetap ditentukan dalam proposal yang disetujui pembimbing.

### Kontrak modul (rancangan)

```python
# backend/src/data/archive_catalog.py         (FUTURE)
@dataclass(frozen=True)
class ArchiveEntry:
    archive_id: str
    provider: str            # instansi/penyedia resmi
    license: str
    version: str
    path_or_uri: str
    qa_available: bool       # apakah QA_PIXEL/QA pendukung tersedia
    temporal_note: str       # jarak waktu antar-scene → menentukan boleh/tidaknya composite

def list_archive_entries(filter: dict) -> list[ArchiveEntry]: ...
def load_archive_scene(entry: ArchiveEntry, config: CloudMaskConfig): ...
```

Aturan: `load_archive_scene` **harus** melewati jalur cloud masking yang sama
(`build_landsat_c2_valid_mask`), dan bila `qa_available=False` hasilnya wajib
memakai status `usable_with_warning_no_qa`.

## 4. Yang TIDAK boleh dilakukan sekarang

1. Menjalankan autentikasi GEE atau task ekspor.
2. Mengunduh/mengirim data administrasi apa pun.
3. Mengubah scope penelitian (Jawa → Indonesia / kecamatan).
4. Menjadikan composite lintas-waktu sebagai ground truth tanpa label.
5. Menyebut proses ini "scraping".

## 5. Dampak ke dokumen lain

| Dokumen | Dampak |
|---|---|
| `docs/cloud_masking.md` | masking tetap satu-satunya jalur validasi piksel |
| `docs/decision_log.md` | DEC-013 (`FUTURE_SCOPE`) |
| Bab I (ruang lingkup) | perluasan wilayah = keputusan pembimbing |
| Bab III (metode) | kontrak modul di atas menjadi lampiran rancangan |