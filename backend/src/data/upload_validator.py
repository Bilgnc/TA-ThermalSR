"""Validasi data yang di-upload manual oleh pengguna.

Modul ini dipakai oleh GUI (frontend/app.py) untuk memeriksa berkas yang di-upload
sebelum masuk ke pipeline. Tujuan utamanya bukan menolak berkas, melainkan
memberi tahu pengguna secara eksplisit:

1. berkas apa yang boleh di-upload,
2. apa yang kurang atau salah dari berkas tersebut,
3. apakah berkas masih dapat dipakai (warning) atau harus diganti (error).

Semua pemeriksaan mengembalikan daftar temuan terstruktur supaya GUI dapat
menampilkannya satu per satu, bukan hanya satu pesan gagal.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Rentang referensi yang dipakai untuk menilai kewajaran data
# ---------------------------------------------------------------------------

# Suhu permukaan yang masih masuk akal untuk wilayah Indonesia (Celsius).
# Nilai di luar rentang ini hampir selalu berarti kesalahan satuan
# (mis. data masih dalam Kelvin) atau kesalahan skala.
TEMP_CELSIUS_MIN = -10.0
TEMP_CELSIUS_MAX = 60.0

# Rentang DN mentah ST_B10 Landsat Collection 2 Level-2.
DN_MIN_PLAUSIBLE = 0
DN_MAX_PLAUSIBLE = 65535

# Nilai fill standar pada produk Landsat C2 L2. Sering muncul pada scene
# yang belum dikoreksi dan harus difilter sebelum dipakai.
LANDSAT_FILL_VALUES = (0, 149, 65535)

# Ambang batas kualitas scene.
MIN_VALID_FRACTION_WARN = 0.80   # di bawah ini: peringatan
MIN_VALID_FRACTION_ERROR = 0.50  # di bawah ini: tidak layak dipakai

# Toleransi selisih waktu antara Landsat dan ERA5 (hari).
MAX_TEMPORAL_GAP_WARN = 7
MAX_TEMPORAL_GAP_ERROR = 45

# Ukuran minimum citra agar masih bisa dipotong menjadi patch latih.
MIN_IMAGE_SIZE = 64

# Batas memori validator upload: satu jendela 1024 x 1024 uint16 hanya 2 MiB
# sebelum konversi sementara ke float64. Jangan menaikkan ini tanpa mengukur
# puncak memori pada scene Landsat penuh.
_STREAM_WINDOW_EDGE = 1024
_CLOUD_FLAG_NAMES = ("cloud", "cirrus", "dilated_cloud", "cloud_shadow")

# Batas wilayah studi: Pulau Jawa (termasuk Madura).
# Ditetapkan oleh dokumen pembimbing "Joint Undergraduate Thesis
# Supervision 2026/2027": Study area = Java Island.
JAVA_LON_MIN, JAVA_LON_MAX = 105.0, 115.0
JAVA_LAT_MIN, JAVA_LAT_MAX = -9.0, -5.4

# Toleransi di luar batas sebelum dianggap benar-benar di luar Jawa.
JAVA_TOLERANCE_DEG = 0.5


def java_overlap_fraction(bounds) -> float:
    """Hitung berapa bagian kotak yang berada di dalam batas Pulau Jawa.

    Args:
        bounds: Objek dengan atribut left, bottom, right, top (derajat).

    Returns:
        Nilai 0..1. 1 berarti seluruhnya di dalam Jawa, 0 berarti sama sekali
        di luar.
    """
    left = max(bounds.left, JAVA_LON_MIN)
    right = min(bounds.right, JAVA_LON_MAX)
    bottom = max(bounds.bottom, JAVA_LAT_MIN)
    top = min(bounds.top, JAVA_LAT_MAX)

    if right <= left or top <= bottom:
        return 0.0

    overlap = (right - left) * (top - bottom)
    total = (bounds.right - bounds.left) * (bounds.top - bounds.bottom)
    if total <= 0:
        return 0.0
    return float(min(1.0, overlap / total))


def check_java_coverage(bounds, report: "ValidationReport") -> None:
    """Periksa apakah cakupan berkas berada di wilayah studi Pulau Jawa."""
    frac = java_overlap_fraction(bounds)
    report.summary["java_overlap"] = round(frac, 4)
    report.summary["bounds"] = [round(bounds.left, 4), round(bounds.bottom, 4),
                                round(bounds.right, 4), round(bounds.top, 4)]

    # Bila CRS bukan geografis, perbandingan derajat tidak bermakna.
    if frac == 0.0:
        report.add(
            "warning", "OUTSIDE_JAVA", "Berada di luar wilayah studi Pulau Jawa",
            f"Cakupan lon {bounds.left:.3f}..{bounds.right:.3f}, "
            f"lat {bounds.bottom:.3f}..{bounds.top:.3f} tidak beririsan dengan "
            f"batas Jawa (lon {JAVA_LON_MIN}..{JAVA_LON_MAX}, "
            f"lat {JAVA_LAT_MIN}..{JAVA_LAT_MAX}). Wilayah studi penelitian "
            "adalah Pulau Jawa, sehingga berkas ini tidak dapat dipakai untuk "
            "pelatihan atau evaluasi.",
            field_name="bounds",
        )
    elif frac < 0.5:
        report.add(
            "warning", "PARTLY_OUTSIDE_JAVA", "Sebagian berada di luar Pulau Jawa",
            f"Hanya {frac*100:.1f}% cakupan yang beririsan dengan batas Jawa. "
            "Piksel di luar wilayah studi akan dimask saat preprocessing.",
            field_name="bounds",
        )
    else:
        report.add("info", "INSIDE_JAVA", "Berada di wilayah studi Pulau Jawa",
                   f"{frac*100:.1f}% cakupan beririsan dengan batas Jawa.")


@dataclass
class Finding:
    """Satu temuan hasil validasi."""

    level: str          # 'error' | 'warning' | 'info'
    code: str           # kode pendek, mis. 'CRS_MISSING'
    title: str          # ringkasan singkat untuk ditampilkan
    detail: str         # penjelasan lengkap + cara memperbaiki
    field: Optional[str] = None  # bagian data yang bermasalah

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationReport:
    """Hasil validasi satu berkas."""

    filename: str
    file_type: str
    findings: List[Finding] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)
    usable: bool = True

    def add(self, level: str, code: str, title: str, detail: str,
            field_name: Optional[str] = None) -> None:
        self.findings.append(Finding(level, code, title, detail, field_name))
        if level == "error":
            self.usable = False

    @property
    def errors(self) -> List[Finding]:
        return [f for f in self.findings if f.level == "error"]

    @property
    def warnings(self) -> List[Finding]:
        return [f for f in self.findings if f.level == "warning"]

    @property
    def infos(self) -> List[Finding]:
        return [f for f in self.findings if f.level == "info"]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "file_type": self.file_type,
            "usable": self.usable,
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "n_infos": len(self.infos),
            "summary": self.summary,
            "findings": [f.as_dict() for f in self.findings],
        }

    def to_text(self) -> str:
        """Bentuk teks untuk log GUI."""
        lines = [f"=== Validasi: {self.filename} ({self.file_type}) ==="]
        status = "DAPAT DIPAKAI" if self.usable else "TIDAK DAPAT DIPAKAI"
        lines.append(f"Status: {status}")
        lines.append(
            f"Temuan: {len(self.errors)} error, "
            f"{len(self.warnings)} peringatan, {len(self.infos)} info"
        )
        lines.append("")
        for f in self.findings:
            label = {"error": "[ERROR]", "warning": "[PERINGATAN]", "info": "[INFO]"}[f.level]
            lines.append(f"{label} {f.title}")
            lines.append(f"         {f.detail}")
            if f.field:
                lines.append(f"         Bagian: {f.field}")
            lines.append("")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Daftar berkas yang didukung
# ---------------------------------------------------------------------------

SUPPORTED_UPLOADS = [
    {
        "type": "Landsat Thermal (ST_B10)",
        "extensions": [".tif", ".tiff"],
        "required": [
            "Band tunggal ST_B10 (Surface Temperature)",
            "CRS terdefinisi (mis. EPSG:4326 atau EPSG:32748)",
            "Geotransform / affine transform valid",
            "Nilai DN atau Kelvin, bukan gambar RGB",
        ],
        "optional": [
            "Tag SCALE_FACTOR dan ADD_OFFSET (bila ada dipakai untuk konversi)",
            "Nilai nodata",
        ],
        "note": (
            "Satu scene 512x512 px sudah cukup untuk demo, tetapi untuk "
            "melatih model dibutuhkan banyak scene dari tanggal berbeda."
        ),
    },
    {
        "type": "ERA5 NetCDF (t2m)",
        "extensions": [".nc", ".nc4"],
        "required": [
            "Variabel bernama 't2m'",
            "Tiga dimensi: time, latitude, longitude",
            "Satuan Kelvin",
        ],
        "optional": [
            "Koordinat waktu untuk pencocokan dengan Landsat",
            "Koordinat latitude/longitude untuk pengecekan posisi",
        ],
        "note": (
            "ERA5 dipakai sebagai input tambahan (auxiliary), bukan target. "
            "Resolusi kasarnya tidak menambah detail spasial baru."
        ),
    },
    {
        "type": "Array NumPy (pasangan LR/HR)",
        "extensions": [".npy"],
        "required": [
            "Array 2D (H, W) atau 3D (H, W, C)",
            "Nilai float, bukan objek atau string",
            "Tidak berisi NaN atau Inf di seluruh array",
        ],
        "optional": [
            "Rentang nilai [0, 1] untuk data ternormalisasi",
            "Rentang nilai Celsius untuk data suhu",
        ],
        "note": (
            "Berkas .npy dipakai untuk data yang sudah diproses. "
            "Berkas mentah dari Earth Engine sebaiknya berupa GeoTIFF."
        ),
    },
]


def describe_supported_uploads() -> str:
    """Teks ringkasan berkas apa saja yang boleh di-upload."""
    lines = ["BERKAS YANG DIDUKUNG UNTUK UPLOAD MANUAL", "=" * 44, ""]
    for i, spec in enumerate(SUPPORTED_UPLOADS, 1):
        lines.append(f"{i}. {spec['type']}")
        lines.append(f"   Ekstensi: {', '.join(spec['extensions'])}")
        lines.append("   Wajib ada:")
        for req in spec["required"]:
            lines.append(f"     - {req}")
        if spec["optional"]:
            lines.append("   Opsional:")
            for opt in spec["optional"]:
                lines.append(f"     - {opt}")
        lines.append(f"   Catatan: {spec['note']}")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Validasi Landsat GeoTIFF
# ---------------------------------------------------------------------------

def _iter_raster_windows(src):
    """Hasilkan jendela kecil tak tumpang-tindih untuk membaca raster."""
    from rasterio.windows import Window

    for row_off in range(0, src.height, _STREAM_WINDOW_EDGE):
        height = min(_STREAM_WINDOW_EDGE, src.height - row_off)
        for col_off in range(0, src.width, _STREAM_WINDOW_EDGE):
            width = min(_STREAM_WINDOW_EDGE, src.width - col_off)
            yield Window(col_off, row_off, width, height)


def _unit_values(data: np.ndarray, nodata: Optional[float]) -> np.ndarray:
    """Nilai finite/non-NoData persis seperti jalur lama _guess_landsat_unit."""
    arr = data.astype(np.float64)
    if nodata is not None:
        arr = arr[arr != nodata]
    return arr[np.isfinite(arr)]


def _percentiles_from_histogram(hist: np.ndarray, n_values: int) -> tuple[float, float]:
    """Percentil linear NumPy untuk histogram integer 0..65535 yang exact."""
    cumulative = np.cumsum(hist, dtype=np.int64)

    def _one(q: float) -> float:
        position = (n_values - 1) * (q / 100.0)
        left_rank = int(np.floor(position))
        right_rank = int(np.ceil(position))
        left = int(np.searchsorted(cumulative, left_rank, side="right"))
        right = int(np.searchsorted(cumulative, right_rank, side="right"))
        weight = position - left_rank
        return float(left * (1.0 - weight) + right * weight)

    return _one(1.0), _one(99.0)


def _stream_landsat_unit_percentiles(src, nodata: Optional[float], dtype: np.dtype,
                                     unit_min: float, unit_max: float,
                                     n_values: int) -> tuple[float, float]:
    """Hitung p1/p99 global tanpa menahan scene penuh di RAM.

    DN Landsat yang lazim (integer 0..65535) memakai histogram exact. Tipe
    lain disimpan sebagai float64 pada memmap sementara lalu dipartisi NumPy
    di disk. Kedua jalur mempertahankan persentil global, bukan rata-rata
    persentil per jendela yang dapat mengubah tebakan satuan.
    """
    if np.issubdtype(dtype, np.integer) and 0 <= unit_min and unit_max <= 65535:
        hist = np.zeros(65536, dtype=np.int64)
        for window in _iter_raster_windows(src):
            block = src.read(1, window=window)
            valid = np.isfinite(block)
            if nodata is not None:
                valid &= block != nodata
            if np.any(valid):
                hist += np.bincount(
                    block[valid].astype(np.int64, copy=False), minlength=65536
                )
        return _percentiles_from_histogram(hist, n_values)

    # GeoTIFF unggahan dapat bertipe float. Untuk tetap exact pada nilai float
    # tanpa salinan RAM seukuran scene, gunakan array disk-backed sementara.
    with tempfile.TemporaryDirectory(prefix="anthel_upload_percentile_") as tmpdir:
        memmap_path = os.path.join(tmpdir, "finite_values.f64")
        values = np.memmap(memmap_path, mode="w+", dtype=np.float64,
                           shape=(n_values,))
        offset = 0
        for window in _iter_raster_windows(src):
            block_values = _unit_values(src.read(1, window=window), nodata)
            values[offset:offset + block_values.size] = block_values
            offset += block_values.size
        if offset != n_values:
            raise RuntimeError("jumlah nilai untuk persentil streaming berubah")
        values.flush()
        lo, hi = np.percentile(values, (1, 99), overwrite_input=True)
        del values  # Windows harus melepas handle sebelum TemporaryDirectory dibersihkan.
    return float(lo), float(hi)


def _guess_landsat_unit_from_percentiles(lo: float, hi: float, n_values: int) -> str:
    """Terapkan aturan unit lama pada persentil global yang sudah dihitung."""
    if n_values == 0:
        return "unknown"
    # DN Landsat C2 L2 umumnya puluhan ribu (0-65535).
    if hi > 1000:
        return "digital_number"
    # Kelvin permukaan bumi berkisar ~250-350.
    if 200 <= lo and hi <= 400:
        return "kelvin"
    # Reflektan atau indeks ternormalisasi.
    if hi <= 1.5:
        return "normalized"
    return "unknown"


def _landsat_statistics_from_array(data: np.ndarray, nodata: Optional[float],
                                   scale: float, offset: float) -> Dict[str, Any]:
    """Statistik jalur lama berbasis array penuh; dipakai sebagai oracle tes."""
    if data.size == 0:
        return {"empty": True}

    fill_hits = {fv: int(np.count_nonzero(data == fv)) for fv in LANDSAT_FILL_VALUES}
    fill_total = sum(fill_hits.values())
    unit_values = _unit_values(data, nodata)

    celsius = data.astype(np.float64)
    celsius *= scale
    celsius += offset
    celsius -= 273.15
    if nodata is not None:
        celsius[data == nodata] = np.nan
    valid = np.isfinite(celsius)
    valid &= (celsius >= TEMP_CELSIUS_MIN) & (celsius <= TEMP_CELSIUS_MAX)
    valid_count = int(np.count_nonzero(valid))

    stats: Dict[str, Any] = {
        "empty": False,
        "dtype": str(data.dtype),
        "dn_range": [float(np.min(data)), float(np.max(data))],
        "fill_hits": fill_hits,
        "fill_fraction": fill_total / data.size,
        "unit_guess": _guess_landsat_unit(data, nodata),
        "valid_fraction": valid_count / data.size,
    }
    if valid_count:
        stats["temperature_celsius"] = [
            float(np.min(celsius[valid])), float(np.max(celsius[valid]))
        ]
    return stats


def _collect_landsat_statistics(src, scale: float, offset: float) -> Dict[str, Any]:
    """Kumpulkan seluruh statistik upload Landsat dengan jendela terbatas."""
    dtype = np.dtype(src.dtypes[0])
    n_pixels = int(src.width * src.height)
    if n_pixels == 0:
        return {"empty": True, "dtype": str(dtype)}

    dn_min = dn_max = None
    fill_hits = {fv: 0 for fv in LANDSAT_FILL_VALUES}
    unit_count = 0
    unit_min = unit_max = None
    valid_count = 0
    temp_min = temp_max = None

    for window in _iter_raster_windows(src):
        data = src.read(1, window=window)
        block_min, block_max = np.min(data), np.max(data)
        dn_min = block_min if dn_min is None else np.minimum(dn_min, block_min)
        dn_max = block_max if dn_max is None else np.maximum(dn_max, block_max)

        for fill_value in LANDSAT_FILL_VALUES:
            fill_hits[fill_value] += int(np.count_nonzero(data == fill_value))

        values = _unit_values(data, src.nodata)
        if values.size:
            unit_count += int(values.size)
            block_unit_min, block_unit_max = np.min(values), np.max(values)
            unit_min = (block_unit_min if unit_min is None
                        else min(unit_min, block_unit_min))
            unit_max = (block_unit_max if unit_max is None
                        else max(unit_max, block_unit_max))

        # Urutan operasi dipertahankan dari versi array-penuh agar batas suhu
        # dan pembulatan laporan tidak berubah.
        celsius = data.astype(np.float64)
        celsius *= scale
        celsius += offset
        celsius -= 273.15
        if src.nodata is not None:
            celsius[data == src.nodata] = np.nan
        valid = np.isfinite(celsius)
        valid &= (celsius >= TEMP_CELSIUS_MIN) & (celsius <= TEMP_CELSIUS_MAX)
        block_valid_count = int(np.count_nonzero(valid))
        valid_count += block_valid_count
        if block_valid_count:
            block_temp_min, block_temp_max = np.min(celsius[valid]), np.max(celsius[valid])
            temp_min = (block_temp_min if temp_min is None
                        else min(temp_min, block_temp_min))
            temp_max = (block_temp_max if temp_max is None
                        else max(temp_max, block_temp_max))

    fill_total = sum(fill_hits.values())
    unit_guess = "unknown"
    if unit_count:
        lo, hi = _stream_landsat_unit_percentiles(
            src, src.nodata, dtype, float(unit_min), float(unit_max), unit_count
        )
        unit_guess = _guess_landsat_unit_from_percentiles(lo, hi, unit_count)

    stats: Dict[str, Any] = {
        "empty": False,
        "dtype": str(dtype),
        "dn_range": [float(dn_min), float(dn_max)],
        "fill_hits": fill_hits,
        "fill_fraction": fill_total / n_pixels,
        "unit_guess": unit_guess,
        "valid_fraction": valid_count / n_pixels,
    }
    if valid_count:
        stats["temperature_celsius"] = [float(temp_min), float(temp_max)]
    return stats


def _summarize_cloud_qa_streaming(st_src, qa_src, qa_band_idx: int, config) -> Dict[str, Any]:
    """Ringkas QA_PIXEL secara streaming, termasuk union cloud per-jendela."""
    from .cloud_masking import build_landsat_c2_valid_mask

    if (qa_src.height, qa_src.width) != (st_src.height, st_src.width):
        raise ValueError(
            f"bentuk QA_PIXEL {(qa_src.height, qa_src.width)} != bentuk ST_B10 "
            f"{(st_src.height, st_src.width)}"
        )

    n_pixels = valid_pixels = cloud_related_pixels = 0
    flag_counts: Dict[str, int] = {}
    has_cloud_mask = False
    partial_cloud_mask = False

    for window in _iter_raster_windows(st_src):
        qa = qa_src.read(qa_band_idx, window=window)
        st = st_src.read(1, window=window)
        valid, info = build_landsat_c2_valid_mask(
            qa_pixel=qa, st_b10=st, config=config
        )
        n_pixels += int(info["n_pixels"])
        valid_pixels += int(info["valid_pixels"])

        cloud_union = None
        cloud_seen = 0
        for name, payload in info["flags"].items():
            count = int(payload["count"])
            flag_counts[name] = flag_counts.get(name, 0) + count
            if name in _CLOUD_FLAG_NAMES:
                cloud_seen += 1
                mask = payload.get("mask")
                if mask is None:
                    partial_cloud_mask = True
                else:
                    mask = np.asarray(mask, dtype=bool)
                    if mask.shape != valid.shape:
                        raise ValueError(
                            f"bentuk mask flag '{name}' {mask.shape} != bentuk "
                            f"valid_mask {valid.shape}"
                        )
                    cloud_union = (mask if cloud_union is None
                                   else np.logical_or(cloud_union, mask))
                    has_cloud_mask = True
        if cloud_seen and cloud_union is None:
            partial_cloud_mask = True
        if cloud_union is not None:
            # Jendela tidak tumpang-tindih: union lokal boleh dijumlahkan global.
            cloud_related_pixels += int(np.count_nonzero(cloud_union))

    flags = {
        name: {"count": count, "fraction": float(count / n_pixels) if n_pixels else 0.0}
        for name, count in flag_counts.items()
    }
    if has_cloud_mask:
        cloud_method = "union_partial" if partial_cloud_mask else "union"
    else:
        cloud_related_pixels = sum(flag_counts.get(name, 0) for name in _CLOUD_FLAG_NAMES)
        cloud_method = "sum_counts_fallback"
    return {
        "n_pixels": n_pixels,
        "valid_pixels": valid_pixels,
        "invalid_pixels": n_pixels - valid_pixels,
        "valid_fraction": float(valid_pixels / n_pixels) if n_pixels else 0.0,
        "flags": flags,
        "cloud_related_pixels": cloud_related_pixels,
        "cloud_related_fraction": (float(cloud_related_pixels / n_pixels)
                                   if n_pixels else 0.0),
        "cloud_related_method": cloud_method,
    }


def check_cloud_qa(src, path: str, report: "ValidationReport",
                   min_valid_fraction: float = 0.80) -> None:
    """Periksa ketersediaan QA_PIXEL / laporan cloud mask untuk berkas Landsat.

    Aturan jujur:
      * tidak pernah menyatakan "cloud-free" hanya karena tidak ada nilai fill;
      * QA tidak ada → warning CLOUD_QA_MISSING (dapat dipakai, dengan catatan);
      * QA ada tetapi valid fraction < ambang → ERROR (tidak layak untuk training);
      * cloud-valid fraction dilaporkan apa adanya bila tersedia.
    """
    import glob as _glob
    import json as _json
    from pathlib import Path

    from .cloud_masking import CloudMaskConfig
    from .preprocessing import find_qa_sidecar

    scene_id = Path(path).stem.replace("_ST_B10", "")
    qa_available = False
    qa_source = None
    valid_fraction = None
    flag_counts: Dict[str, int] = {}

    # (a) QA_PIXEL dalam berkas yang sama (multiband)
    try:
        descs = [str(d) for d in (src.descriptions or [])]
        qa_band_idx = None
        for i, d in enumerate(descs, 1):
            if d and "QA_PIXEL" in d.upper():
                qa_band_idx = i
        if qa_band_idx:
            summary = _summarize_cloud_qa_streaming(
                src, src, qa_band_idx, CloudMaskConfig()
            )
            valid_fraction = summary["valid_fraction"]
            flag_counts = {k: v["count"] for k, v in summary["flags"].items()}
            qa_available, qa_source = True, "qa_pixel_in_file"
    except Exception as exc:      # jangan gagalkan validasi karena QC opsional
        report.add("warning", "CLOUD_QA_READ_FAILED",
                   "QA_PIXEL tidak dapat dibaca",
                   f"Band QA_PIXEL ada tetapi gagal diproses: {exc}")

    # (b) berkas QA pendamping
    if not qa_available:
        sidecar = find_qa_sidecar(path)
        if sidecar:
            import rasterio
            with rasterio.open(sidecar) as qsrc:
                with rasterio.open(path) as ssrc:
                    summary = _summarize_cloud_qa_streaming(
                        ssrc, qsrc, 1, CloudMaskConfig()
                    )
            valid_fraction = summary["valid_fraction"]
            flag_counts = {k: v["count"] for k, v in summary["flags"].items()}
            qa_available, qa_source = True, f"qa_sidecar:{os.path.basename(sidecar)}"

    # (c) laporan cloud mask yang pernah dibuat (dataset/metadata/cloud_reports)
    if not qa_available:
        root = Path(__file__).resolve().parents[3]
        for rep in sorted(_glob.glob(str(root / "dataset" / "metadata" /
                                       "cloud_reports" / f"{scene_id}*_cloud_report.json"))):
            try:
                with open(rep, encoding="utf-8") as f:
                    data = _json.load(f)
                valid_fraction = float(data.get("valid_fraction_scene",
                                                data.get("valid_fraction", 0.0)))
                flag_counts = {k: int(v) for k, v in
                               (data.get("flag_counts") or {}).items()}
                qa_available, qa_source = True, f"cloud_report:{os.path.basename(rep)}"
                break
            except Exception:
                continue

    report.summary["cloud_qa"] = {
        "qa_available": qa_available,
        "qa_source": qa_source,
        "cloud_valid_fraction": valid_fraction,
        "flag_counts": flag_counts,
    }

    if qa_available:
        report.add("info", "CLOUD_QA_PRESENT", "QA_PIXEL / laporan cloud mask tersedia",
                   f"Sumber: {qa_source}. Cloud-valid fraction: "
                   f"{valid_fraction*100:.2f}%. Piksel fill/cloud/cirrus/shadow "
                   "dikecualikan dari suhu valid (bukan diisi).")
        if valid_fraction is not None and valid_fraction < min_valid_fraction:
            report.add("error", "NOT_SUITABLE_FOR_TRAINING",
                       "Valid fraction di bawah ambang training",
                       f"Hanya {valid_fraction*100:.2f}% piksel valid "
                       f"(ambang {min_valid_fraction*100:.0f}%). Berkas ini tidak "
                       "layak untuk training/evaluasi; jangan dipakai sebagai "
                       "acuan ground truth.")
        else:
            report.summary["training_suitability"] = "usable_with_qa"
    else:
        report.add("warning", "CLOUD_QA_MISSING",
                   "QA_PIXEL tidak tersedia",
                   "Hanya band ST_B10 yang ada. Awan, cirrus, dan bayangan awan "
                   "TIDAK dapat dideteksi; citra ini TIDAK boleh disebut "
                   "cloud-free. Masking hanya mengandalkan validitas DN "
                   "(fill/NoData). Untuk masking ilmiah, ekspor ulang dengan band "
                   "QA_PIXEL (lihat backend/scripts/export_java_gee.py).")
        report.summary["training_suitability"] = "usable_with_warning_no_qa"


def validate_landsat_upload(path: str) -> ValidationReport:
    """Periksa berkas Landsat ST_B10 yang di-upload."""
    report = ValidationReport(
        filename=os.path.basename(path), file_type="Landsat Thermal (ST_B10)"
    )

    if not os.path.exists(path):
        report.add("error", "FILE_NOT_FOUND", "Berkas tidak ditemukan",
                   f"Path yang diberikan tidak ada: {path}")
        return report

    try:
        import rasterio
    except ImportError:
        report.add("error", "RASTERIO_MISSING", "Library rasterio belum terpasang",
                   "Jalankan: pip install rasterio")
        return report

    try:
        src_ctx = rasterio.open(path)
    except Exception as exc:
        report.add("error", "UNREADABLE", "Berkas tidak dapat dibaca",
                   f"rasterio gagal membuka berkas: {exc}")
        return report

    with src_ctx as src:
        # --- Jumlah band ---
        if src.count != 1:
            report.add(
                "error", "BAND_COUNT", "Jumlah band tidak sesuai",
                f"Berkas memiliki {src.count} band. ST_B10 adalah band tunggal. "
                "Ekspor hanya band ST_B10, jangan seluruh paket multi-band.",
                field_name="band",
            )
        else:
            report.add("info", "BAND_COUNT_OK", "Jumlah band sesuai",
                       "Berkas berisi 1 band, sesuai ST_B10.")

        # --- Cloud masking (QA_PIXEL) ---
        check_cloud_qa(src, path, report)

        # --- CRS ---
        if src.crs is None:
            report.add(
                "error", "CRS_MISSING", "CRS tidak terdefinisi",
                "Berkas tidak punya sistem koordinat. Tanpa CRS, hasil "
                "super-resolution tidak dapat dipetakan kembali ke lokasi "
                "sebenarnya. Ekspor ulang dari Earth Engine sebagai GeoTIFF.",
                field_name="crs",
            )
        else:
            report.add("info", "CRS_OK", "CRS terdefinisi", f"CRS: {src.crs}")

        # --- Geotransform ---
        transform = src.transform
        if transform is None or transform.is_identity:
            report.add(
                "error", "TRANSFORM_INVALID", "Geotransform tidak valid",
                "Affine transform kosong atau identitas, sehingga ukuran piksel "
                "dan posisi tidak diketahui. Ini sering terjadi bila berkas "
                "disimpan sebagai gambar biasa, bukan GeoTIFF.",
                field_name="transform",
            )
        else:
            px_x = abs(transform.a)
            px_y = abs(transform.e)
            is_geographic = bool(src.crs and src.crs.is_geographic)

            if is_geographic:
                # CRS geografis: satuan piksel adalah derajat, bukan meter.
                # Dilaporkan apa adanya agar tidak menyesatkan, lalu diberi
                # perkiraan meter memakai 1 derajat ~ 111.320 km di ekuator.
                approx_m = px_x * 111_320.0
                report.summary["pixel_size_deg"] = [round(px_x, 6), round(px_y, 6)]
                report.summary["pixel_size_m"] = [round(approx_m, 2),
                                                  round(px_y * 111_320.0, 2)]
                report.add(
                    "info", "TRANSFORM_OK", "Geotransform valid (CRS geografis)",
                    f"Ukuran piksel {px_x:.6f} derajat, kira-kira {approx_m:.1f} m "
                    "di ekuator. Perhatikan bahwa CRS geografis membuat ukuran "
                    "piksel dalam meter berbeda menurut lintang.",
                )
                if approx_m > 100:
                    report.add(
                        "warning", "RESOLUTION_COARSE",
                        "Resolusi spasial jauh dari 30 m",
                        f"Perkiraan ukuran piksel {approx_m:.0f} m. Resolusi "
                        "native Landsat ST_B10 adalah 100 m yang di-resample "
                        "ke 30 m. Bila scene ini memang hasil resample ke grid "
                        "kasar, jangan menyebutnya sebagai citra 30 m.",
                        field_name="pixel_size",
                    )
            else:
                report.summary["pixel_size_m"] = [round(px_x, 3), round(px_y, 3)]
                report.add("info", "TRANSFORM_OK", "Geotransform valid",
                           f"Ukuran piksel: {px_x:.2f} m x {px_y:.2f} m")

            if px_x <= 0 or px_y <= 0:
                report.add("error", "PIXEL_SIZE", "Ukuran piksel tidak wajar",
                           f"Ukuran piksel terbaca {px_x} x {px_y}.")
            elif abs(px_x - px_y) > 0.5 * max(px_x, px_y):
                report.add(
                    "warning", "PIXEL_ASPECT", "Piksel tidak persegi",
                    f"Lebar piksel {px_x:.6f}, tinggi {px_y:.6f}. "
                    "Pastikan ini memang disengaja.",
                )

        # --- Dimensi ---
        report.summary["size"] = [src.width, src.height]

        # --- Cakupan wilayah studi (Pulau Jawa) ---
        if src.crs is not None and src.crs.is_geographic:
            check_java_coverage(src.bounds, report)
        elif src.crs is not None:
            report.add(
                "info", "CRS_PROJECTED", "CRS bukan geografis",
                f"CRS terdeteksi {src.crs}. Pemeriksaan batas Pulau Jawa "
                "dilewati karena satuan bukan derajat. Konversi ke EPSG:4326 "
                "bila ingin diperiksa.",
            )

        if src.width < MIN_IMAGE_SIZE or src.height < MIN_IMAGE_SIZE:
            report.add(
                "warning", "SIZE_SMALL", "Ukuran citra terlalu kecil",
                f"Ukuran {src.width}x{src.height} px. Minimal {MIN_IMAGE_SIZE}px "
                "agar masih dapat dipotong menjadi patch latih.",
                field_name="size",
            )

        # --- Data ---
        # Metadata dibaca lebih dulu; temuan tetap ditambahkan dalam urutan lama.
        dtype = np.dtype(src.dtypes[0])
        report.summary["dtype"] = str(dtype)
        report.summary["nodata"] = src.nodata
        if not np.issubdtype(dtype, np.number):
            report.add(
                "error", "DTYPE_NOT_NUMERIC", "Tipe data bukan angka",
                f"Tipe data terbaca '{dtype}'. Berkas citra biasa (RGB) "
                "tidak dapat dipakai; dibutuhkan nilai radiometrik atau suhu.",
                field_name="dtype",
            )
            return report

        try:
            tags = src.tags()
        except Exception:
            tags = {}
        scale = float(tags.get("SCALE_FACTOR", 0.00341802))
        offset = float(tags.get("ADD_OFFSET", 149.0))
        try:
            pixel_stats = _collect_landsat_statistics(src, scale, offset)
        except Exception as exc:
            report.add("error", "READ_FAILED", "Gagal membaca data piksel",
                       f"rasterio gagal membaca band: {exc}")
            return report

        if pixel_stats["empty"]:
            report.add("error", "EMPTY", "Berkas kosong",
                       "Array piksel tidak memiliki elemen.")
            return report

        report.summary["dn_range"] = pixel_stats["dn_range"]

        # --- Nilai fill ---
        fill_hits = pixel_stats["fill_hits"]
        fill_fraction = pixel_stats["fill_fraction"]
        report.summary["fill_fraction"] = round(fill_fraction, 4)

        if fill_fraction > 0.5:
            report.add(
                "error", "MOSTLY_FILL", "Sebagian besar piksel bernilai fill",
                f"{fill_fraction*100:.1f}% piksel bernilai fill "
                f"({', '.join(f'{k}:{v}' for k, v in fill_hits.items() if v)}). "
                "Scene ini hampir seluruhnya kosong (awan atau di luar "
                "cakupan). Pilih tanggal lain.",
                field_name="fill",
            )
        elif fill_fraction > 0.05:
            report.add(
                "warning", "SOME_FILL", "Ada piksel fill",
                f"{fill_fraction*100:.1f}% piksel bernilai fill. Piksel ini "
                "akan dimask saat preprocessing.",
                field_name="fill",
            )
        else:
            report.add("info", "FILL_OK", "Nilai fill minimal",
                       f"Piksel fill hanya {fill_fraction*100:.2f}%.")

        # --- Deteksi apakah data sudah Kelvin atau masih DN ---
        dmin, dmax = pixel_stats["dn_range"]
        report.summary["unit_guess"] = pixel_stats["unit_guess"]

        if report.summary["unit_guess"] == "digital_number":
            report.add(
                "info", "UNIT_DN", "Data terdeteksi sebagai DN mentah",
                "Nilai akan dikonversi ke Kelvin memakai SCALE_FACTOR dan "
                "ADD_OFFSET Landsat Collection 2 Level-2.",
            )
        elif report.summary["unit_guess"] == "kelvin":
            report.add(
                "warning", "UNIT_KELVIN", "Data tampak sudah dalam Kelvin",
                "Nilai berada di kisaran 250-350. Pastikan konversi tidak "
                "dilakukan dua kali, karena akan menghasilkan suhu yang salah.",
                field_name="unit",
            )
        else:
            report.add(
                "error", "UNIT_UNKNOWN", "Satuan data tidak dikenali",
                f"Rentang nilai {dmin:.1f} sampai {dmax:.1f} tidak cocok untuk "
                "DN Landsat maupun Kelvin. Periksa apakah berkas berisi "
                "indeks lain (NDVI, reflektan) atau citra RGB 0-255.",
                field_name="unit",
            )

        # --- Tag scaling ---
        has_scale = "SCALE_FACTOR" in tags
        has_offset = "ADD_OFFSET" in tags
        report.summary["has_scaling_tags"] = bool(has_scale and has_offset)
        if has_scale and has_offset:
            report.add("info", "SCALING_TAGS", "Tag skala ditemukan",
                       f"SCALE_FACTOR={tags['SCALE_FACTOR']}, "
                       f"ADD_OFFSET={tags['ADD_OFFSET']}")
        else:
            report.add(
                "warning", "SCALING_TAGS_MISSING", "Tag skala tidak lengkap",
                "SCALE_FACTOR / ADD_OFFSET tidak ditemukan di metadata. "
                "Nilai default Landsat C2 L2 akan dipakai "
                "(0.00341802 dan 149.0). Bila produk Anda berbeda, hasil suhu "
                "akan keliru.",
                field_name="scaling",
            )

        # --- Uji konversi dan kewajaran suhu ---
        valid_fraction = pixel_stats["valid_fraction"]
        report.summary["valid_fraction"] = round(valid_fraction, 4)
        if "temperature_celsius" in pixel_stats:
            report.summary["temperature_celsius"] = [
                round(pixel_stats["temperature_celsius"][0], 2),
                round(pixel_stats["temperature_celsius"][1], 2),
            ]

        if valid_fraction < MIN_VALID_FRACTION_ERROR:
            report.add(
                "error", "LOW_VALID", "Piksel valid terlalu sedikit",
                f"Hanya {valid_fraction*100:.1f}% piksel menghasilkan suhu wajar "
                f"({TEMP_CELSIUS_MIN} sampai {TEMP_CELSIUS_MAX} C). Scene ini "
                "tidak layak dipakai untuk pelatihan.",
                field_name="valid_fraction",
            )
        elif valid_fraction < MIN_VALID_FRACTION_WARN:
            report.add(
                "warning", "MEDIUM_VALID", "Sebagian piksel tidak valid",
                f"{valid_fraction*100:.1f}% piksel valid. Masih dapat dipakai, "
                "tetapi porsi data terbuang cukup besar.",
                field_name="valid_fraction",
            )
        else:
            report.add("info", "VALID_OK", "Piksel valid memadai",
                       f"{valid_fraction*100:.1f}% piksel menghasilkan suhu wajar.")

    return report


def _guess_landsat_unit(data: np.ndarray, nodata: Optional[float]) -> str:
    """Tebak satuan data Landsat dari sebaran nilainya."""
    arr = _unit_values(data, nodata)
    if arr.size == 0:
        return "unknown"
    lo, hi = float(np.percentile(arr, 1)), float(np.percentile(arr, 99))
    return _guess_landsat_unit_from_percentiles(lo, hi, int(arr.size))


# ---------------------------------------------------------------------------
# Validasi ERA5 NetCDF
# ---------------------------------------------------------------------------

def validate_era5_upload(path: str) -> ValidationReport:
    """Periksa berkas ERA5 NetCDF yang di-upload."""
    report = ValidationReport(
        filename=os.path.basename(path), file_type="ERA5 NetCDF (t2m)"
    )

    if not os.path.exists(path):
        report.add("error", "FILE_NOT_FOUND", "Berkas tidak ditemukan",
                   f"Path yang diberikan tidak ada: {path}")
        return report

    try:
        import xarray as xr
    except ImportError:
        report.add("error", "XARRAY_MISSING", "Library xarray belum terpasang",
                   "Jalankan: pip install xarray netCDF4")
        return report

    try:
        ds = xr.open_dataset(path)
    except Exception as exc:
        report.add("error", "UNREADABLE", "Berkas tidak dapat dibaca",
                   f"xarray gagal membuka berkas: {exc}. Pastikan berkas "
                   "berformat NetCDF, bukan GRIB atau CSV.")
        return report

    try:
        # --- Variabel t2m ---
        if "t2m" not in ds.data_vars:
            available = ", ".join(ds.data_vars) or "(tidak ada)"
            report.add(
                "error", "VAR_MISSING", "Variabel 't2m' tidak ditemukan",
                f"Variabel yang tersedia: {available}. Unduh ulang ERA5 dengan "
                "variabel '2m_temperature', yang diekspor sebagai 't2m'.",
                field_name="t2m",
            )
            return report
        report.add("info", "VAR_OK", "Variabel 't2m' ditemukan",
                   "Sesuai variabel suhu 2 meter ERA5.")

        da = ds["t2m"]
        report.summary["dims"] = list(da.dims)
        report.summary["shape"] = list(da.shape)

        # --- Dimensi ---
        if da.ndim != 3:
            report.add(
                "error", "DIM_COUNT", "Jumlah dimensi tidak sesuai",
                f"Dimensi terbaca {da.ndim} ({', '.join(da.dims)}). "
                "Diharapkan 3 dimensi: time, latitude, longitude.",
                field_name="dims",
            )
        else:
            expected = {"time", "latitude", "longitude"}
            actual = set(da.dims)
            if not expected.issubset(actual):
                report.add(
                    "warning", "DIM_NAMES", "Nama dimensi tidak standar",
                    f"Dimensi terbaca {list(da.dims)}. Diharapkan "
                    f"{sorted(expected)}. Program akan mencocokkan berdasarkan "
                    "posisi, tetapi penamaan berbeda dapat menyebabkan "
                    "orientasi data tertukar.",
                    field_name="dims",
                )
            else:
                report.add("info", "DIM_OK", "Dimensi sesuai",
                           "time, latitude, longitude.")

        # --- Satuan ---
        units = str(da.attrs.get("units", "")).lower()
        report.summary["units_attr"] = units or "(tidak tercatat)"
        arr = da.values.astype(np.float64)
        finite = arr[np.isfinite(arr)]

        if finite.size == 0:
            report.add("error", "ALL_NAN", "Seluruh nilai kosong",
                       "Array ERA5 tidak berisi nilai valid.")
            return report

        lo, hi = float(np.min(finite)), float(np.max(finite))
        report.summary["value_range"] = [round(lo, 2), round(hi, 2)]

        if "k" in units and "c" not in units:
            report.add("info", "UNIT_OK", "Satuan Kelvin tercatat di metadata",
                       f"units='{da.attrs.get('units')}'")
        elif units in ("c", "celsius", "degc", "degrees_celsius"):
            report.add(
                "warning", "UNIT_CELSIUS", "Data tampak dalam Celsius",
                "Metadata menyatakan Celsius. Pipeline mengharapkan Kelvin. "
                "Konversi akan dilakukan, tetapi pastikan tidak terjadi dua kali.",
                field_name="units",
            )
        elif 150 <= lo and hi <= 400:
            report.add("info", "UNIT_KELVIN_GUESS", "Nilai menyerupai Kelvin",
                       f"Rentang {lo:.1f} sampai {hi:.1f} konsisten dengan Kelvin.")
        elif -80 <= lo and hi <= 60:
            report.add(
                "warning", "UNIT_CELSIUS_GUESS", "Nilai menyerupai Celsius",
                f"Rentang {lo:.1f} sampai {hi:.1f} menyerupai Celsius. "
                "Pipeline akan menganggapnya Kelvin kecuali metadata "
                "menyatakan lain, sehingga perlu dikonfirmasi.",
                field_name="units",
            )
        else:
            report.add(
                "error", "UNIT_UNKNOWN", "Satuan tidak dikenali",
                f"Rentang nilai {lo:.1f} sampai {hi:.1f} tidak menyerupai "
                "Kelvin maupun Celsius.",
                field_name="units",
            )

        # --- Waktu ---
        if "time" in ds.coords:
            times = ds["time"].values
            report.summary["time_start"] = str(times.min())
            report.summary["time_end"] = str(times.max())
            report.summary["n_timesteps"] = int(len(times))
            if len(times) == 0:
                report.add("error", "TIME_EMPTY", "Dimensi waktu kosong",
                           "Tidak ada timestep pada berkas ERA5.")
            else:
                report.add("info", "TIME_OK", "Koordinat waktu tersedia",
                           f"{len(times)} timestep, "
                           f"{report.summary['time_start']} sampai "
                           f"{report.summary['time_end']}")
        else:
            report.add(
                "warning", "TIME_MISSING", "Koordinat waktu tidak ada",
                "Tanpa koordinat waktu, pencocokan temporal dengan Landsat "
                "tidak dapat diverifikasi. Tanggal akuisisi harus diisi manual.",
                field_name="time",
            )

        # --- Koordinat spasial ---
        for coord in ("latitude", "longitude"):
            if coord in ds.coords:
                vals = ds[coord].values
                report.summary[coord] = [round(float(vals.min()), 3),
                                         round(float(vals.max()), 3)]
            else:
                report.add(
                    "warning", f"{coord.upper()}_MISSING",
                    f"Koordinat {coord} tidak ditemukan",
                    f"Tanpa koordinat {coord}, posisi grid ERA5 tidak dapat "
                    "dicocokkan dengan Landsat.",
                    field_name=coord,
                )

        # --- Resolusi grid ---
        if "latitude" in ds.coords and "longitude" in ds.coords:
            n_lat = ds["latitude"].size
            n_lon = ds["longitude"].size
            report.summary["grid"] = [n_lat, n_lon]
            if n_lat < 2 or n_lon < 2:
                report.add(
                    "error", "GRID_TOO_SMALL", "Grid spasial terlalu kecil",
                    f"Grid {n_lat}x{n_lon}. Dibutuhkan minimal 2x2 agar dapat "
                    "di-resample ke grid Landsat.",
                    field_name="grid",
                )
            elif n_lat * n_lon < 25:
                report.add(
                    "warning", "GRID_COARSE", "Grid spasial sangat kasar",
                    f"Grid {n_lat}x{n_lon}. Setelah di-resample ke ukuran "
                    "Landsat, isinya tidak menambah detail spasial baru dan "
                    "hanya berperan sebagai konteks atmosfer.",
                    field_name="grid",
                )

    finally:
        ds.close()

    return report


# ---------------------------------------------------------------------------
# Validasi array NumPy
# ---------------------------------------------------------------------------

def validate_npy_upload(path: str) -> ValidationReport:
    """Periksa berkas .npy yang di-upload."""
    report = ValidationReport(
        filename=os.path.basename(path), file_type="Array NumPy (.npy)"
    )

    if not os.path.exists(path):
        report.add("error", "FILE_NOT_FOUND", "Berkas tidak ditemukan",
                   f"Path yang diberikan tidak ada: {path}")
        return report

    try:
        arr = np.load(path, allow_pickle=False)
    except ValueError as exc:
        report.add(
            "error", "PICKLE_REFUSED", "Berkas berisi objek Python",
            f"Berkas tidak dapat dimuat dengan aman: {exc}. Simpan ulang "
            "memakai np.save pada array biasa, bukan objek atau dict.",
        )
        return report
    except Exception as exc:
        report.add("error", "UNREADABLE", "Berkas tidak dapat dibaca",
                   f"np.load gagal: {exc}")
        return report

    report.summary["shape"] = list(arr.shape)
    report.summary["dtype"] = str(arr.dtype)

    if arr.ndim not in (2, 3):
        report.add(
            "error", "NDIM", "Jumlah dimensi tidak sesuai",
            f"Array berdimensi {arr.ndim} dengan bentuk {arr.shape}. "
            "Diharapkan 2D (H, W) atau 3D (H, W, C).",
            field_name="ndim",
        )
        return report

    if arr.ndim == 3 and arr.shape[2] not in (1, 3):
        report.add(
            "error", "CHANNELS", "Jumlah kanal tidak sesuai",
            f"Kanal terbaca {arr.shape[2]}. Diharapkan 1 atau 3.",
            field_name="channels",
        )

    if not np.issubdtype(arr.dtype, np.floating):
        report.add(
            "warning", "DTYPE_NOT_FLOAT", "Tipe data bukan float",
            f"Tipe data '{arr.dtype}'. Akan dikonversi ke float32, tetapi "
            "presisi mungkin sudah berkurang bila berasal dari uint8.",
            field_name="dtype",
        )

    if arr.size == 0:
        report.add("error", "EMPTY", "Array kosong", "Tidak ada elemen.")
        return report

    n_nan = int(np.count_nonzero(~np.isfinite(arr)))
    frac_nan = n_nan / arr.size
    report.summary["nan_fraction"] = round(frac_nan, 4)

    if frac_nan > 0.5:
        report.add(
            "error", "MOSTLY_NAN", "Sebagian besar nilai NaN atau Inf",
            f"{frac_nan*100:.1f}% nilai tidak valid. Array ini tidak dapat "
            "dipakai sebagai data latih.",
            field_name="nan",
        )
    elif n_nan > 0:
        report.add(
            "warning", "SOME_NAN", "Terdapat nilai NaN atau Inf",
            f"{frac_nan*100:.2f}% nilai tidak valid. Akan diganti saat "
            "preprocessing, tetapi sebaiknya diperbaiki di sumber.",
            field_name="nan",
        )
    else:
        report.add("info", "NAN_OK", "Tidak ada nilai NaN atau Inf",
                   "Seluruh elemen valid.")

    finite = arr[np.isfinite(arr)]
    if finite.size:
        lo, hi = float(np.min(finite)), float(np.max(finite))
        report.summary["value_range"] = [round(lo, 4), round(hi, 4)]

        if 0.0 <= lo and hi <= 1.0:
            report.add("info", "RANGE_NORMALIZED", "Rentang [0, 1]",
                       "Data ternormalisasi, siap dipakai model.")
        elif TEMP_CELSIUS_MIN <= lo and hi <= TEMP_CELSIUS_MAX:
            report.add("info", "RANGE_CELSIUS", "Rentang menyerupai Celsius",
                       f"{lo:.2f} sampai {hi:.2f} C.")
        elif 150 <= lo and hi <= 400:
            report.add("warning", "RANGE_KELVIN", "Rentang menyerupai Kelvin",
                       f"{lo:.2f} sampai {hi:.2f} K. Konversi ke Celsius "
                       "diperlukan bila dibandingkan dengan Landsat.",
                       field_name="range")
        elif 0 <= lo and hi <= 255:
            report.add(
                "warning", "RANGE_UINT8", "Rentang menyerupai citra 8-bit",
                f"Rentang {lo:.0f} sampai {hi:.0f}. Data ini tampak berasal "
                "dari gambar visual, bukan suhu. Hasil super-resolution tidak "
                "akan bermakna secara termal.",
                field_name="range",
            )
        else:
            report.add(
                "warning", "RANGE_UNKNOWN", "Rentang nilai tidak dikenali",
                f"{lo:.2f} sampai {hi:.2f}. Pastikan satuan dan skala data.",
                field_name="range",
            )

    return report


# ---------------------------------------------------------------------------
# Validasi pasangan Landsat + ERA5
# ---------------------------------------------------------------------------

def validate_pairing(landsat_report: ValidationReport,
                     era5_report: ValidationReport,
                     landsat_date: Optional[str] = None,
                     era5_date: Optional[str] = None) -> ValidationReport:
    """Periksa kecocokan antara data Landsat dan ERA5.

    Fokus pemeriksaan: selisih waktu, cakupan spasial, dan kesiapan kedua
    berkas untuk dipakai bersama.
    """
    report = ValidationReport(
        filename="Landsat + ERA5", file_type="Pemeriksaan pasangan data"
    )

    if not landsat_report.usable:
        report.add("error", "LANDSAT_UNUSABLE", "Data Landsat belum layak",
                   "Perbaiki temuan pada berkas Landsat sebelum memasangkan.")
    if not era5_report.usable:
        report.add("error", "ERA5_UNUSABLE", "Data ERA5 belum layak",
                   "Perbaiki temuan pada berkas ERA5 sebelum memasangkan.")

    # --- Selisih waktu ---
    if landsat_date and era5_date:
        try:
            from datetime import datetime
            fmt_candidates = ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S")
            ld = ed = None
            for fmt in fmt_candidates:
                if ld is None:
                    try:
                        ld = datetime.strptime(landsat_date[:len(fmt) + 2], fmt)
                    except ValueError:
                        pass
                if ed is None:
                    try:
                        ed = datetime.strptime(era5_date[:len(fmt) + 2], fmt)
                    except ValueError:
                        pass
            if ld and ed:
                gap_days = abs((ld - ed).days)
                report.summary["temporal_gap_days"] = gap_days
                if gap_days > MAX_TEMPORAL_GAP_ERROR:
                    report.add(
                        "error", "TEMPORAL_MISMATCH",
                        "Selisih waktu terlalu jauh",
                        f"Landsat {landsat_date} vs ERA5 {era5_date}, selisih "
                        f"{gap_days} hari. ERA5 tidak lagi mewakili kondisi "
                        "atmosfer saat Landsat diambil. Pilih bulan ERA5 yang "
                        "sama dengan tanggal Landsat.",
                        field_name="time",
                    )
                elif gap_days > MAX_TEMPORAL_GAP_WARN:
                    report.add(
                        "warning", "TEMPORAL_GAP",
                        "Selisih waktu cukup jauh",
                        f"Selisih {gap_days} hari. Masih dapat diterima untuk "
                        "konteks bulanan, tetapi sebaiknya dipersempit.",
                        field_name="time",
                    )
                else:
                    report.add("info", "TEMPORAL_OK", "Selisih waktu wajar",
                               f"Selisih {gap_days} hari.")
        except Exception as exc:
            report.add("warning", "DATE_UNPARSED", "Tanggal tidak dapat dibaca",
                       f"Format tanggal tidak dikenali: {exc}",
                       field_name="time")
    else:
        report.add(
            "warning", "DATE_MISSING", "Tanggal akuisisi belum diisi",
            "Isi tanggal Landsat dan periode ERA5 agar selisih waktu dapat "
            "diperiksa. Ini penting untuk membuktikan data sejajar waktu.",
            field_name="time",
        )

    # --- Cakupan spasial ---
    lat_range = era5_report.summary.get("latitude")
    lon_range = era5_report.summary.get("longitude")
    if lat_range and lon_range:
        report.summary["era5_extent"] = {
            "latitude": lat_range, "longitude": lon_range
        }
        report.add(
            "info", "ERA5_EXTENT", "Cakupan ERA5 tercatat",
            f"Latitude {lat_range}, Longitude {lon_range}. Pastikan AOI "
            "Landsat berada di dalam cakupan ini.",
        )

    if not report.errors:
        report.add("info", "PAIR_READY", "Pasangan data siap dipakai",
                   "Tidak ada penghalang untuk menggabungkan kedua berkas.")

    return report


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def validate_upload(path: str) -> ValidationReport:
    """Pilih validator yang sesuai berdasarkan ekstensi berkas."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".tif", ".tiff"):
        return validate_landsat_upload(path)
    if ext in (".nc", ".nc4"):
        return validate_era5_upload(path)
    if ext == ".npy":
        return validate_npy_upload(path)

    report = ValidationReport(filename=os.path.basename(path),
                              file_type="Tidak dikenali")
    report.add(
        "error", "UNSUPPORTED_EXT", "Format berkas tidak didukung",
        f"Ekstensi '{ext}' belum didukung. Format yang dapat di-upload: "
        ".tif/.tiff (Landsat ST_B10), .nc (ERA5 t2m), .npy (array NumPy).",
        field_name="extension",
    )
    return report


def validate_many(paths: List[str]) -> List[ValidationReport]:
    """Validasi beberapa berkas sekaligus."""
    return [validate_upload(p) for p in paths]
