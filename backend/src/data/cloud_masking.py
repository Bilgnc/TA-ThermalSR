"""Cloud masking Landsat Collection 2 Level-2 berbasis band QA_PIXEL.

Modul ini menyediakan DUA konsep yang dipisah tegas:

1. **Cloud masking** — deteksi & pengecualian piksel fill, dilated cloud,
   cirrus, cloud, cloud shadow (dan opsional snow) memakai QA_PIXEL.
   Piksel yang ter-mask TIDAK diisi; nilainya menjadi NoData/NaN.

2. **Cloud-free compositing** — hanya bila ada beberapa scene yang sesuai
   temporal. Piksel cloudy diganti agregasi observasi valid lain (median).
   Hasilnya WAJIB dilabeli "temporal composite", bukan rekonstruksi.

Istilah "cloud removal"/"inpainting" TIDAK dipakai: modul ini tidak menebak
nilai suhu di piksel awan.

Referensi bit (USGS Landsat Collection 2 Level-2 QA_PIXEL):
    bit 0 Fill | 1 Dilated Cloud | 2 Cirrus | 3 Cloud | 4 Cloud Shadow
    bit 5 Snow | 6 Clear | 7 Water
QA_RADSAT (saturasi/terrain):
    bit 0 Fill | 1 Terrain Occlusion | 2 Blue | 3 Green | 4 Red | 5 NIR
    bit 6 SWIR1 | 7 SWIR2 | 8 TIR1 | 9 TIR2 | 10 Dropped
"""
from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
#  Definisi bit
# --------------------------------------------------------------------------- #
QA_PIXEL_BITS: Dict[str, int] = {
    "fill": 0,
    "dilated_cloud": 1,
    "cirrus": 2,
    "cloud": 3,
    "cloud_shadow": 4,
    "snow": 5,
    "clear": 6,
    "water": 7,
}

# Bit yang selalu dimask (kualitas data tidak layak jadi input training)
DEFAULT_MASK_BITS: Tuple[str, ...] = (
    "fill", "dilated_cloud", "cirrus", "cloud", "cloud_shadow",
)

QA_RADSAT_BITS: Dict[str, int] = {
    "fill": 0,
    "terrain_occlusion": 1,
    "saturation_blue": 2, "saturation_green": 3, "saturation_red": 4,
    "saturation_nir": 5, "saturation_swir1": 6, "saturation_swir2": 7,
    "saturation_tir1": 8, "saturation_tir2": 9, "dropped": 10,
}

# Bit QA_RADSAT yang relevan untuk ST_B10 (band termal TIR-1)
RADSAT_THERMAL_BIT = QA_RADSAT_BITS["saturation_tir1"]

QA_BITMASK: int = int(sum(1 << QA_PIXEL_BITS[b] for b in DEFAULT_MASK_BITS))


# --------------------------------------------------------------------------- #
#  Konfigurasi
# --------------------------------------------------------------------------- #
@dataclass
class CloudMaskConfig:
    """Konfigurasi masking (default mengikuti `configs/exp_001.yaml`)."""

    enabled: bool = True
    source: str = "qa_pixel"
    mask_fill: bool = True
    mask_dilated_cloud: bool = True
    mask_cirrus: bool = True
    mask_cloud: bool = True
    mask_cloud_shadow: bool = True
    mask_snow: bool = False                      # default aman untuk Indonesia
    mask_radsat_saturation: bool = True          # legacy: semua bit RADSAT
    # D.4: rincian opsional. None = ikut mask_radsat_saturation (perilaku lama),
    # True/False = atur per bit. Default None membuat angka lama tidak berubah.
    mask_radsat_tir1: Optional[bool] = None
    mask_radsat_terrain: Optional[bool] = None
    mask_radsat_dropped: Optional[bool] = None
    mask_dn_invalid: bool = True                 # DN<=0 / NaN = tidak valid
    minimum_valid_fraction_per_patch: float = 0.80
    temporal_composite_enabled: bool = False
    temporal_composite_method: str = "median"
    temporal_composite_status: str = "PENDING_SUPERVISOR_APPROVAL"

    @property
    def radsat_bits(self) -> Tuple[str, ...]:
        """Nama bit RADSAT yang benar-benar dimask (D.4).

        Satu flag lama (`mask_radsat_saturation`) memask tiga bit sekaligus:
        saturasi TIR-1, terrain occlusion, dan dropped pixel. Itu menyamakan
        tiga masalah berbeda; kini tiap bit bisa diatur sendiri, dengan default
        yang identik dengan perilaku lama.
        """
        pasangan = (("saturation_tir1", self.mask_radsat_tir1),
                    ("terrain_occlusion", self.mask_radsat_terrain),
                    ("dropped", self.mask_radsat_dropped))
        return tuple(nama for nama, nilai in pasangan
                     if (self.mask_radsat_saturation if nilai is None else nilai))

    @property
    def active_bits(self) -> Tuple[str, ...]:
        bits = []
        for name, flag in (("fill", self.mask_fill),
                           ("dilated_cloud", self.mask_dilated_cloud),
                           ("cirrus", self.mask_cirrus),
                           ("cloud", self.mask_cloud),
                           ("cloud_shadow", self.mask_cloud_shadow),
                           ("snow", self.mask_snow)):
            if flag:
                bits.append(name)
        return tuple(bits)

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]], *,
                  strict: bool = False) -> "CloudMaskConfig":
        """Bangun config dari blok YAML (`cloud_mask:` di exp_001.yaml).

        Kunci yang tidak dikenal TIDAK lagi dibuang diam-diam: dulu salah ketik
        seperti `mask_cloudd` diabaikan tanpa jejak, sehingga pengguna mengira
        masking aktif padahal default yang dipakai. Kini dipanggil dengan
        peringatan (atau ValueError bila strict=True).
        """
        if not cfg:
            return cls()
        from dataclasses import fields
        known = {f.name for f in fields(cls)}
        asing = sorted(k for k in cfg if k not in known and k != "temporal_composite")
        if asing:
            pesan = (f"cloud_mask: kunci tidak dikenal diabaikan: {asing}. "
                     f"Kunci yang sah: {sorted(known)}")
            if strict:
                raise ValueError(pesan)
            warnings.warn(pesan, UserWarning, stacklevel=2)
        kwargs = {k: v for k, v in cfg.items() if k in known and not isinstance(v, dict)}
        obj = cls(**kwargs)
        temporal = cfg.get("temporal_composite") or {}
        if temporal:
            obj.temporal_composite_enabled = bool(temporal.get("enabled", False))
            obj.temporal_composite_method = str(temporal.get("method", "median"))
            obj.temporal_composite_status = str(
                temporal.get("status", "PENDING_SUPERVISOR_APPROVAL"))
        return obj

    def signature(self) -> str:
        """String stabil untuk key cache (tanpa field turunan seperti qa_bitmask)."""
        import json as _json
        return _json.dumps(asdict(self), sort_keys=True)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["active_bits"] = list(self.active_bits)
        d["qa_bitmask"] = int(sum(1 << QA_PIXEL_BITS[b] for b in self.active_bits))
        return d


def load_cloud_mask_config(path: str, *, strict: bool = False) -> "CloudMaskConfig":
    """Baca blok `cloud_mask:` dari config YAML.

    Satu sumber untuk skrip praproses DAN GUI: dulu GUI membuat
    `CloudMaskConfig()` default sehingga yaml tidak berpengaruh sama sekali,
    sedangkan skrip memakai yaml -> QC di GUI dan di dataset bisa berbeda.
    Bila berkas tidak ada, dipakai default aman + peringatan.
    """
    import os

    import yaml

    if not os.path.exists(path):
        warnings.warn(f"config cloud_mask tidak ditemukan: {path} — memakai default",
                      UserWarning, stacklevel=2)
        return CloudMaskConfig()
    with open(path, "r", encoding="utf-8") as f:
        isi = yaml.safe_load(f) or {}
    return CloudMaskConfig.from_dict(isi.get("cloud_mask"), strict=strict)


# --------------------------------------------------------------------------- #
#  1. Decode QA_PIXEL
# --------------------------------------------------------------------------- #
def decode_qa_pixel(qa_array: np.ndarray,
                    bits: Optional[Iterable[str]] = None) -> Dict[str, np.ndarray]:
    """Decode band QA_PIXEL menjadi mask boolean per flag.

    Args:
        qa_array: array QA_PIXEL (uint16/int), nilai mentah per piksel.
        bits: nama flag yang diinginkan (default: semua flag di QA_PIXEL_BITS).

    Returns:
        dict {nama_flag: mask boolean} dengan bentuk sama seperti qa_array.
    """
    qa = np.asarray(qa_array)
    # FIX (2026-10-28): QA non-integer (float/NaN) dulu di-cast apa adanya ->
    # NaN menjadi 0, dan 0 berarti SEMUA bit 0 = "clear", sehingga piksel tanpa
    # nilai QA terbaca valid. Bit fill QA_PIXEL = 1, jadi NaN/Inf dipetakan ke
    # nilai 1 (fill aktif) supaya piksel itu invalid.
    if not np.issubdtype(qa.dtype, np.integer):
        bukan_valid = ~np.isfinite(qa)
        if bukan_valid.any():
            qa = np.where(bukan_valid, 1, qa)
        qa = qa.astype(np.int64)
    # Catatan konvensi: nilai QA 0 diperlakukan sebagai "clear" (dipakai data
    # sintetis di suite tes dan sebagian sidecar lama). Di produk Landsat C2
    # nilai 0 tidak muncul; fill selalu bernilai >= 1 (bit 0 aktif).
    names = tuple(bits) if bits is not None else tuple(QA_PIXEL_BITS.keys())
    unknown = [b for b in names if b not in QA_PIXEL_BITS]
    if unknown:
        raise ValueError(f"flag QA_PIXEL tidak dikenal: {unknown}")
    return {name: ((qa >> QA_PIXEL_BITS[name]) & 1).astype(bool) for name in names}


def decode_qa_radsat(qa_radsat: np.ndarray,
                     bits: Optional[Iterable[str]] = None) -> Dict[str, np.ndarray]:
    """Decode band QA_RADSAT (saturasi/terrain/dropped) menjadi mask boolean."""
    qa = np.asarray(qa_radsat)
    if not np.issubdtype(qa.dtype, np.integer):
        qa = qa.astype(np.int64)
    names = tuple(bits) if bits is not None else tuple(QA_RADSAT_BITS.keys())
    unknown = [b for b in names if b not in QA_RADSAT_BITS]
    if unknown:
        raise ValueError(f"flag QA_RADSAT tidak dikenal: {unknown}")
    return {name: ((qa >> QA_RADSAT_BITS[name]) & 1).astype(bool) for name in names}


# --------------------------------------------------------------------------- #
#  2. Valid mask gabungan
# --------------------------------------------------------------------------- #
def build_landsat_c2_valid_mask(
    qa_pixel: Optional[np.ndarray] = None,
    st_b10: Optional[np.ndarray] = None,
    qa_radsat: Optional[np.ndarray] = None,
    config: Optional[CloudMaskConfig] = None,
    nodata: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Bangun mask valid (True = boleh dipakai) dari QA_PIXEL + kondisi ST_B10.

    Args:
        qa_pixel: band QA_PIXEL (None bila tidak tersedia).
        st_b10: band ST_B10 mentah (DN) untuk memeriksa fill/DN tidak valid.
        qa_radsat: band QA_RADSAT opsional (saturasi/terrain/dropped).
        config: CloudMaskConfig; default CloudMaskConfig().
        nodata: nilai nodata dari metadata GeoTIFF (opsional).

    Returns:
        (valid_mask, info) — `info` berisi:
            source            : "qa_pixel" | "st_b10_only" | "none"
            qa_available      : bool
            flags             : dict per-flag (mask boolean + jumlah piksel)
            n_pixels          : int
            valid_pixels      : int
            valid_fraction    : float
            notes             : list[str] (peringatan jujur, mis. QA hilang)
    """
    cfg = config or CloudMaskConfig()
    notes: list[str] = []
    flags: Dict[str, Any] = {}

    # --- bentuk dasar dari ST_B10 ---
    if st_b10 is not None:
        st = np.asarray(st_b10)
        shape = st.shape
        dn_invalid = ~np.isfinite(st)
        if cfg.mask_dn_invalid:
            dn_invalid |= (st <= 0)
        if nodata is not None:
            dn_invalid |= (st == nodata)
    elif qa_pixel is not None:
        shape = np.asarray(qa_pixel).shape
        dn_invalid = np.zeros(shape, dtype=bool)
    else:
        raise ValueError("butuh minimal salah satu: qa_pixel atau st_b10")

    valid = ~dn_invalid
    if cfg.mask_dn_invalid and st_b10 is not None:
        flags["dn_invalid"] = {"mask": dn_invalid,
                               "count": int(dn_invalid.sum())}

    # --- QA_PIXEL ---
    source = "st_b10_only"
    if not cfg.enabled:
        notes.append("cloud_mask.enabled=false → hanya validitas DN yang dipakai.")
    elif qa_pixel is None:
        notes.append(
            "QA_PIXEL tidak tersedia: cloud/cirrus/shadow TIDAK dimask. "
            "Piksel awan tidak boleh diklaim sebagai suhu valid."
        )
    else:
        source = "qa_pixel"
        qa_arr = np.asarray(qa_pixel)
        if qa_arr.shape != shape:
            raise ValueError(f"bentuk QA_PIXEL {qa_arr.shape} != bentuk ST_B10 {shape}")
        # NaN/Inf pada QA bukan klasifikasi sah. Penanganan di decode_qa_pixel
        # hanya berlaku bila bit "fill" ikut di-decode, jadi di sini dipaksa
        # eksplisit: apa pun config.active_bits, piksel non-hingga = invalid.
        qa_nonfinite = ~np.isfinite(qa_arr)
        if qa_nonfinite.any():
            flags["qa_nonfinite"] = {"mask": qa_nonfinite,
                                     "count": int(qa_nonfinite.sum())}
            valid &= ~qa_nonfinite
        decoded = decode_qa_pixel(qa_pixel, bits=cfg.active_bits)
        for name, mask in decoded.items():
            flags[name] = {"mask": mask, "count": int(mask.sum())}
            valid &= ~mask

    # --- QA_RADSAT (saturasi termal) ---
    if qa_radsat is not None:
        rad = decode_qa_radsat(qa_radsat,
                               bits=("saturation_tir1", "terrain_occlusion", "dropped"))
        bits_aktif = set(cfg.radsat_bits)
        for name, mask in rad.items():
            flags[f"radsat_{name}"] = {"mask": mask, "count": int(mask.sum())}
            if name in bits_aktif:
                valid &= ~mask

    n_pixels = int(valid.size)
    valid_pixels = int(valid.sum())
    info: Dict[str, Any] = {
        "source": source,
        "qa_available": qa_pixel is not None,
        "config": cfg.to_dict(),
        "flags": flags,
        "n_pixels": n_pixels,
        "valid_pixels": valid_pixels,
        "valid_fraction": float(valid_pixels / n_pixels) if n_pixels else 0.0,
        "notes": notes,
    }
    return valid, info


# --------------------------------------------------------------------------- #
#  3. Terapkan mask
# --------------------------------------------------------------------------- #
def apply_mask(array: np.ndarray, valid_mask: np.ndarray,
               fill_value: float = np.nan) -> np.ndarray:
    """Kembalikan salinan `array` (float) dengan piksel tidak valid = fill_value.

    PENTING: jangan memakai 0 sebagai fill sebelum mask disimpan — nol ikut
    terhitung sebagai suhu dan mencemari statistik/metrik/training.
    """
    arr = np.asarray(array).astype(np.float32, copy=True)
    vm = np.asarray(valid_mask, dtype=bool)
    if vm.shape != arr.shape:
        raise ValueError(f"bentuk mask {vm.shape} != array {arr.shape}")
    arr[~vm] = fill_value
    return arr


def masked_statistics(array: np.ndarray, valid_mask: np.ndarray) -> Dict[str, float]:
    """Statistik suhu HANYA dari piksel valid."""
    arr = np.asarray(array, dtype=np.float64)
    vm = np.asarray(valid_mask, dtype=bool)
    vals = arr[vm]
    if vals.size == 0:
        return {"n": 0, "min": float("nan"), "max": float("nan"),
                "mean": float("nan"), "median": float("nan"), "std": float("nan")}
    return {"n": int(vals.size), "min": float(vals.min()), "max": float(vals.max()),
            "mean": float(vals.mean()), "median": float(np.median(vals)),
            "std": float(vals.std())}


# --------------------------------------------------------------------------- #
#  4. Ringkasan / QC
# --------------------------------------------------------------------------- #
def summarize_mask(valid_mask: np.ndarray,
                   flags: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Ringkasan mask siap-tampil (GUI/laporan).

    Returns dict: valid_fraction, valid_pixels, n_pixels, per-flag fraction,
    dan `cloud_related_fraction` (cloud+cirrus+dilated+shadow).
    """
    vm = np.asarray(valid_mask, dtype=bool)
    n = int(vm.size)
    valid = int(vm.sum())
    out: Dict[str, Any] = {
        "n_pixels": n,
        "valid_pixels": valid,
        "invalid_pixels": n - valid,
        "valid_fraction": float(valid / n) if n else 0.0,
        "flags": {},
    }
    cloud_names = ("cloud", "cirrus", "dilated_cloud", "cloud_shadow")
    cloud_sum = 0          # penjumlahan per-flag (lama; SALAH bila bit tumpang-tindih)
    cloud_union = None     # gabungan mask sebenarnya
    ada_mask = 0
    if flags:
        for name, payload in flags.items():
            # payload dari build_landsat_c2_valid_mask berbentuk
            # {"mask": ndarray bool, "count": int}; bentuk lama boleh int saja.
            mask = payload.get("mask") if isinstance(payload, Mapping) else None
            count = payload["count"] if isinstance(payload, Mapping) else int(payload)
            out["flags"][name] = {"count": int(count),
                                  "fraction": float(count / n) if n else 0.0}
            if name in cloud_names:
                cloud_sum += int(count)
                if mask is not None:
                    m = np.asarray(mask, dtype=bool)
                    # Guard bentuk: np.logical_or akan melempar ValueError tanpa
                    # konteks, atau (bila broadcast-able, mis. (H,1)) salah diam-diam.
                    if m.shape != vm.shape:
                        raise ValueError(
                            f"bentuk mask flag '{name}' {m.shape} != bentuk "
                            f"valid_mask {vm.shape}")
                    cloud_union = m if cloud_union is None else np.logical_or(cloud_union, m)
                    ada_mask += 1
    # FIX (2026-10-28): flag QA_PIXEL TUMPANG-TINDIH (satu piksel bisa cloud
    # sekaligus shadow/cirrus), jadi menjumlahkan count per-flag melebih-hitung.
    # Yang benar: gabungan (OR) mask. Penjumlahan hanya dipakai sebagai cadangan
    # bila pemanggil tidak menyertakan mask, dan ditandai eksplisit.
    if cloud_union is not None:
        cloud_total = int(cloud_union.sum())
        metode = "union"
        if ada_mask < sum(1 for k in (flags or {}) if k in cloud_names):
            metode = "union_partial"      # sebagian flag tak punya mask
    else:
        cloud_total = cloud_sum
        metode = "sum_counts_fallback"
    out["cloud_related_pixels"] = cloud_total
    out["cloud_related_fraction"] = float(cloud_total / n) if n else 0.0
    out["cloud_related_method"] = metode
    return out


def patch_valid_counts(valid_mask: np.ndarray, patch_size: int) -> np.ndarray:
    """Jumlah piksel valid per blok patch_size x patch_size (tanpa integral image).

    Versi lama memakai integral image float64 seukuran scene: untuk scene Landsat
    13486 x 37108 itu = 3,73 GiB dan bisa gagal (ArrayMemoryError) di mesin 8 GB.
    Di sini mask di-reshape menjadi grid patch (view, bukan salinan) lalu dijumlah
    per blok: memori O(n_h x n_w) saja.

    Args:
        valid_mask: array bool (h, w). Bagian yang tidak habis dibagi dipotong.
        patch_size: ukuran patch (piksel).

    Returns:
        array int64 (n_h, n_w) berisi jumlah piksel valid tiap patch.
    """
    vm = np.asarray(valid_mask, dtype=bool)
    if vm.ndim != 2:
        raise ValueError(f"valid_mask harus 2D, dapat {vm.shape}")
    h, w = vm.shape
    n_h, n_w = h // patch_size, w // patch_size
    if n_h == 0 or n_w == 0:
        raise ValueError(f"citra {vm.shape} lebih kecil dari patch {patch_size}")
    blok = vm[:n_h * patch_size, :n_w * patch_size]
    return blok.reshape(n_h, patch_size, n_w, patch_size).sum(axis=(1, 3), dtype=np.int64)


def patch_valid_fractions(valid_mask: np.ndarray, patch_size: int,
                          stride: Optional[int] = None) -> np.ndarray:
    """Fraksi piksel valid untuk setiap patch grid (untuk seleksi/rejeksi)."""
    vm = np.asarray(valid_mask, dtype=bool)
    if patch_size <= 0:
        raise ValueError("patch_size harus > 0")
    stride = stride or patch_size
    h, w = vm.shape
    n_h = 1 + max(0, (h - patch_size)) // stride
    n_w = 1 + max(0, (w - patch_size)) // stride
    out = np.zeros((max(n_h, 0), max(n_w, 0)), dtype=np.float32)
    total = float(patch_size * patch_size)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            y0, x0 = i * stride, j * stride
            out[i, j] = float(vm[y0:y0 + patch_size, x0:x0 + patch_size].sum()) / total
    return out


def select_patch_origins(valid_mask: np.ndarray, patch_size: int,
                         min_valid_fraction: float,
                         stride: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Kembalikan koordinat (rows, cols) patch yang lolos ambang valid fraction."""
    frac = patch_valid_fractions(valid_mask, patch_size, stride=stride)
    idx = np.where(frac >= float(min_valid_fraction))
    stride = stride or patch_size
    rows = idx[0] * stride
    cols = idx[1] * stride
    return rows, cols


def reject_low_valid_patches(valid_mask: np.ndarray, patch_size: int,
                             min_valid_fraction: float,
                             stride: Optional[int] = None) -> Dict[str, Any]:
    """Ringkas keputusan patch: diterima vs ditolak karena valid fraction rendah."""
    frac = patch_valid_fractions(valid_mask, patch_size, stride=stride)
    if frac.size == 0:
        return {"n_patches": 0, "accepted": 0, "rejected": 0,
                "min_valid_fraction": float(min_valid_fraction)}
    ok = frac >= float(min_valid_fraction)
    return {
        "n_patches": int(frac.size),
        "accepted": int(ok.sum()),
        "rejected": int((~ok).sum()),
        "accepted_fraction": float(ok.mean()),
        "min_valid_fraction": float(min_valid_fraction),
        "valid_fraction_stats": {
            "min": float(frac.min()), "max": float(frac.max()),
            "mean": float(frac.mean()),
        },
    }


# --------------------------------------------------------------------------- #
#  5. Cloud-free temporal composite (BUKAN rekonstruksi)
# --------------------------------------------------------------------------- #
def temporal_median_composite(images: Sequence[np.ndarray],
                              valid_masks: Sequence[np.ndarray],
                              method: str = "median",
                              min_observations: int = 1
                              ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Composite lintas-waktu dari beberapa scene (label: "temporal composite").

    Piksel cloudy pada satu scene digantikan agregasi observasi valid dari
    scene lain. Hasilnya BUKAN data observasi tunggal dan BUKAN rekonstruksi;
    wajib dilabeli "temporal composite" dan statusnya PENDING bila belum
    disetujui pembimbing.

    Args:
        images: daftar array suhu (bentuk sama).
        valid_masks: daftar mask valid (bentuk sama, True = boleh dipakai).
        method: "median" | "mean".
        min_observations: minimal jumlah observasi valid agar piksel dianggap ada.

    Returns:
        (composite, n_observations, info) — piksel dengan observasi < min
        bernilai NaN.
    """
    if len(images) != len(valid_masks):
        raise ValueError("jumlah images dan valid_masks harus sama")
    if not images:
        raise ValueError("butuh minimal satu scene")
    if method not in ("median", "mean"):
        raise ValueError("method harus 'median' atau 'mean'")

    stack = np.stack([np.asarray(im, dtype=np.float32) for im in images])
    masks = np.stack([np.asarray(m, dtype=bool) for m in valid_masks])
    if stack.shape != masks.shape:
        raise ValueError(f"bentuk tidak cocok: images {stack.shape} vs masks {masks.shape}")

    obs = np.where(masks, stack, np.nan)
    n_obs = masks.sum(axis=0).astype(np.int16)
    with np.errstate(all="ignore"):
        if method == "median":
            comp = np.nanmedian(obs, axis=0)
        else:
            comp = np.nanmean(obs, axis=0)
    comp = np.where(n_obs >= int(min_observations), comp, np.nan)

    info = {
        "label": "temporal composite",
        "method": method,
        "n_scenes": len(images),
        "min_observations": int(min_observations),
        "status": "PENDING_SUPERVISOR_APPROVAL",
        "covered_fraction": float(np.isfinite(comp).mean()),
        "n_observations_stats": {
            "min": int(n_obs.min()), "max": int(n_obs.max()),
            "mean": float(n_obs.mean()),
        },
    }
    return comp.astype(np.float32), n_obs, info


# --------------------------------------------------------------------------- #
#  6. Bagian Earth Engine (untuk export_java_gee.py)
# --------------------------------------------------------------------------- #
# Nama flag QA_PIXEL versi Earth Engine (band "QA_PIXEL" pada LC08/LC09 C02 T1_L2)
GEE_QA_MASK_BITS: Tuple[str, ...] = DEFAULT_MASK_BITS
GEE_QA_BITMASK: int = QA_BITMASK


def gee_qa_mask_summary() -> Dict[str, Any]:
    """Ringkasan aturan masking yang dipakai di Earth Engine (dapat diuji offline)."""
    return {
        "qa_band": "QA_PIXEL",
        "bits": [{"name": b, "bit": QA_PIXEL_BITS[b]} for b in GEE_QA_MASK_BITS],
        "bitmask": GEE_QA_BITMASK,
        "expression": "mask = QA_PIXEL & bitmask != 0  → tidak valid",
        "st_bands": ["ST_B10"],
        "extra": "QA_RADSAT TIR-1 saturation ditandai eksplisit (dilaporkan, bukan dibuang diam-diam)",
    }


def add_landsat_c2_cloud_mask(image, keep_bands: Sequence[str] = ("ST_B10",)):
    """Terapkan mask QA_PIXEL pada ee.Image (dipakai export_java_gee.py).

    Mengembalikan (masked_image, summary) dengan `masked_image` sudah di-mask
    (piksel tidak valid menjadi masked/NoData) dan `summary` berisi aturan bit
    untuk laporan audit. Mengimpor `ee` secara lokal agar modul tetap bisa
    diimpor tanpa Earth Engine.
    """
    import importlib
    importlib.import_module("ee")          # dipastikan tersedia saat runtime

    qa = image.select("QA_PIXEL")
    # bitwiseAnd + ne(0) → True berarti piksel buruk
    bad = qa.bitwiseAnd(GEE_QA_BITMASK).neq(0)
    valid = bad.Not()
    masked = image.select(list(keep_bands)).updateMask(valid)
    summary = gee_qa_mask_summary()
    return masked, summary