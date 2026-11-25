"""Preprocessing pipeline for thermal image super-resolution."""
import os

import numpy as np
import rasterio


# --------------------------------------------------------------------------- #
#  Konstanta konversi suhu
# --------------------------------------------------------------------------- #

# Landsat Collection 2 Level-2 Surface Temperature (USGS resmi)
LANDSAT_ST_SCALE = 0.00341802
LANDSAT_ST_OFFSET = 149.0

# ERA5-Land temperature_2m (Kelvin)
ERA5_KELVIN_OFFSET = 273.15


def landsat_dn_to_celsius(dn: np.ndarray) -> np.ndarray:
    """Konversi DN Landsat C2 L2 ST_B10 ke Celsius.

    Formula USGS: ST(K) = DN * 0.00341802 + 149.0
    Celsius = Kelvin - 273.15

    Args:
        dn: Raw digital numbers (uint16)

    Returns:
        Temperature in Celsius (float32)
    """
    temp_k = dn.astype(np.float32) * LANDSAT_ST_SCALE + LANDSAT_ST_OFFSET
    return temp_k - ERA5_KELVIN_OFFSET


def era5_kelvin_to_celsius(kelvin: np.ndarray) -> np.ndarray:
    """Konversi ERA5-Land temperature_2m dari Kelvin ke Celsius.

    Args:
        kelvin: Temperature in Kelvin (float)

    Returns:
        Temperature in Celsius (float32)
    """
    return kelvin.astype(np.float32) - ERA5_KELVIN_OFFSET


def load_landsat_st(filepath: str) -> np.ndarray:
    """Load Landsat ST_B10 GeoTIFF dan konversi ke Celsius.

    Pixel dengan DN=0 (NoData) di-set ke 0.0 (bukan NaN) untuk efisiensi memori.
    Gunakan load_landsat_st_nan() untuk versi dengan NaN masking.

    Args:
        filepath: Path ke file GeoTIFF

    Returns:
        Surface temperature in Celsius (float32), NoData=0.0
    """
    with rasterio.open(filepath) as src:
        dn = src.read(1)
        nodata = src.nodata

    temp_c = landsat_dn_to_celsius(dn)

    # Mask NoData: DN=0, nodata value, atau NaN -> set ke 0 (hemat memori)
    mask = (dn == 0) | np.isnan(dn)
    if nodata is not None:
        mask |= (dn == nodata)
    temp_c[mask] = 0.0

    return temp_c


def load_landsat_st_nan(filepath: str) -> np.ndarray:
    """Load Landsat ST_B10 GeoTIFF dan konversi ke Celsius (dengan NaN masking).

    Args:
        filepath: Path ke file GeoTIFF

    Returns:
        Surface temperature in Celsius (float32), NoData=NaN
    """
    with rasterio.open(filepath) as src:
        dn = src.read(1)
        nodata = src.nodata

    temp_c = landsat_dn_to_celsius(dn)

    mask = (dn == 0)
    if nodata is not None:
        mask |= (dn == nodata)
    temp_c[mask] = np.nan

    return temp_c


def load_era5_temperature(filepath: str) -> np.ndarray:
    """Load ERA5-Land temperature_2m GeoTIFF dan konversi ke Celsius.

    Pixel NoData di-set ke 0.0 (bukan NaN) untuk efisiensi memori.

    Args:
        filepath: Path ke file GeoTIFF

    Returns:
        Temperature in Celsius (float32), NoData=0.0
    """
    with rasterio.open(filepath) as src:
        kelvin = src.read(1)
        nodata = src.nodata

    temp_c = era5_kelvin_to_celsius(kelvin)

    mask = (kelvin <= 0) | np.isnan(kelvin)
    if nodata is not None:
        mask |= (kelvin == nodata)
    temp_c[mask] = 0.0

    return temp_c


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Normalize image to [0, 1] range.

    Args:
        image: Raw image array (H, W, C)

    Returns:
        Normalized image in [0, 1]
    """
    img = image.astype(np.float32)
    mx = img.max()
    if mx <= 1.0:
        return img
    if mx <= 255.0:
        return img / 255.0
    return img / mx


def resize_image(img: np.ndarray, target_size: tuple) -> np.ndarray:
    """Resize image to target dimensions.

    Args:
        img: Input image (H, W, C)
        target_size: (height, width) target

    Returns:
        Resized image
    """
    from skimage.transform import resize
    resized = resize(img, target_size, anti_aliasing=True, preserve_range=True)
    return resized.astype(np.float32)


def make_lr(hr: np.ndarray, scale: int = 4, mode: str = "bicubic",
            valid_mask: np.ndarray | None = None) -> np.ndarray:
    """Buat LR dari HR dengan protokol degradasi KANONIK.

    mode="bicubic"   -> skimage resize order=3 + anti_aliasing (DIPAKAI UNTUK
                        DATASET & PELATIHAN mulai 2026-10-28). Ini yang tertulis
                        di metodologi: penurunan skala bicubic 4x.
    mode="subsample" -> hr[::scale, ::scale] (point sampling). Protokol LAMA
                        (dataset yang dipakai sampai 2026-10-27) — disimpan
                        hanya supaya hasil lama tetap bisa direproduksi.

    Catatan penting: sebelum 2026-10-28 skrip preprocessing menulis LR dengan
    subsampling, sementara dokumen menyebut bicubic. Fungsi ini menyatukan
    definisi supaya GUI, preprocessing, dan pelatihan memakai hal yang sama.
    """
    import numpy as np
    from skimage.transform import resize

    hr = np.asarray(hr)
    if mode == "subsample":
        return np.ascontiguousarray(hr[::scale, ::scale])
    if mode != "bicubic":
        raise ValueError(f"mode degradasi tidak dikenal: {mode}")

    src = hr
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.shape != hr.shape[:2]:
            dh, dw = hr.shape[0] - vm.shape[0], hr.shape[1] - vm.shape[1]
            if dh < 0 or dw < 0:
                raise ValueError(f"valid_mask {vm.shape} lebih besar dari citra {hr.shape[:2]}")
            vm = np.pad(vm, ((0, dh), (0, dw)), mode="constant", constant_values=False)
        # Isi piksel tidak valid dengan rata-rata piksel VALID patch ini SEBELUM
        # resize: tanpa ini, nilai 0/NaN di area awan ikut tersebar ke piksel
        # valid oleh kernel bicubic (kebocoran yang sama seperti di GUI).
        # Nilai isian ini TIDAK pernah dinilai: loss/metrik memakai mask.
        if (~vm).any() and vm.any():
            isi = hr[vm].mean(axis=0)
            src = hr.copy()
            src[~vm] = isi
    h, w = src.shape[:2]
    out = (max(1, h // scale), max(1, w // scale)) + tuple(src.shape[2:])
    lr = resize(src, out, order=3, anti_aliasing=True, preserve_range=True)
    return lr.astype(np.float32)


def degrade_image(hr_img: np.ndarray, scale: int = 4) -> np.ndarray:
    """Create a low-resolution version via downscale then upscale back
    (synthetic degradation / Opsi 2 self-supervised target strategy).

    Args:
        hr_img: High-resolution image (H, W, C) in [0, 1]
        scale: Downscaling factor

    Returns:
        Low-resolution image restored to HR shape (bicubic baseline input)
    """
    from skimage.transform import resize
    h, w = hr_img.shape[:2]
    lr_h, lr_w = max(1, h // scale), max(1, w // scale)
    lr = resize(hr_img, (lr_h, lr_w), order=3,
                anti_aliasing=True, preserve_range=True)
    lr_up = resize(lr, (h, w), order=3, anti_aliasing=False, preserve_range=True)
    return lr_up.astype(np.float32)


def augment_image(img: np.ndarray, horizontal_flip: bool = True,
                 vertical_flip: bool = False) -> np.ndarray:
    """Apply flips for data augmentation.

    Args:
        img: Input image (H, W, C)
        horizontal_flip: Whether to flip horizontally
        vertical_flip: Whether to flip vertically

    Returns:
        Augmented image
    """
    if horizontal_flip:
        img = np.fliplr(img).copy()
    if vertical_flip:
        img = np.flipud(img).copy()
    return img


def to_tensor(img: np.ndarray):
    """Convert HWC numpy to CHW torch tensor."""
    import torch
    if img.ndim != 3:
        raise ValueError(f"Expected (H, W, C), got shape {img.shape}")
    img = np.transpose(img, (2, 0, 1))
    return torch.from_numpy(img.astype(np.float32))


# --------------------------------------------------------------------------- #
#  Cloud masking (QA_PIXEL) — integrasi preprocessing
# --------------------------------------------------------------------------- #

def find_qa_sidecar(st_path: str) -> str | None:
    """Cari band QA_PIXEL pendamping untuk sebuah scene ST_B10.

    Urutan pencarian (tanpa mengubah file mentah):
      1. <stem>_QA_PIXEL.tif di folder yang sama
      2. dataset/interim/cloud_masked/<stem>_QA_PIXEL.tif
      3. dataset/interim/cloud_masked/<stem>.tif (ekspor gabungan)

    Pencarian **tidak membedakan huruf besar/kecil**. Berkas unduhan langsung dari
    USGS memakai ekstensi huruf besar (`..._ST_B10.TIF` + `..._QA_PIXEL.TIF`),
    sedangkan kode ini dulu hanya menyusun kandidat berekstensi `.tif` kecil.
    Di Windows `Path.exists()` tidak peka huruf sehingga bug itu tersembunyi; di
    Linux (server kampus) sidecar tidak ditemukan, `qa_available` menjadi False,
    dan masking QA_PIXEL tidak berjalan padahal berkasnya ada.
    """
    import os
    from pathlib import Path

    p = Path(st_path)
    stem = p.stem.replace("_ST_B10", "")
    root = Path(__file__).resolve().parents[3]
    dir_utama = p.parent
    dir_interim = root / "dataset" / "interim" / "cloud_masked"

    # (folder, daftar nama berkas yang dicari) — dicoba berurutan
    rencana = [
        (dir_utama, [f"{stem}_QA_PIXEL.tif", f"{p.stem}_QA_PIXEL.tif"]),
        (dir_interim, [f"{stem}_QA_PIXEL.tif", f"{stem}.tif"]),
    ]

    # 1) coba nama persis (cepat, kasus paling umum)
    for folder, nama_list in rencana:
        for nama in nama_list:
            c = folder / nama
            if c.exists():
                return str(c)

    # 2) coba tanpa membedakan huruf besar/kecil
    for folder, nama_list in rencana:
        try:
            isi = os.listdir(folder)
        except OSError:
            continue
        peta = {f.lower(): f for f in isi}
        for nama in nama_list:
            asli = peta.get(nama.lower())
            if asli:
                return str(folder / asli)

    return None


def load_landsat_st_masked(st_path: str, qa_path: str | None = None,
                           radsat_path: str | None = None,
                           config=None):
    """Muat ST_B10 → Celsius + mask valid (QA_PIXEL bila ada).

    Aturan penting:
      * nilai mentah TIDAK diubah;
      * piksel tidak valid menjadi NaN (bukan 0) supaya tidak mencemari
        statistik, normalisasi, training, dan metrik;
      * bila QA_PIXEL tidak tersedia, mask hanya mengandalkan validitas DN dan
        `info["notes"]` menyatakan bahwa awan TIDAK dimask (jujur, tanpa klaim
        cloud-free).

    Returns:
        (temp_c_masked, valid_mask, info) — temp_c_masked float32 bernilai NaN
        di piksel tidak valid; `info` dari cloud_masking + statistik suhu valid.
    """
    from .cloud_masking import (CloudMaskConfig, apply_mask,
                                build_landsat_c2_valid_mask, masked_statistics)

    cfg = config or CloudMaskConfig()
    if qa_path is None:
        qa_path = find_qa_sidecar(st_path)

    with rasterio.open(st_path) as src:
        dn = src.read(1)
        nodata = src.nodata

    qa = None
    if qa_path and os.path.exists(qa_path):  # noqa: F821 (os diimpor di atas)
        with rasterio.open(qa_path) as qsrc:
            qa = qsrc.read(1)

    rad = None
    if radsat_path and os.path.exists(radsat_path):  # noqa: F821
        with rasterio.open(radsat_path) as rsrc:
            rad = rsrc.read(1)

    temp_c = landsat_dn_to_celsius(dn)
    valid, info = build_landsat_c2_valid_mask(qa_pixel=qa, st_b10=dn,
                                              qa_radsat=rad, config=cfg,
                                              nodata=nodata)
    masked = apply_mask(temp_c, valid, fill_value=np.nan)
    info["qa_path"] = qa_path if (qa_path and os.path.exists(qa_path)) else None  # noqa: F821
    info["temperature_stats_valid_only"] = masked_statistics(temp_c, valid)
    return masked, valid, info


def load_landsat_st_from_array(dn, qa_pixel=None, config=None, nodata=None):
    """Versi array (dipakai patch pipeline & GUI) — Celsius + mask valid + info."""
    from .cloud_masking import (CloudMaskConfig, apply_mask,
                                build_landsat_c2_valid_mask, masked_statistics)

    cfg = config or CloudMaskConfig()
    temp_c = landsat_dn_to_celsius(np.asarray(dn))
    valid, info = build_landsat_c2_valid_mask(qa_pixel=qa_pixel, st_b10=dn,
                                              config=cfg, nodata=nodata)
    masked = apply_mask(temp_c, valid, fill_value=np.nan)
    info["temperature_stats_valid_only"] = masked_statistics(temp_c, valid)
    return masked, valid, info
