"""sr_full_scene.py — Tile-based Super-Resolution untuk satu scene Landsat penuh.

Alur:
1. Baca scene input tile-per-tile (512x512 native 30m, overlap 64px biar tidak ada garis)
2. Tiap tile: DN -> Celsius -> normalize -> make_lr (degradasi 4x) -> SR model -> denorm
3. Tulis langsung ke GeoTIFF output via rasterio (incremental, RAM aman)
4. Preview terdekimasi disimpan sebagai PNG untuk cek cepat

Output:
  outputs/sr_fullscene/sr_<scene>_<method>.tif  -- GeoTIFF georeferenced, suhu Celsius float32
  outputs/sr_fullscene/sr_<scene>_<method>_preview.png -- preview 1024px

Catatan ilmiah:
  Output = rekonstruksi reduced-resolution sintetis (protokol DEC-011).
  LR dibuat via bicubic downscale 4x; bukan peningkatan resolusi fisik.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window
from skimage.transform import resize
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from src.data.preprocessing import landsat_dn_to_celsius
from src.models.baseline import bicubic_baseline, nearest_neighbor_baseline
from src.models.residual_thermal_sr import build_model

TEMP_MIN = -10.0
TEMP_MAX = 90.0
SCALE = 4
TILE = 512        # ukuran tile HR (native 30m)
OVERLAP = 64      # overlap antar tile (px) untuk hindari artefak di tepi
INNER = TILE - 2 * OVERLAP  # bagian dalam yang dipakai dari tiap tile


def normalize(arr):
    return np.clip((arr - TEMP_MIN) / (TEMP_MAX - TEMP_MIN), 0.0, 1.0).astype(np.float32)


def denormalize(arr):
    return arr * (TEMP_MAX - TEMP_MIN) + TEMP_MIN


def make_lr(hr_2d):
    h, w = hr_2d.shape
    lr = resize(hr_2d, (h // SCALE, w // SCALE),
                anti_aliasing=True, preserve_range=True)
    return np.nan_to_num(lr, nan=0.0).astype(np.float32)


def run_tile(model, device, hr_norm_2d, method):
    """Jalankan SR pada satu tile 2D (sudah dinormalisasi)."""
    import torch
    h, w = hr_norm_2d.shape
    # Pad ke kelipatan SCALE
    pad_h = (-h) % SCALE
    pad_w = (-w) % SCALE
    if pad_h or pad_w:
        hr_norm_2d = np.pad(hr_norm_2d, ((0, pad_h), (0, pad_w)), mode="edge")
    ph, pw = hr_norm_2d.shape

    lr = make_lr(hr_norm_2d)

    if method == "model":
        t = torch.from_numpy(lr[None, None]).float().to(device)
        with torch.no_grad():
            pred = model(t).cpu().numpy()[0, 0]
        # Crop ke ukuran yang diharapkan (ph, pw) — PixelShuffle mungkin +/-1px
        pred = pred[:ph, :pw]
    elif method == "bicubic":
        lr_hwc = np.stack([lr] * 3, axis=-1)
        pred = bicubic_baseline(lr_hwc, (ph, pw))[..., 0]
    elif method == "nearest":
        lr_hwc = np.stack([lr] * 3, axis=-1)
        pred = nearest_neighbor_baseline(lr_hwc, (ph, pw))[..., 0]
    else:
        raise ValueError(f"Method tidak dikenal: {method}")

    # Crop kembali ke ukuran asli (sebelum pad)
    pred = pred[:h, :w]
    return pred  # masih normalized [0,1]


def load_model_checkpoint(device):
    ckpt = PROJECT_ROOT / "outputs" / "checkpoints" / "best_model.pth"
    import torch
    model = build_model(in_channels=1, num_blocks=8, features=64,
                        upscale_factor=SCALE).to(device)
    if ckpt.exists():
        state = torch.load(str(ckpt), map_location=device, weights_only=False)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state)
        print(f"[OK] Checkpoint dimuat: {ckpt.name}")
    else:
        print("[WARN] Checkpoint tidak ditemukan, pakai bobot acak")
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description="Tile-based SR untuk scene Landsat penuh")
    parser.add_argument("--input",  "-i", default=str(
        PROJECT_ROOT / "dataset" / "raw" / "landsat_java" /
        "LC91170642023270LGN00_ST_B10.tif"),
        help="Path GeoTIFF input Landsat ST_B10")
    parser.add_argument("--method", "-m", default="model",
        choices=["model", "bicubic", "nearest"],
        help="Metode SR: model / bicubic / nearest")
    parser.add_argument("--out-dir", "-o", default=str(
        PROJECT_ROOT / "outputs" / "sr_fullscene"),
        help="Folder output")
    parser.add_argument("--tile",    type=int, default=TILE,
        help=f"Ukuran tile HR (default {TILE})")
    parser.add_argument("--overlap", type=int, default=OVERLAP,
        help=f"Overlap piksel antar tile (default {OVERLAP})")
    parser.add_argument("--preview-only", action="store_true",
        help="Hanya buat preview, skip GeoTIFF penuh")
    args = parser.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")

    os.makedirs(args.out_dir, exist_ok=True)
    tile    = args.tile
    overlap = args.overlap
    inner   = tile - 2 * overlap

    assert inner > 0, f"inner={inner} harus > 0 (tile lebih besar dari 2*overlap)"

    # ── Load model ──────────────────────────────────────────────────────────
    model = None
    if args.method == "model":
        model = load_model_checkpoint(device)

    # ── Buka input ──────────────────────────────────────────────────────────
    with rasterio.open(args.input) as src:
        H, W     = src.height, src.width
        crs      = src.crs
        transform = src.transform
        nodata   = src.nodata or 0
        print(f"[INFO] Scene: {W}x{H} px | CRS: {crs}")

    out_H = H * SCALE
    out_W = W * SCALE
    scene_name = Path(args.input).stem
    out_tif  = os.path.join(args.out_dir, f"sr_{scene_name}_{args.method}.tif")
    out_prev = os.path.join(args.out_dir, f"sr_{scene_name}_{args.method}_preview.png")

    # Transform output: resolusi piksel diperkecil SCALE kali
    out_transform = Affine(
        transform.a / SCALE, transform.b, transform.c,
        transform.d, transform.e / SCALE, transform.f,
    )
    print(f"[INFO] Output: {out_W}x{out_H} px -> {out_tif}")
    print(f"[INFO] Output size estimasi (float32, compressed): ~{out_W*out_H*4/1e9:.1f} GB uncompressed")

    # ── Buat GeoTIFF output (incremental write) ─────────────────────────────
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "width": out_W,
        "height": out_H,
        "count": 1,
        "crs": crs,
        "transform": out_transform,
        "compress": "deflate",
        "predictor": 3,      # floating point predictor
        "zlevel": 6,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "bigtiff": "YES",    # wajib untuk file > 4 GB
        "nodata": np.nan,
    }

    # Hitung grid tile (dalam koordinat HR input)
    n_tiles_h = max(1, (H - 2 * overlap + inner - 1) // inner)
    n_tiles_w = max(1, (W - 2 * overlap + inner - 1) // inner)
    total_tiles = n_tiles_h * n_tiles_w
    print(f"[INFO] Grid tile: {n_tiles_h} x {n_tiles_w} = {total_tiles} tiles")

    t_start = time.time()
    tiles_done = 0
    pbar = tqdm(total=total_tiles, unit="tile", desc=f"SR [{args.method}]")

    # Buffer untuk preview (terdekimasi)
    prev_scale = max(1, out_H // 1024)
    prev_h = out_H // prev_scale
    prev_w = out_W // prev_scale
    preview_buf = np.zeros((prev_h, prev_w), dtype=np.float32)

    if args.preview_only:
        out_file = None
    else:
        out_file = rasterio.open(out_tif, "w", **profile)

    try:
        with rasterio.open(args.input) as src:
            for ti in range(n_tiles_h):
                for tj in range(n_tiles_w):
                    # Koordinat tile di HR (dengan overlap)
                    r_start = max(0, ti * inner - overlap)
                    c_start = max(0, tj * inner - overlap)
                    r_end   = min(H, r_start + tile)
                    c_end   = min(W, c_start + tile)

                    # Ukuran tile aktual (bisa lebih kecil di tepi)
                    actual_h = r_end - r_start
                    actual_w = c_end - c_start

                    # Baca tile DN
                    win = Window(c_start, r_start, actual_w, actual_h)
                    dn = src.read(1, window=win).astype(np.float32)

                    # Mask nodata
                    valid = dn > nodata
                    temp_c = landsat_dn_to_celsius(dn)
                    temp_c[~valid] = 0.0

                    # Normalize
                    hr_norm = normalize(temp_c)
                    hr_norm[~valid] = 0.0

                    # Jalankan SR
                    pred_norm = run_tile(model, device, hr_norm, args.method)
                    pred_c    = denormalize(pred_norm)
                    pred_c[~valid] = np.nan  # preserve nodata

                    # Crop overlap untuk gabungkan (buang tepi overlap)
                    inner_r_start = overlap if r_start > 0 else 0
                    inner_c_start = overlap if c_start > 0 else 0
                    inner_r_end   = actual_h - (overlap if r_end < H else 0)
                    inner_c_end   = actual_w - (overlap if c_end < W else 0)

                    crop = pred_c[inner_r_start:inner_r_end,
                                  inner_c_start:inner_c_end]

                    # Posisi tulis di output GeoTIFF (koordinat SR = x SCALE)
                    out_r = (r_start + inner_r_start) * SCALE
                    out_c = (c_start + inner_c_start) * SCALE
                    out_h_crop = crop.shape[0] * SCALE
                    out_w_crop = crop.shape[1] * SCALE

                    # Tulis ke GeoTIFF — resize crop ke koordinat SR dulu
                    if not args.preview_only:
                        crop_sr = resize(crop, (crop.shape[0] * SCALE, crop.shape[1] * SCALE),
                                         order=0, preserve_range=True, anti_aliasing=False)
                        out_win = Window(out_c, out_r, out_w_crop, out_h_crop)
                        out_file.write(crop_sr.astype(np.float32)[None], window=out_win)

                    # Isi preview buffer
                    pr = out_r // prev_scale
                    pc = out_c // prev_scale
                    ph = min(out_h_crop // prev_scale, prev_h - pr)
                    pw = min(out_w_crop // prev_scale, prev_w - pc)
                    if ph > 0 and pw > 0:
                        preview_buf[pr:pr+ph, pc:pc+pw] = resize(
                            crop, (ph, pw), order=1, preserve_range=True,
                            anti_aliasing=False)

                    tiles_done += 1
                    pbar.update(1)
                    elapsed = time.time() - t_start
                    eta = elapsed / tiles_done * (total_tiles - tiles_done)
                    pbar.set_postfix({"ETA": f"{eta/60:.1f}m", "GPU MB": f"{__import__('torch').cuda.memory_allocated()/1e6:.0f}" if device=="cuda" else "CPU"})

    finally:
        pbar.close()
        if out_file:
            out_file.close()

    # ── Simpan preview PNG ───────────────────────────────────────────────────
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm

    # Normalize untuk colormap inferno
    valid_px = ~np.isnan(preview_buf) & (preview_buf != 0)
    if valid_px.any():
        vmin = float(np.nanpercentile(preview_buf[valid_px], 2))
        vmax = float(np.nanpercentile(preview_buf[valid_px], 98))
    else:
        vmin, vmax = 0, 1
    norm_prev = np.clip((preview_buf - vmin) / max(vmax - vmin, 1e-8), 0, 1)
    colored = (cm.inferno(norm_prev)[:, :, :3] * 255).astype(np.uint8)
    img = Image.fromarray(colored)
    img.save(out_prev)
    print(f"\n[OK] Preview disimpan: {out_prev} ({img.size[0]}x{img.size[1]})")

    if not args.preview_only:
        size_gb = os.path.getsize(out_tif) / 1e9
        print(f"[OK] GeoTIFF disimpan: {out_tif} ({size_gb:.2f} GB)")

    elapsed = time.time() - t_start
    print(f"[SELESAI] Waktu: {elapsed/60:.1f} menit | {tiles_done} tiles | "
          f"{elapsed/tiles_done:.2f} s/tile")


if __name__ == "__main__":
    main()
