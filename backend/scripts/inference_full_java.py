"""Inference full Pulau Jawa — tiled per-strip, skip-ocean, windowed write.

Model ResidualThermalSR 4x (24x24 LR -> 96x96 SR). Output full scene 4x
terlalu besar untuk RAM (32 GB float32), jadi diproses per strip 24 baris
dan ditulis windowed. Skip patch yang seluruhnya nodata (laut).

Deliverables per scene: PNG preview (inferno, downsampled). Dengan
--write-tif: GeoTIFF float32 kompresi deflate. Plus mosaic PNG full Jawa.

Usage:
    python backend/scripts/inference_full_java.py [--scenes <path>...] [--write-tif]
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data.preprocessing import landsat_dn_to_celsius  # noqa: E402
from models.residual_thermal_sr import ResidualThermalSR  # noqa: E402

TEMP_MIN, TEMP_MAX = -10.0, 100.0   # config exp_001
LR, SCALE = 24, 4
HR = LR * SCALE
# batas studi Jawa (untuk mosaik)
LON0, LON1, LAT0, LAT1 = 105.0, 115.0, -9.0, -5.4


def process_scene(path, model, device, outdir, write_tif=False,
                  limit_strips=None):
    name = os.path.splitext(os.path.basename(path))[0]
    out_png = os.path.join(outdir, f"sr_{name}.png")
    npy_path = os.path.join(outdir, f"sr_{name}.npy")
    if os.path.exists(npy_path):
        print(f"  skip {name} (sudah ada)")
        return 0, None, None, 0

    import rasterio
    from rasterio.transform import from_origin

    src = rasterio.open(path)
    h, w = src.height, src.width
    transform, crs = src.transform, src.crs
    # pad agar kelipatan LR (reflect) supaya tiling rapi tanpa edge-case
    ph = (LR - h % LR) % LR
    pw = (LR - w % LR) % LR
    nrows, ncols = (h + ph) // LR, (w + pw) // LR

    # output SR + akumulator preview (downsample 1/16 -> ~3370x9277)
    out = None
    if write_tif:
        out = rasterio.open(
            os.path.join(outdir, f"sr_{name}.tif"), "w", driver="GTiff",
            height=h * SCALE, width=w * SCALE, count=1, dtype="float32",
            crs=crs,
            transform=from_origin(transform.c, transform.f,
                                  transform.a / SCALE, abs(transform.e) / SCALE),
            compress="deflate", predictor=3, tiled=True,
            blockxsize=256, blockysize=256)
    prev = np.zeros((nrows * HR // 16, ncols * HR // 16), dtype=np.float32)
    pcnt = np.zeros_like(prev)

    n_patch = 0
    t0 = time.time()
    with torch.no_grad():
        for r in range(nrows):
            row0 = r * LR
            row1 = min(row0 + LR, h)
            dn = src.read(1, window=rasterio.windows.Window(0, row0, w, row1 - row0)).astype(np.float32)
            # pad ke kelipatan LR (rows: hanya strip terakhir; cols: setiap strip)
            if row1 - row0 < LR or pw:
                dn = np.pad(dn, ((0, LR - (row1 - row0)), (0, pw)), mode="reflect")
            temp_c = landsat_dn_to_celsius(dn)
            nodata = (dn <= 0) | ~np.isfinite(dn)
            strip = np.clip((temp_c - TEMP_MIN) / (TEMP_MAX - TEMP_MIN), 0, 1).astype(np.float32)
            patches, coords = [], []
            for c in range(ncols):
                p = strip[:, c * LR:(c + 1) * LR]
                if nodata[:, c * LR:(c + 1) * LR].all():     # laut murni
                    continue
                patches.append(p[None, :, :]); coords.append(c)
            if not patches:
                continue
            x = torch.from_numpy(np.stack(patches)).to(device)
            sr = model(x).squeeze(1).cpu().numpy()        # (B,96,96)
            n_patch += sr.shape[0]
            for j, c in enumerate(coords):
                if out is not None:
                    out.write(sr[j][:, :].astype(np.float32), 1,
                              window=rasterio.windows.Window(
                                  c * HR, r * HR, HR, HR))
                # akumulasi preview (mean blok 16x16)
                b = sr[j].reshape(6, 16, 6, 16).mean(axis=(1, 3))
                pr, pc = r * HR // 16, c * HR // 16
                prev[pr:pr + 6, pc:pc + 6] += b
                pcnt[pr:pr + 6, pc:pc + 6] += 1
            if limit_strips and r + 1 >= limit_strips:
                break

    if out is not None:
        out.close()
    src.close()

    # preview PNG (grid 16 px SR)
    pv = prev / np.maximum(pcnt, 1)
    pv = pv[:h * SCALE // 16, :w * SCALE // 16]
    pv_c = pv * (TEMP_MAX - TEMP_MIN) + TEMP_MIN
    # simpan data preview (buat mosaik tanpa re-inferensi)
    np.save(os.path.join(outdir, f"sr_{name}.npy"), pv_c)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4), dpi=100)
    im = ax.imshow(pv_c, cmap="inferno", vmin=15, vmax=45)
    ax.set_title(f"SR {name} — {h}x{w} -> {h * SCALE}x{w * SCALE}", fontsize=8)
    ax.axis("off")
    plt.colorbar(im, ax=ax, label="°C", shrink=0.6)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    rate = n_patch / max(time.time() - t0, 1e-6)
    print(f"  {name}: {n_patch} patches ({rate:.0f}/s), {time.time()-t0:.0f}s")
    return n_patch, transform, pv_c, rate


def make_mosaic(outdir, scenes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    W, H = 3000, int(3000 * (LAT1 - LAT0) / (LON1 - LON0))
    canvas = np.full((H, W), np.nan, dtype=np.float32)
    for path in scenes:
        name = os.path.splitext(os.path.basename(path))[0]
        npy = os.path.join(outdir, f"sr_{name}.npy")
        if not os.path.exists(npy):
            continue
        pv = np.load(npy)
        with rasterio.open(path) as src:
            tr = src.transform
        res = 4 * abs(tr.a)          # preview pixel = 16 SR px = 4 LR px
        lon0, lat1 = tr.c, tr.f
        lat0 = lat1 + tr.e * pv.shape[0] * 4
        x0 = int((lon0 - LON0) / (LON1 - LON0) * W)
        x1 = int((lon0 + res * pv.shape[1] - LON0) / (LON1 - LON0) * W)
        y0 = int((LAT1 - lat0) / (LAT1 - LAT0) * H)
        y1 = int((LAT1 - (lat0 - res * pv.shape[0])) / (LAT1 - LAT0) * H)
        if x1 <= x0 or y1 <= y0:
            continue
        x0c, y0c = max(x0, 0), max(y0, 0)
        x1c, y1c = min(x1, W), min(y1, H)
        crop = pv[y0c - y0:y1c - y0, x0c - x0:x1c - x0]
        if crop.shape != (y1c - y0c, x1c - x0c):
            continue
        canvas[y0c:y1c, x0c:x1c] = crop
    fig, ax = plt.subplots(figsize=(12, 5), dpi=120)
    im = ax.imshow(canvas, cmap="inferno", vmin=15, vmax=45,
                   extent=(LON0, LON1, LAT0, LAT1))
    ax.set_title("Hasil Super-Resolution Termal — Pulau Jawa (ResidualThermalSR 4x)",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Bujur (°E)"); ax.set_ylabel("Lintang (°S)")
    plt.colorbar(im, ax=ax, label="°C", shrink=0.7)
    fig.savefig(os.path.join(outdir, "mosaic_full_java.png"), bbox_inches="tight")
    plt.close(fig)
    print(f"  mosaic: {os.path.join(outdir, 'mosaic_full_java.png')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/checkpoints_qa/best_model.pth")
    ap.add_argument("--outdir", default="results/full_java")
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--limit-strips", type=int, default=None,
                    help="kalibrasi: proses N strip saja per scene")
    ap.add_argument("--write-tif", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ResidualThermalSR(1, 8, 64, upscale_factor=SCALE)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    sd = ck["model_state_dict"] if "model_state_dict" in ck else ck
    model.load_state_dict(sd)
    model.to(device).eval()
    print(f"device={device} model={sum(p.numel() for p in model.parameters()):,} params")

    if args.scenes:
        scenes = [s for s in args.scenes if os.path.exists(s)]
    else:
        # Hanya band suhu mentah: folder kini juga berisi QA_PIXEL & *_masked.
        scenes = sorted(glob.glob("dataset/raw/landsat_java/*_ST_B10.tif"))
    if not scenes:
        print("no scenes found"); sys.exit(1)
    os.makedirs(args.outdir, exist_ok=True)

    t0 = time.time()
    total, done = 0, 0
    for p in scenes:
        n, tr, pv, rate = process_scene(p, model, device, args.outdir,
                                        write_tif=args.write_tif,
                                        limit_strips=args.limit_strips)
        total += n
        done += 1
        if args.limit_strips:
            print(f"  CALIBRATION: {rate:.0f} patches/s "
                  f"(scene {os.path.basename(p)} {n} patches di {n} strip)")
        if not args.limit_strips and done % 5 == 0:
            print(f"PROGRESS {done}/{len(scenes)} scenes done, "
                  f"{total:,} patches, {time.time()-t0:.0f}s elapsed")
    if not args.limit_strips:
        make_mosaic(args.outdir, scenes)
        print(f"DONE {len(scenes)} scenes, {total} patches, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
