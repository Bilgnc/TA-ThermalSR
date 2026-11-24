"""Pratinjau visual: scene dengan awan + contoh patch halus vs bertekstur.

Keluaran: results/figures/pratinjau_awan_vs_patch_<stamp>.png
"""
import os
import sys
import glob

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from src.data.preprocessing import landsat_dn_to_celsius
from src.models.residual_thermal_sr import ResidualThermalSR

SCENE = "dataset/raw/landsat_java/LC91230642023136LGN00_ST_B10.tif"
PATCHES = "dataset/processed/patches_bicubic/val"
CKPT = "outputs/checkpoints_bicubic/best_model.pth"
TEMP_MIN, TEMP_MAX = -10.0, 100.0
OUT = "results/figures/pratinjau_awan_vs_patch.png"


def baca_scene(path, max_dim=1400):
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(path) as ds:
        h, w = ds.height, ds.width
        skala = max_dim / max(h, w)
        oh, ow = max(1, int(h * skala)), max(1, int(w * skala))
        a = ds.read(1, out_shape=(oh, ow), resampling=Resampling.average).astype("float32")
        nod = ds.nodata
    if nod is not None:
        a[a == nod] = np.nan
    c = landsat_dn_to_celsius(a)
    c[(c < TEMP_MIN) | (c > TEMP_MAX)] = np.nan
    # Sebagian besar raster = NoData (di luar Jawa). Potong ke bbox piksel sah
    # supaya panel tidak didominasi bidang kosong.
    sah = np.isfinite(c)
    if sah.sum() > 0:
        ys, xs = np.where(sah)
        y0, y1 = max(0, ys.min() - 5), min(c.shape[0], ys.max() + 6)
        x0, x1 = max(0, xs.min() - 5), min(c.shape[1], xs.max() + 6)
        c = c[y0:y1, x0:x1]
    return c, float(sah.mean())


def muat_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    cfg = (ck.get("config") or {}).get("model", {}) or {}
    m = ResidualThermalSR(in_channels=int(sd["head.weight"].shape[1]),
                          num_blocks=int(cfg.get("num_residual_blocks", 8)),
                          features=int(cfg.get("channels", 64)),
                          upscale_factor=int(cfg.get("upscale_factor", 4)))
    m.load_state_dict(sd)
    return m.to(device).eval(), ck.get("epoch")


def sr(model, lr_c, device):
    """lr_c: (24,24) Celsius -> (96,96) Celsius."""
    x = torch.from_numpy((lr_c - TEMP_MIN) / (TEMP_MAX - TEMP_MIN)).float()[None, None]
    with torch.no_grad():
        y = model(x.to(device)).cpu().numpy()[0, 0]
    return y * (TEMP_MAX - TEMP_MIN) + TEMP_MIN


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, epoch = muat_model(CKPT, device)
    print(f"ckpt epoch {epoch} · device {device}")

    # --- pilih patch: paling halus (mirip awan), median, paling bertekstur
    files = sorted(os.listdir(os.path.join(PATCHES, "hr")))
    rng = np.random.default_rng(0)
    sampel = [files[i] for i in rng.choice(len(files), 800, replace=False)]
    data = []
    for f in sampel:
        hr = np.load(os.path.join(PATCHES, "hr", f)).astype("float32")
        lr = np.load(os.path.join(PATCHES, "lr", f)).astype("float32")
        v = hr[np.isfinite(hr)]
        if v.size < hr.size * 0.9:
            continue
        data.append((float(v.std()), f, hr, lr))
    data.sort(key=lambda x: x[0])
    if len(data) < 20:
        raise SystemExit("patch layak terlalu sedikit")
    pilih = [data[int(len(data) * 0.02)], data[len(data) // 2], data[int(len(data) * 0.97)]]

    fig = plt.figure(figsize=(13.5, 10.6), facecolor="white")
    gs = fig.add_gridspec(4, 3, height_ratios=[1.35, 1, 1, 1], hspace=0.30, wspace=0.10)

    # --- baris 0: scene penuh
    ax = fig.add_subplot(gs[0, :])
    scene, frac = baca_scene(SCENE)
    cmap_s = plt.get_cmap("inferno").copy()
    cmap_s.set_bad("#e5e7eb")
    vmin, vmax = np.nanpercentile(scene, [2, 98])
    im = ax.imshow(np.ma.masked_invalid(scene), cmap=cmap_s, norm=Normalize(vmin, vmax))
    ax.set_title(f"Data mentah satu scene (awan ±10%) — dipotong ke area sah; "
                 f"{frac*100:.1f}% piksel sah, abu-abu = NoData",
                 fontsize=10, pad=8)
    ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.01)
    cb.set_label("suhu permukaan (°C)", fontsize=8)

    for i, (std, nama, hr, lr) in enumerate(pilih):
        perkiraan = sr(model, lr, device)
        import torch.nn.functional as F
        bic = F.interpolate(torch.from_numpy(lr)[None, None].float(), scale_factor=4,
                            mode="bicubic", align_corners=False)[0, 0].numpy()
        # PSNR resmi: piksel dinormalisasi ke [0,1] dengan rentang TEMP_MIN..TEMP_MAX,
        # supaya angkanya sebanding dengan tabel laporan.
        rng = TEMP_MAX - TEMP_MIN
        m = np.isfinite(hr)
        mse_b = np.mean(((bic[m] - hr[m]) / rng) ** 2)
        mse_m = np.mean(((perkiraan[m] - hr[m]) / rng) ** 2)
        psnr_b = 10 * np.log10(1.0 / max(mse_b, 1e-12))
        psnr_m = 10 * np.log10(1.0 / max(mse_m, 1e-12))
        label = ("paling halus (proxy, bukan label awan)" if i == 0 else
                 "median" if i == 1 else "paling bertekstur")
        for j, (img, judul) in enumerate(((hr, "HR (target)"),
                                          (bic, f"Bicubic {psnr_b:.1f} dB"),
                                          (perkiraan, f"Ours {psnr_m:.1f} dB"))):
            axp = fig.add_subplot(gs[i + 1, j])
            axp.imshow(img, cmap="inferno", norm=Normalize(np.nanpercentile(hr, 1),
                                                           np.nanpercentile(hr, 99)))
            axp.set_xticks([]); axp.set_yticks([])
            if j == 0:
                axp.set_ylabel(f"{label}\nstd {std:.2f} °C", fontsize=8.5)
            axp.set_title(judul, fontsize=9)

    fig.suptitle("Pratinjau: awan di data mentah vs patch yang dipakai model",
                 fontsize=13, y=0.965)
    fig.text(0.5, 0.012,
             "Patch 'paling halus' punya PSNR jauh lebih tinggi: tekstur rendah = mudah diprediksi. "
             "Itulah sebabnya masking awan cenderung menurunkan PSNR absolut.",
             ha="center", fontsize=8.5, color="#334155")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=170, bbox_inches="tight")
    print("tersimpan:", OUT)


if __name__ == "__main__":
    main()