"""Gambar perbandingan visual dari **potongan scene utuh**, bukan patch 96x96.

Patch 96x96 px terlalu kecil untuk dicetak: pada lebar 15,5 cm setiap panel
hanya ~2,5 cm sehingga tampak blur. Skrip ini mengambil jendela 512x512 px
langsung dari scene Landsat, membuat LR 4x dengan protokol degradasi kanonik
(`make_lr`, bicubic + anti-alias), menjalankan ketiga model, lalu merender
panel besar yang tajam.

Jendela dipilih otomatis: fraksi piksel sah (QA_PIXEL) >= 0,99 supaya tidak
ada piksel awan/fill yang mengaburkan perbandingan.

Usage:
    python backend/scripts/make_comparison_scene.py
    python backend/scripts/make_comparison_scene.py --size 512 --n-windows 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import rasterio
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.cloud_masking import build_landsat_c2_valid_mask   # noqa: E402
from src.data.preprocessing import make_lr                       # noqa: E402
from src.models.comparison_models import EDSR, ESPCN             # noqa: E402
from src.models.residual_thermal_sr import ResidualThermalSR     # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(ROOT, "dataset", "raw", "landsat_java")

# Scene validasi 2024 dengan karakter berbeda: urban (Jakarta/Bandung) dan
# pertanian/pesisir. Keduanya dipakai di split val (bukan data latih).
SCENES = [
    ("LC91200642024262LGN00", "Jakarta–Bekasi (urban)"),
    ("LC91210642024269LGN00", "Jawa Tengah (pertanian/pesisir)"),
    ("LC91220642024244LGN00", "Jawa Timur (pertanian/perkotaan)"),
]

TEMP_MIN, TEMP_MAX = -10.0, 100.0
SPAN = TEMP_MAX - TEMP_MIN


def ckpt_paths() -> dict:
    return {
        "Ours (ResidualThermalSR)": os.path.join(ROOT, "outputs", "checkpoints_qa", "best_model.pth"),
        "ESPCN": os.path.join(ROOT, "outputs", "checkpoints_cmp_espcn_qa", "best_model.pth"),
        "EDSR": os.path.join(ROOT, "outputs", "checkpoints_cmp_edsr_qa", "best_model.pth"),
    }


def load_model(name: str, path: str, device: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    if name.startswith("Ours"):
        cfg = (ck.get("config") or {}).get("model", {}) or {}
        m = ResidualThermalSR(
            in_channels=int(sd["head.weight"].shape[1]),
            num_blocks=int(cfg.get("num_residual_blocks", 8)),
            features=int(cfg.get("channels", 64)),
            upscale_factor=int(cfg.get("upscale_factor", 4)))
    elif name == "ESPCN":
        m = ESPCN()
    else:
        m = EDSR()
    m.load_state_dict(sd)
    print(f"  {name:<26} epoch={ck.get('epoch')}")
    return m.to(device).eval()


def read_window(scene: str, size: int, device: str):
    """Ambil jendela size×size dengan piksel sah >= 99%."""
    st = os.path.join(RAW, f"{scene}_ST_B10.tif")
    qa = os.path.join(RAW, f"{scene}_QA_PIXEL.tif")
    if not (os.path.exists(st) and os.path.exists(qa)):
        raise SystemExit(f"berkas scene tidak lengkap: {scene}")

    # Scene penuh ~500 juta piksel: jangan dibaca utuh (OOM RAM 16 GB).
    # Tahap 1 — QA + ST didegradasi ke <=2048 px untuk menyaring kandidat.
    with rasterio.open(qa) as ds:
        H, W = ds.height, ds.width
        scale = max(1, int(np.ceil(max(H, W) / 2048)))
        small_qa = ds.read(1, out_shape=(max(1, H // scale), max(1, W // scale)),
                           resampling=rasterio.enums.Resampling.nearest)
    with rasterio.open(st) as ds:
        small_st = ds.read(1, out_shape=small_qa.shape,
                           resampling=rasterio.enums.Resampling.nearest).astype("float32")

    small_valid, _ = build_landsat_c2_valid_mask(qa_pixel=small_qa, st_b10=small_st)
    win_small = max(2, size // scale)

    cand = []
    for sy in range(0, small_valid.shape[0] - win_small + 1, win_small):
        for sx in range(0, small_valid.shape[1] - win_small + 1, win_small):
            frac = float(small_valid[sy:sy + win_small, sx:sx + win_small].mean())
            cand.append((frac, sy * scale, sx * scale))
    cand.sort(reverse=True)

    # Tahap 2 — verifikasi kandidat teratas pada resolusi penuh; tolak jendela
    # yang rata (fill/air tenang) karena panelnya jadi kosong.
    for frac0, y0, x0 in cand[:40]:
        y0 = min(max(0, y0), H - size)
        x0 = min(max(0, x0), W - size)
        with rasterio.open(st) as ds:
            arr = ds.read(1, window=rasterio.windows.Window(x0, y0, size, size)).astype("float32")
        with rasterio.open(qa) as ds:
            q = ds.read(1, window=rasterio.windows.Window(x0, y0, size, size))
        vwin, _ = build_landsat_c2_valid_mask(qa_pixel=q, st_b10=arr)
        frac = float(vwin.mean())
        if frac < 0.98:
            continue
        temp = to_celsius(arr)
        var = float(np.nanstd(np.where(vwin, temp, np.nan)))
        if var < 2.0:
            continue
        print(f"  {scene}: jendela ({y0},{x0}) {size}x{size}, sah {frac*100:.1f}%, "
              f"simpangan baku {var:.1f} °C")
        return arr, vwin

    raise SystemExit(f"tidak menemukan jendela yang sah dan bervariasi di {scene}")


def to_celsius(dn: np.ndarray) -> np.ndarray:
    return dn * 0.00341802 + 149.0 - 273.15


def psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    mse = float(np.mean((a[mask] - b[mask]) ** 2))
    return float("inf") if mse <= 0 else 10 * np.log10(1.0 / mse)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--n-windows", type=int, default=2)
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results", "figures"))
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    models = {}
    for name, path in ckpt_paths().items():
        if not os.path.exists(path):
            raise SystemExit(f"checkpoint tidak ada: {path}")
        models[name] = load_model(name, path, device)

    methods = ["HR (acuan)", "Bicubic", "Bilinear"] + list(models)
    rows = []
    for scene, label in SCENES[: args.n_windows]:
        print(f"Scene {scene} — {label}")
        dn, vmask = read_window(scene, args.size, device)
        temp = to_celsius(dn)
        norm = (temp - TEMP_MIN) / SPAN
        norm = np.clip(norm, 0.0, 1.0).astype("float32")

        lr = make_lr(norm, 4, mode="bicubic")
        lr_t = torch.from_numpy(lr)[None, None].to(device)

        with torch.no_grad():
            preds = {
                "Bicubic": F.interpolate(lr_t, scale_factor=4, mode="bicubic",
                                         align_corners=False),
                "Bilinear": F.interpolate(lr_t, scale_factor=4, mode="bilinear",
                                          align_corners=False),
            }
            for name, m in models.items():
                preds[name] = m(lr_t)

        hr_n = norm[None, None]
        out = {}
        for name, p in preds.items():
            p_np = p.cpu().numpy()[0, 0]
            out[name] = {"img": p_np,
                         "psnr": psnr(p_np, hr_n[0, 0], vmask)}
        rows.append({"scene": scene, "label": label, "hr": norm,
                     "mask": vmask, "pred": out})

    ncol = len(methods)
    fig, axes = plt.subplots(len(rows), ncol + 1,
                             figsize=(2.9 * ncol + 0.6, 3.0 * len(rows)),
                             dpi=args.dpi,
                             gridspec_kw={"width_ratios": [1] * ncol + [0.06]})
    axes = np.atleast_2d(axes)

    for ri, rec in enumerate(rows):
        # rec["hr"] sudah ternormalisasi [0,1] → konversi ke °C, bukan rumus DN.
        hr_c = rec["hr"] * SPAN + TEMP_MIN
        v = hr_c[rec["mask"]]
        vmin, vmax = float(np.percentile(v, 2)), float(np.percentile(v, 98))
        for ci, meth in enumerate(methods):
            ax = axes[ri, ci]
            img = hr_c if meth == "HR (acuan)" else \
                rec["pred"][meth]["img"] * SPAN + TEMP_MIN
            ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            # Inset perbesaran: tanpa ini, pada lebar cetak 15,5 cm detail
            # rekonstruksi (46 vs 49 dB) tidak terlihat.
            h_img, w_img = img.shape
            cs = max(48, h_img // 4)
            cy, cx = h_img // 2, w_img // 2
            crop = img[cy - cs // 2: cy + cs // 2, cx - cs // 2: cx + cs // 2]
            axin = ax.inset_axes([0.58, 0.02, 0.40, 0.40], zorder=5)
            axin.imshow(crop, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
            axin.set_xticks([]); axin.set_yticks([])
            for sp in axin.spines.values():
                sp.set_edgecolor("red"); sp.set_linewidth(1.6)
            ax.indicate_inset_zoom(axin, edgecolor="red", linewidth=1.2, alpha=0.9)
            if meth == "HR (acuan)":
                ax.set_title("HR (acuan)\n(referensi)", fontsize=8.5, pad=3)
            else:
                ax.set_title(f"{meth}\nPSNR {rec['pred'][meth]['psnr']:.2f} dB",
                             fontsize=8.5, pad=3)
            if ci == 0:
                ax.set_ylabel(f"({chr(97 + ri)}) {rec['label']}", fontsize=9)
        cax = axes[ri, ncol]
        cb = fig.colorbar(plt.cm.ScalarMappable(
            cmap="gray", norm=plt.Normalize(vmin, vmax)), cax=cax)
        cb.ax.tick_params(labelsize=7)
        cb.ax.set_title(f"{vmin:.0f}–{vmax:.0f}", fontsize=7, pad=4)
        cb.set_label("°C", fontsize=7)

    fig.suptitle("Perbandingan kualitatif SR 4× pada potongan scene utuh "
                 f"({args.size}×{args.size} piksel HR, Landsat ST_B10)\n"
                 "LR dibuat dengan degradasi bicubic 4× + anti-alias; "
                 "PSNR dihitung pada piksel sah QA_PIXEL",
                 fontsize=9.5)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))

    os.makedirs(args.outdir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    png = os.path.join(args.outdir, f"perbandingan_scene_qa_{stamp}.png")
    fig.savefig(png, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    trace = {"generated_at": datetime.now().isoformat(timespec="seconds"),
             "protocol": "make_lr bicubic 4x + anti-alias (identik dataset QA)",
             "size": args.size,
             "windows": [{"scene": r["scene"], "label": r["label"],
                          "valid_fraction": float(r["mask"].mean()),
                          "psnr": {k: v["psnr"] for k, v in r["pred"].items()}}
                         for r in rows],
             "figure": png}
    jp = os.path.join(args.outdir, f"perbandingan_scene_qa_{stamp}.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(trace, f, indent=2)

    print("\nGambar:", png)
    print("Jejak :", jp)
    for r in rows:
        print(f"  {r['scene']}: " + " | ".join(
            f"{k} {v['psnr']:.2f} dB" for k, v in r["pred"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())