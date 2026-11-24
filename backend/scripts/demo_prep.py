"""Bangun bundel demo siap-sidang (tanpa komputasi berat saat presentasi).

Semua proses berat (mosaik peta penuh Jawa, SR scene penuh) dijalankan SEBELUM
sidang di mesin ber-GPU. Bundel ini berisi aset kecil yang bisa dibuka di laptop
8 GB / tanpa GPU.

Isi bundel:
    demo_bundle/
      README.md                 cara pakai + ukuran
      manifest.json             daftar aset + ukuran + sha256 + verifikasi
      peta/peta_java_sr_vN.png  peta penuh (hasil render terakhir)
      peta/peta_java_sr_vN.tif  versi georeferensi
      peta/peta_java_preview.png  versi <=2048 px (untuk slide, cepat dibuka)
      tile/demo_tile_hr.png     potongan HR 512x512 (°C)
      tile/demo_tile_lr.png     versi LR 128x128 (input model)
      tile/demo_tile_sr.png     keluaran SR 4x dari checkpoint
      tile/demo_tile_mask.png   mask valid (QA_PIXEL/validitas DN)
      metrics/*.json            angka resmi val penuh (+ pembanding)
      figures/training_curves.png
      notes/ASET_DEMO.txt       ringkasan angka kunci untuk dibaca saat sidang

Usage:
    .venv/Scripts/python.exe backend/scripts/demo_prep.py
    .venv/Scripts/python.exe backend/scripts/demo_prep.py --out demo_bundle --tile 512
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

import numpy as np                      # noqa: E402
import rasterio                         # noqa: E402
from rasterio.windows import Window     # noqa: E402

MAP_DIR = PROJECT_ROOT / "results" / "full_java"
METRIC_DIR = PROJECT_ROOT / "results" / "metrics"
GRAPHICS_DIR = PROJECT_ROOT / "outputs" / "graphics"
SCENE_GLOB = str(PROJECT_ROOT / "dataset" / "raw" / "landsat_java" / "*_ST_B10.tif")


def _sha12(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _latest_map(version: str | None = None) -> tuple[Path, Path] | None:
    """(png, tif) peta terbaru; `version` mis. 'v10' untuk memaksa versi."""
    def ver_of(p: str) -> int:
        m = re.search(r"v(\d+)\.png$", os.path.basename(p))
        return int(m.group(1)) if m else 0

    if version:
        png = MAP_DIR / f"peta_java_sr_{version}.png"
        tif = MAP_DIR / f"peta_java_sr_{version}.tif"
        return (png, tif) if png.exists() else None
    cands = sorted(glob.glob(str(MAP_DIR / "peta_java_sr_v*.png")), key=ver_of)
    if not cands:
        return None
    png = Path(cands[-1])
    return png, png.with_suffix(".tif")


def _pil_resample():
    """Enum resampling yang kompatibel antar versi Pillow."""
    from PIL import Image
    res = getattr(Image, "Resampling", None)
    if res is not None:
        return res.LANCZOS, res.NEAREST
    return Image.LANCZOS, Image.NEAREST  # Pillow lama


def _preview_png(src: Path, dst: Path, max_side: int = 2048) -> tuple[int, int]:
    from PIL import Image
    lanczos, _ = _pil_resample()
    with Image.open(src) as im:
        im = im.convert("RGB")
        scale = min(1.0, max_side / max(im.size))
        if scale < 1.0:
            im = im.resize((max(1, int(im.width * scale)),
                            max(1, int(im.height * scale))), lanczos)
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, optimize=True)
        return im.size


def _pick_tile(tile: int, stride: int = 64, attempts: int = 12) -> tuple[Path, tuple[int, int], np.ndarray]:
    """Pilih window paling 'berisi' dari scene mana pun (valid fraction tertinggi).

    Hanya membaca window kecil (bukan scene penuh) — jalur memori-rendah yang
    sama dipakai GUI.
    """
    best = None
    for scene in sorted(glob.glob(SCENE_GLOB))[:attempts]:
        with rasterio.open(scene) as src:
            if src.width < tile or src.height < tile:
                continue
            # uji beberapa titik cepat di sekitar tengah scene
            for frac in (0.5, 0.4, 0.6, 0.3):
                col = int((src.width - tile) * frac // stride) * stride
                row = int((src.height - tile) * frac // stride) * stride
                a = src.read(1, window=Window(col, row, tile, tile))
                frac_valid = float(((a > 0) & np.isfinite(a)).mean())
                if best is None or frac_valid > best[0]:
                    best = (frac_valid, Path(scene), (col, row), a)
    if best is None:
        raise RuntimeError("tidak menemukan window valid di scene mana pun")
    return best[1], best[2], best[3]


def _save_temp_png(arr_c: np.ndarray, dst: Path, title: str = "",
                   vmin: float = 2.0, vmax: float = 45.0) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 5), dpi=160)
    im = ax.imshow(arr_c, cmap="inferno", vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, label="°C")
    fig.tight_layout()
    fig.savefig(dst)
    plt.close(fig)


def _save_mask_png(mask: np.ndarray, dst: Path) -> None:
    from PIL import Image
    _, nearest = _pil_resample()
    dst.parent.mkdir(parents=True, exist_ok=True)
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    rgb[mask] = (27, 158, 119)          # valid
    rgb[~mask] = (230, 230, 230)        # tidak valid
    Image.fromarray(rgb).resize((mask.shape[1] * 2, mask.shape[0] * 2),
                                nearest).save(dst)


def main() -> int:
    ap = argparse.ArgumentParser(description="Bangun bundel demo siap-sidang")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "demo_bundle"))
    ap.add_argument("--map-version", default=None, help="mis. v10 (default: terbaru)")
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--ckpt", default=str(PROJECT_ROOT / "outputs" /
                                          ("checkpoints_qa" if (PROJECT_ROOT / "outputs" /
                                            "checkpoints_qa" / "best_model.pth").exists()
                                           else "checkpoints_bicubic") / "best_model.pth"),
                    help="Checkpoint untuk tile SR contoh (default: model bicubic terbaru).")
    ap.add_argument("--no-sr", action="store_true",
                    help="Lewati inferensi SR contoh (kalau checkpoint tidak ada)")
    args = ap.parse_args()

    out = Path(args.out)
    t0 = time.time()
    entries: list[dict] = []
    notes: list[str] = []

    def add(path: Path, kind: str, note: str = "") -> None:
        entries.append({"path": str(path.relative_to(out)).replace("\\", "/"),
                        "kind": kind,
                        "size_bytes": int(path.stat().st_size),
                        "size_mb": round(path.stat().st_size / 2**20, 3),
                        "sha256_12": _sha12(path), "note": note})

    print("=" * 68)
    print("DEMO PREP — bundel aset siap-sidang")
    print("=" * 68)
    out.mkdir(parents=True, exist_ok=True)

    # 1) Peta penuh Jawa (hasil render terakhir) + preview kecil
    got = _latest_map(args.map_version)
    if got is None:
        print("[WARN] peta penuh belum ada — jalankan render_java_v5.py lebih dulu")
        notes.append("Peta penuh belum tersedia saat bundel dibuat.")
    else:
        png, tif = got
        (out / "peta").mkdir(parents=True, exist_ok=True)
        shutil.copy2(png, out / "peta" / png.name)
        add(out / "peta" / png.name, "png", "peta penuh Jawa (render terakhir)")
        if tif.exists():
            shutil.copy2(tif, out / "peta" / tif.name)
            add(out / "peta" / tif.name, "tif", "versi georeferensi")
        prev = out / "peta" / "peta_java_preview.png"
        size = _preview_png(png, prev)
        add(prev, "png", f"preview {size[0]}x{size[1]} untuk slide")
        with rasterio.open(tif) as s:
            d = s.read(1)
            ok = d != -9999.0
            note_map = (f"peta {png.name}: {s.width}x{s.height} px; "
                        f"valid {int(ok.sum()):,}; "
                        f"rata-rata {d[ok].mean():.1f} °C; "
                        f"{100*((d[ok]>=18)&(d[ok]<=48)).mean():.1f}% dalam 18–48 °C")
            notes.append(note_map)
            print("[OK ] " + note_map)
            del d, ok

    # 2) Contoh tile: HR / LR / mask / SR
    tile = args.tile
    try:
        scene, (col, row), dn = _pick_tile(tile)
        from src.data.preprocessing import (find_qa_sidecar, landsat_dn_to_celsius,
                                            load_landsat_st_from_array)
        temp_c, valid, info = load_landsat_st_from_array(dn)
        hr_png = out / "tile" / "demo_tile_hr.png"
        _save_temp_png(np.asarray(temp_c, dtype=np.float32), hr_png,
                       f"HR {tile}x{tile} (°C) — {scene.stem}")
        add(hr_png, "png", "contoh input HR")
        mask_png = out / "tile" / "demo_tile_mask.png"
        _save_mask_png(np.asarray(valid), mask_png)
        add(mask_png, "png", "mask valid (hijau = valid)")
        notes.append(f"tile contoh dari {scene.name} window ({col},{row}) "
                     f"{tile}x{tile}; piksel valid {info['valid_fraction']*100:.1f}%; "
                     f"QA_PIXEL {'ada' if info['qa_available'] else 'TIDAK ada (jalur validitas DN)'}")

        # LR 128x128 (turunan 4x) — memakai jalur yang sama dengan training
        from skimage.transform import resize as _resize
        lr = _resize(np.asarray(temp_c, dtype=np.float32), (tile // 4, tile // 4),
                     order=3, anti_aliasing=True, preserve_range=True)
        _save_temp_png(lr.astype(np.float32), out / "tile" / "demo_tile_lr.png",
                       f"LR {tile//4}x{tile//4} (input model, degradasi sintetik 4×)")
        add(out / "tile" / "demo_tile_lr.png", "png", "contoh input LR")

        if not args.no_sr:
            import torch
            from src.models.residual_thermal_sr import ResidualThermalSR
            ckpt = Path(args.ckpt)
            if ckpt.exists():
                model = ResidualThermalSR(in_channels=1, num_blocks=8, features=64,
                                          upscale_factor=4).eval()
                sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)
                model.load_state_dict(sd["model_state_dict"])
                # normalisasi seperti training (temp_min/max dari config)
                import yaml
                with open(PROJECT_ROOT / "configs" / "exp_001.yaml", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f)["data"]
                tmin, tmax = float(cfg["temp_min"]), float(cfg["temp_max"])
                x = (np.asarray(lr, np.float32) - tmin) / (tmax - tmin)
                x = np.nan_to_num(x, nan=0.0)[None, None, ...]
                with torch.no_grad():
                    y = model(torch.from_numpy(x)).numpy()[0, 0]
                sr_c = y * (tmax - tmin) + tmin
                sr_png = out / "tile" / "demo_tile_sr.png"
                _save_temp_png(sr_c, sr_png, f"SR 4× {tile}x{tile} (checkpoint epoch {sd.get('epoch')})")
                add(sr_png, "png", "contoh keluaran SR")
                notes.append(f"SR contoh dari best_model.pth epoch {sd.get('epoch')} "
                             "(dihitung di CPU, <1 dtk)")
                print(f"[OK ] tile contoh + SR ({tile}px) dari {scene.name}")
            else:
                print("[WARN] checkpoint best_model.pth tidak ada — tile SR dilewati")
    except Exception as exc:
        print(f"[WARN] contoh tile gagal: {exc}")
        notes.append(f"Contoh tile tidak dibuat: {exc}")

    # 3) Metrik resmi + gambar
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    # Nama baru (protokol bicubic). Berkas lama tetap disalin bila ada, dengan
    # akhiran "_protokol_lama" agar tidak tertukar saat demo.
    _tag = "qa" if (PROJECT_ROOT / "results" / "metrics" /
                    "final_results_qa_val_full.json").exists() else "bicubic"
    for name in (f"final_results_{_tag}_val_full.json",
                 f"final_results_espcn_{_tag}_val_full.json",
                 f"final_results_edsr_{_tag}_val_full.json"):
        p = METRIC_DIR / name
        if p.exists():
            shutil.copy2(p, out / "metrics" / name)
            add(out / "metrics" / name, "json", "angka metrik")
    curve = GRAPHICS_DIR / "training_curves.png"
    if curve.exists():
        (out / "figures").mkdir(parents=True, exist_ok=True)
        shutil.copy2(curve, out / "figures" / curve.name)
        add(out / "figures" / curve.name, "png", "kurva training")
    main_metrics = METRIC_DIR / "final_results_val_full.json"
    if main_metrics.exists():
        with open(main_metrics, encoding="utf-8") as f:
            mm = json.load(f)
        for key in ("model", "bicubic"):
            if key in mm and isinstance(mm[key], dict):
                notes.append(f"metrik {key}: " + ", ".join(
                    f"{k}={v:.4f}" if isinstance(v, (int, float)) else f"{k}={v}"
                    for k, v in mm[key].items() if k.lower() in
                    ("psnr", "ssim", "mae")))

    # 4) README + catatan + manifest
    total_mb = sum(e["size_mb"] for e in entries)
    readme = f"""# Bundel Demo Sidang

Dibuat: {time.strftime('%Y-%m-%d %H:%M:%S')} · total {total_mb:.1f} MB · {len(entries)} aset

Tujuan: **semua proses berat dijalankan sebelum sidang**. Saat presentasi hanya
aset ini yang dibuka (tidak ada render mosaik / SR scene penuh di laptop 8 GB).

Cara pakai:
1. Salin folder `demo_bundle/` ke laptop sidang.
2. Jalankan GUI dengan mode demo: `DEMO_MODE=1` (lihat `docs/demo_sidang_laptop_8gb.md`).
3. Untuk slide: pakai `peta/peta_java_preview.png` (ringan) atau `peta/<versi>.png`.

Isi:
- `peta/` — peta suhu permukaan Pulau Jawa (PNG + TIF georeferensi + preview)
- `tile/` — contoh HR, LR, mask valid, dan keluaran SR dari checkpoint
- `metrics/` — angka metrik resmi (val penuh 26.256 patch)
- `figures/` — kurva training
- `manifest.json` — daftar aset + sha256 (untuk verifikasi salinan)
- `notes/ASET_DEMO.txt` — angka kunci untuk dibaca saat tanya-jawab
"""
    (out / "README.md").write_text(readme, encoding="utf-8")
    (out / "notes").mkdir(parents=True, exist_ok=True)
    (out / "notes" / "ASET_DEMO.txt").write_text("\n".join(notes) + "\n",
                                                 encoding="utf-8")

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "project_root": str(PROJECT_ROOT),
        "n_assets": len(entries),
        "total_mb": round(total_mb, 2),
        "entries": entries,
        "notes": notes,
    }

    # 5) VERIFIKASI tiap aset bisa dibuka
    fails = []
    for e in entries:
        p = out / e["path"]
        try:
            if e["kind"] == "png":
                from PIL import Image
                with Image.open(p) as im:
                    im.verify()
            elif e["kind"] == "tif":
                with rasterio.open(p) as s:
                    _ = s.meta
            elif e["kind"] == "json":
                with open(p, encoding="utf-8") as f:
                    json.load(f)
        except Exception as exc:
            fails.append(f"{e['path']}: {exc}")
    manifest["verified"] = not fails
    manifest["verification_errors"] = fails
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("-" * 68)
    print(f"Aset: {len(entries)} berkas · {total_mb:.1f} MB · verifikasi: "
          f"{'LULUS' if not fails else 'ADA GAGAL'}")
    for f in fails:
        print("  [FAIL]", f)
    print(f"Bundel: {out}")
    print(f"Selesai dalam {time.time()-t0:.1f} s")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())