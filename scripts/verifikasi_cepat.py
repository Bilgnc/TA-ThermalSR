"""Verifikasi cepat: buktikan model jalan dan angkanya wajar, dalam ±10 detik.

Dipakai untuk pemeriksaan oleh pembimbing: tidak perlu dataset 1,5 GB, tidak perlu
melatih ulang. Hanya 30 patch uji yang disertakan di repo + checkpoint model utama.

    python scripts/verifikasi_cepat.py            # model utama
    python scripts/verifikasi_cepat.py --cpu      # paksa CPU
    python scripts/verifikasi_cepat.py --semua    # bandingkan 4 model

Angka yang keluar adalah **subset 30 patch**, bukan angka resmi 904 patch. Keduanya
wajar berbeda sedikit; yang diperiksa di sini adalah bahwa kode benar-benar
menghasilkan peningkatan di atas bicubic, bukan bahwa digitnya sama persis.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))

import numpy as np
import torch
import yaml

from src.data.cached_dataset import CachedThermalSRDataset
from src.evaluation.evaluator import calculate_metrics
from src.models.residual_thermal_sr import ResidualThermalSR

DATA = os.path.join(ROOT, "dataset", "uji_verifikasi")
CONFIG = os.path.join(ROOT, "configs", "exp_004.yaml")

CKPT = {
    "utama (ResidualThermalSR)": ("residual", "outputs/checkpoints/exp_004/best_model.pth"),
    "EDSR": ("edsr", "outputs/checkpoints/cmp_ee4c_edsr/best_model.pth"),
    "VDSR": ("vdsr", "outputs/checkpoints/cmp_ee4c_vdsr/best_model.pth"),
    "ESPCN": ("espcn", "outputs/checkpoints/cmp_ee4c_espcn/best_model.pth"),
}


def muat(arch: str, rel: str, cfg: dict, device: str):
    """Muat model dari checkpoint. Arsitektur ditentukan dari namanya, bukan ditebak
    dari bentuk bobot — EDSR juga punya kunci `head`, sehingga tebakan bisa salah."""
    path = os.path.join(ROOT, rel)
    ck = torch.load(path, map_location="cpu")
    sd = ck["model_state_dict"]
    mcfg = (ck.get("config") or {}).get("model", {})

    if arch == "residual":
        model = ResidualThermalSR(
            in_channels=sd["head.weight"].shape[1],
            num_blocks=mcfg.get("num_residual_blocks", cfg["model"]["num_residual_blocks"]),
            features=mcfg.get("channels", cfg["model"]["channels"]),
            upscale_factor=mcfg.get("upscale_factor", cfg["model"]["upscale_factor"]),
        )
    else:
        from src.models.comparison_models import build_comparison_model
        model = build_comparison_model(
            arch, in_channels=1,
            features=mcfg.get("channels", cfg["model"]["channels"]),
            upscale_factor=mcfg.get("upscale_factor", cfg["model"]["upscale_factor"]),
        )
    model.load_state_dict(sd)
    return model.to(device).eval(), ck


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true", help="paksa CPU (tanpa GPU)")
    ap.add_argument("--semua", action="store_true", help="bandingkan keempat model")
    args = ap.parse_args()

    if not os.path.isdir(DATA):
        print(f"Dataset verifikasi tidak ada: {DATA}")
        return 1
    with open(CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    tmin, tmax = float(cfg["data"]["temp_min"]), float(cfg["data"]["temp_max"])

    device = "cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda"
    ds = CachedThermalSRDataset(DATA, split="test", use_era5=False, normalize=True,
                                temp_min=tmin, temp_max=tmax)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False)

    print("=" * 70)
    print("VERIFIKASI CEPAT — Thermal Super-Resolution 4x")
    print("=" * 70)
    print(f"  perangkat : {device.upper()}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
    print(f"  data      : {len(ds)} patch uji (SUBSET, bukan 904 patch resmi)")
    print(f"  normalisasi: [{tmin:.0f}, {tmax:.0f}] °C")
    print()

    target = list(CKPT.items()) if args.semua else list(CKPT.items())[:1]
    hasil = {}

    for label, (arch, rel) in target:
        if not os.path.isfile(os.path.join(ROOT, rel)):
            print(f"  LEWATI {label}: checkpoint tidak ada")
            continue
        t0 = time.time()
        model, ck = muat(arch, rel, cfg, device)
        n_param = sum(p.numel() for p in model.parameters())
        scale = int(getattr(model, "upscale_factor"))

        psnr_m, psnr_b, ssim_m, mae_m, menang, n = [], [], [], [], 0, 0
        with torch.no_grad():
            for batch in loader:
                lr, hr = batch["lr"].to(device), batch["hr"].to(device)
                pred = model(lr)
                base = torch.nn.functional.interpolate(
                    lr, scale_factor=scale, mode="bicubic", align_corners=False)
                h = hr.cpu().numpy()
                pm = pred.cpu().numpy()
                pb = base.cpu().numpy()
                msk = batch.get("mask")
                for i in range(h.shape[0]):
                    vm = msk[i, 0].numpy() if msk is not None else None
                    mm = calculate_metrics(pm[i, 0], h[i, 0], methods=("psnr", "ssim", "mae"),
                                           data_range=1.0, valid_mask=vm)
                    mb = calculate_metrics(pb[i, 0], h[i, 0], methods=("psnr",),
                                           data_range=1.0, valid_mask=vm)
                    psnr_m.append(mm["PSNR"]); psnr_b.append(mb["PSNR"])
                    ssim_m.append(mm["SSIM"]); mae_m.append(mm["MAE"])
                    menang += int(mm["PSNR"] > mb["PSNR"]); n += 1

        pm_arr, pb_arr = np.array(psnr_m), np.array(psnr_b)
        d = pm_arr - pb_arr
        hasil[label] = {
            "psnr": float(pm_arr.mean()), "psnr_bicubic": float(pb_arr.mean()),
            "delta": float(d.mean()), "ssim": float(np.mean(ssim_m)),
            "mae_celsius": float(np.mean(mae_m) * (tmax - tmin)),
            "win_rate": float(menang / n), "n_patch": n,
            "params": int(n_param), "epoch": ck.get("epoch"),
            "detik": round(time.time() - t0, 1),
        }
        h = hasil[label]
        print(f"  {label}")
        print(f"    checkpoint : epoch {h['epoch']} · {h['params']:,} parameter")
        print(f"    PSNR       : {h['psnr']:.3f} dB  (bicubic {h['psnr_bicubic']:.3f} dB)")
        print(f"    selisih    : {h['delta']:+.3f} dB   <- harus POSITIF")
        print(f"    SSIM       : {h['ssim']:.4f}")
        print(f"    MAE        : {h['mae_celsius']:.4f} °C")
        print(f"    menang     : {menang}/{n} patch ({h['win_rate']*100:.1f} %)")
        print(f"    waktu      : {h['detik']} s")
        print()

    if not hasil:
        print("Tidak ada checkpoint yang dapat dimuat.")
        return 1

    utama = hasil.get("utama (ResidualThermalSR)")
    print("-" * 70)
    if utama:
        lulus = utama["delta"] > 0 and utama["win_rate"] >= 0.8
        print(f"  KESIMPULAN: model {'LEBIH BAIK' if utama['delta'] > 0 else 'TIDAK LEBIH BAIK'} "
              f"dari bicubic ({utama['delta']:+.3f} dB pada {utama['n_patch']} patch)")
        print(f"  STATUS    : {'LULUS' if lulus else 'PERIKSA'}")
        print()
        print("  Angka resmi laporan: 904 patch uji, PSNR 55,579 dB vs bicubic 54,067 dB")
        print("  (+1,513 dB), menang 904/904. Selisih kecil terhadap subset ini wajar")
        print("  karena jumlah dan komposisi patch berbeda.")
    print("-" * 70)

    out = os.path.join(ROOT, "results", "uji_verifikasi", "hasil_verifikasi.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"_keterangan": f"subset {len(ds)} patch, bukan angka resmi 904 patch",
                   "device": device, "hasil": hasil}, f, indent=2, ensure_ascii=False)
    print(f"  JSON: {os.path.relpath(out, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
