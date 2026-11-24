"""Training model pembanding Bab IV dengan protokol IDENTIK.

Dipanggil per arsitektur; pengaturan (split, seed, LR, batch, epochs, loss)
sama untuk semua model sehingga tabel perbandingan fair:

    python backend/scripts/train_comparison_models.py --arch espcn
    python backend/scripts/train_comparison_models.py --arch residual   # model kita, budget sama

Checkpoint disimpan di outputs/checkpoints/cmp_<arch>/best_model.pth
(JANGAN output/checkpoints/best_model.pth — itu model utama).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Windows: shared-memory berbasis file-descriptor bisa gagal dengan
# "Couldn't open shared file mapping ... error 1455" (commit/pagefile habis).
# Strategi file_system lebih hemat commit untuk DataLoader multi-worker.
try:
    torch.multiprocessing.set_sharing_strategy("file_system")
except Exception:
    pass

from src.data.cached_dataset import (CachedThermalSRDataset,  # noqa: E402
                                     InMemoryPatchDataset)
from src.models.comparison_models import ARCHS, build_comparison_model  # noqa: E402
from src.models.residual_thermal_sr import ResidualThermalSR  # noqa: E402
from src.training.trainer import train_model  # noqa: E402
from src.utils.reproducibility import set_global_seed  # noqa: E402

ALL_ARCHS = ARCHS + ("residual",)


def build_model(arch: str, upscale_factor: int = 4, features: int = 64,
                num_blocks: int = 8):
    if arch == "residual":
        return ResidualThermalSR(in_channels=1, num_blocks=num_blocks,
                                 features=features, upscale_factor=upscale_factor)
    return build_comparison_model(arch, in_channels=1, features=features,
                                  upscale_factor=upscale_factor)


def main():
    ap = argparse.ArgumentParser(description="Training model pembanding (protokol sama)")
    ap.add_argument("--arch", required=True, choices=list(ALL_ARCHS))
    ap.add_argument("--config", default="configs/exp_001.yaml")
    ap.add_argument("--data-dir", default="dataset/processed/patches")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=None,
                    help="Default: outputs/checkpoints/cmp_<arch>")
    ap.add_argument("--config-out", default=None,
                    help="Default: configs/cmp_<arch>.yaml")
    ap.add_argument("--num-workers", type=int, default=2,
                    help="Worker DataLoader (0 = paling hemat memori)")
    ap.add_argument("--metric-subset", type=int, default=2000,
                    help="Hitung PSNR/SSIM/MAE per epoch hanya dari N patch "
                         "(val_loss tetap seluruh val set); 0 = semua patch")
    ap.add_argument("--no-pin-memory", action="store_true",
                    help="Matikan pin_memory (hemat commit memori Windows)")
    ap.add_argument("--loss", default="composite", choices=["composite", "mse", "l1"],
                    help="composite (exp_001) / mse (VDSR paper) / l1 (arahan pembimbing, DEC-026)")
    ap.add_argument("--optimizer", default="adam", choices=["adam", "adamw"],
                    help="optimizer; 'adamw' = arahan pembimbing (DEC-026)")
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="weight decay (hanya berarti untuk adamw)")
    ap.add_argument("--amp", action="store_true",
                    help="Mixed precision fp16 (efek hanya bila CUDA ada). Pakai "
                         "setelan AMP yang SAMA untuk semua model pembanding.")
    ap.add_argument("--grad-clip", type=float, default=None,
                    help="Clip gradient norm (VDSR paper: 0.4). Default: 0.4 untuk vdsr")
    ap.add_argument("--limit-train", type=int, default=None,
                    help="Pakai hanya N patch pertama untuk TRAIN (uji cepat saja — "
                         "jangan untuk hasil final)")
    ap.add_argument("--allow-overwrite", action="store_true",
                    help="Izinkan run pendek (<= 2 epoch) menulis ke folder "
                         "checkpoint yang sudah berisi best_model.pth.")
    ap.add_argument("--packed", default=None,
                    help="Folder dataset yang sudah dipak (pack_dataset.py); "
                         "dipakai menggantikan pembacaan .npy per berkas.")
    ap.add_argument("--cache-ram", action="store_true",
                    help="Muat seluruh patch ke RAM (train ~1,4 GB + val ~1,1 GB); "
                         "hilangkan bottleneck I/O disk dan izinkan workers=0")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join("outputs", "checkpoints", f"cmp_{args.arch}")

    # PENGAMAN (sama seperti train_exp_001.py): uji cepat <= 2 epoch TIDAK boleh
    # menimpa checkpoint pembanding yang sudah ada. Kejadian nyata di model utama:
    # run 1 epoch menimpa best_model.pth epoch 38 karena history dianggap stale.
    _has_best = os.path.exists(os.path.join(out_dir, "best_model.pth"))
    if _has_best and args.epochs <= 2 and not args.allow_overwrite:
        print("=" * 60)
        print(f"DIBATALKAN: {out_dir} sudah berisi best_model.pth")
        print(f"  epoch run: {args.epochs} (<= 2 → dianggap uji cepat)")
        print("Pilih: --out-dir outputs/checkpoints/_smoke_<arch>  atau  --allow-overwrite")
        print("=" * 60)
        raise SystemExit(2)
    os.makedirs(out_dir, exist_ok=True)

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # --- protokol sama untuk semua arch ---
    config["experiment"]["id"] = f"cmp_{args.arch}"
    config["experiment"]["name"] = f"perbandingan_{args.arch}"
    config["model"] = {
        "name": args.arch,
        "num_residual_blocks": 8,
        "channels": 64,
        "upscale_factor": 4,
        "use_era5_aux": False,
    }
    config["training"].update({
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "checkpoint_dir": out_dir,
        "obsidian_log": False,          # hindari 4 note vault per model
    })
    config["training"]["learning_rate"] = args.lr
    config["seed"] = args.seed

    cfg_out = args.config_out or os.path.join("configs", f"cmp_{args.arch}.yaml")
    with open(cfg_out, "w") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)

    print("=" * 66)
    print(f"TRAINING PEMBANDING — arch={args.arch}")
    print(f"epochs={args.epochs} batch={args.batch_size} lr={args.lr} seed={args.seed}")
    print(f"checkpoint_dir={out_dir} | config={cfg_out}")
    print(f"CWD={os.getcwd()} | CUDA={torch.cuda.is_available()}")
    print("=" * 66, flush=True)

    set_global_seed(args.seed)

    if args.packed:
        from src.data.cached_dataset import PackedPatchDataset
        _ds_cls = PackedPatchDataset
    else:
        _ds_cls = InMemoryPatchDataset if args.cache_ram else CachedThermalSRDataset
    if args.cache_ram:
        import time as _t
        _t0 = _t.time()
        print("memuat dataset ke RAM (cache-ram) ...", flush=True)
    _root = args.packed or args.data_dir
    # Rentang normalisasi HARUS sama dengan yang dipakai saat training model utama.
    # Sebelumnya nilai ini hard-code (-10, 100); untuk dataset EE config memakai
    # temp_max=90, sehingga tanpa perbaikan ini metrik pembanding tidak sebanding.
    _tmin = float(config["data"].get("temp_min", -10.0))
    _tmax = float(config["data"].get("temp_max", 100.0))
    print(f"normalisasi: [{_tmin}, {_tmax}] °C", flush=True)
    kw = dict(root_dir=_root, split="train", normalize=True,
              temp_min=_tmin, temp_max=_tmax)
    if not (args.cache_ram or args.packed):
        kw["use_era5"] = False           # hanya kelas disk yang punya argumen ini
    train_ds = _ds_cls(**kw)
    kw_val = dict(kw, split="val")     # kelas & argumen sama dengan train
    val_ds = _ds_cls(**kw_val)
    if args.cache_ram and hasattr(train_ds, "nbytes"):
        gb = (train_ds.nbytes + val_ds.nbytes) / 1024 ** 3
        print(f"cache-ram siap: {gb:.2f} GB di RAM dalam {_t.time()-_t0:.0f}s", flush=True)
        args.num_workers = 0        # tak perlu worker; hindari shared memory
        print("cache-ram aktif → num_workers dipaksa 0", flush=True)
    if args.limit_train:
        # BUG: InMemoryPatchDataset (--cache-ram) tidak punya .patches, hanya
        # .names/.hr/.lr/.masks -> AttributeError. Batasi sesuai atribut yang ada.
        n = args.limit_train
        if hasattr(train_ds, "patches"):
            train_ds.patches = train_ds.patches[:n]
        else:
            train_ds.names = train_ds.names[:n]
            train_ds.hr = train_ds.hr[:n]
            train_ds.lr = train_ds.lr[:n]
            if getattr(train_ds, "masks", None) is not None:
                train_ds.masks = train_ds.masks[:n]
        print(f"PERINGATAN: uji cepat, train dibatasi {args.limit_train:,} patch",
              flush=True)
    print(f"train patches={len(train_ds):,} | val patches={len(val_ds):,}", flush=True)
    if len(train_ds) == 0:
        sys.exit("ERROR: tidak ada patch training.")

    grad_clip = args.grad_clip
    if grad_clip is None and args.arch == "vdsr":
        grad_clip = 0.4                     # Kim et al., CVPR 2016
        print("grad-clip default VDSR = 0.4", flush=True)
    print(f"grad_clip={grad_clip}", flush=True)

    pin = torch.cuda.is_available() and not args.no_pin_memory
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=pin,
                              persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=pin,
                            persistent_workers=args.num_workers > 0)
    print(f"dataloader: workers={args.num_workers} pin_memory={pin} "
          f"persistent={args.num_workers > 0}", flush=True)

    model = build_model(args.arch)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model={args.arch} params={n_params:,}", flush=True)

    t0 = time.time()
    model, history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        lr=args.lr,
        checkpoint_dir=out_dir,
        config_path=cfg_out,
        patience=config["training"]["early_stopping_patience"],
        lr_factor=config["training"]["scheduler_factor"],
        lr_patience=config["training"]["scheduler_patience"],
        seed=args.seed,
        metric_subset=(args.metric_subset or None),
        grad_clip=grad_clip,
        loss_name=args.loss,
        optimizer_name=args.optimizer,
        weight_decay=args.weight_decay,
        amp=args.amp,
    )
    elapsed = time.time() - t0

    hist_path = os.path.join(out_dir, "training_history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    meta = {
        "arch": args.arch,
        "params": n_params,
        "epochs_requested": args.epochs,
        "epochs_run": len(history.get("val_loss", [])),
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "elapsed_s": round(elapsed, 1),
        "num_workers": args.num_workers,
        "pin_memory": bool(torch.cuda.is_available() and not args.no_pin_memory),
        "metric_subset": args.metric_subset,
        "grad_clip": grad_clip,
        "loss": args.loss,
        "checkpoint": os.path.join(out_dir, "best_model.pth"),
        "split": {"train": "2023", "val": "2024"},
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    best = min(history.get("val_loss", [float("inf")]))
    print(f"\nSELESAI arch={args.arch} epochs={meta['epochs_run']} "
          f"best_val_loss={best:.6f} waktu={elapsed/60:.1f} menit", flush=True)
    print(f"checkpoint: {meta['checkpoint']}", flush=True)


if __name__ == "__main__":
    main()