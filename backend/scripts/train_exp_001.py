"""Training script untuk eksperimen exp_001 — Thermal Image Super Resolution.

Pipeline:
1. Load config dari configs/exp_001.yaml
2. Set seed untuk reproduksibilitas
3. Load CachedThermalSRDataset (train + val)
4. Inisialisasi ResidualThermalSR model
5. Train dengan trainer.train_model()
6. Log eksperimen ke experiment_registry

Usage:
    python backend/scripts/train_exp_001.py
    python backend/scripts/train_exp_001.py --epochs 10  # quick test
"""
import os
import sys
import argparse
import time

import torch
import yaml
from torch.utils.data import DataLoader

# Setup path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.cached_dataset import (CachedThermalSRDataset, InMemoryPatchDataset,
                                      PackedPatchDataset)
from src.models.residual_thermal_sr import ResidualThermalSR
from src.training.trainer import train_model
from src.utils.reproducibility import set_global_seed, create_config_manifest
from src.utils.experiment_tracker import log_experiment


def main():
    parser = argparse.ArgumentParser(description="Training exp_001")
    parser.add_argument("--config", default="configs/exp_001.yaml",
                        help="Path ke config YAML")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override epochs (untuk quick test)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override batch size")
    parser.add_argument("--data-dir", default="dataset/processed/patches",
                        help="Root directory untuk patch .npy")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path ke checkpoint .pth untuk resume training")
    parser.add_argument("--amp", action="store_true",
                        help="Mixed precision fp16 (hanya berefek bila CUDA ada). "
                             "Percepat training di GPU server; di CPU otomatis mati.")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="Worker DataLoader. 0 = main process (aman untuk RAM "
                             "kecil); di server kampus 4-8 lebih cepat.")
    parser.add_argument("--no-pin-memory", action="store_true",
                        help="Matikan pin_memory (wajib bila commit memori Windows "
                             "sempit / muncul error shared file mapping 1455).")
    parser.add_argument("--metric-subset", type=int, default=None,
                        help="Hitung PSNR/SSIM per epoch hanya dari N patch val "
                             "(val_loss tetap dari seluruh val set).")
    parser.add_argument("--packed", default=None,
                        help="Path dataset terpak (PackedPatchDataset). Memuat jauh lebih "
                             "cepat daripada puluhan ribu .npy.")
    parser.add_argument("--cache-ram", action="store_true",
                        help="Muat seluruh patch ke RAM (~3 GB) agar epoch tidak "
                             "dibatasi I/O baca berkas kecil.")
    parser.add_argument("--sharing-strategy", choices=["default", "file_system"],
                        default="default",
                        help="Strategi sharing tensor antar worker. Pakai "
                             "file_system bila muncul error shared file mapping.")
    parser.add_argument("--checkpoint-dir", default=None,
                        help="Override folder checkpoint (config: "
                             "training.checkpoint_dir). Pakai folder terpisah "
                             "untuk uji cepat, mis. outputs/checkpoints/_smoke.")
    parser.add_argument("--allow-overwrite", action="store_true",
                        help="Izinkan run pendek (<= 2 epoch) menulis ke folder "
                             "checkpoint yang sudah berisi best_model.pth.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Override config.seed. Dipakai untuk pengulangan "
                             "multi-seed: setiap seed WAJIB memakai --checkpoint-dir "
                             "terpisah agar hasil utama tidak tertimpa.")
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Override jika diberikan
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    if args.checkpoint_dir is not None:
        config["training"]["checkpoint_dir"] = args.checkpoint_dir

    # PENGAMAN multi-seed: `--seed` WAJIB disertai `--checkpoint-dir` terpisah.
    # Tanpa ini, pengulangan seed akan menulis best_model.pth ke folder run utama
    # dan menghapus hasil resmi exp_004 (epoch 19, PSNR 55,579 dB) — dilarang
    # AGENTS.md butir 4. Diperiksa SEBELUM pengaman uji-cepat di bawah, karena
    # `--epochs 1` akan memicu pengaman itu lebih dulu dan menutupi masalah ini.
    if args.seed is not None and args.checkpoint_dir is None:
        print("=" * 60)
        print("DITOLAK: --seed dipakai tanpa --checkpoint-dir.")
        print("Pengulangan seed akan menimpa best_model.pth run utama.")
        print()
        print("Pakai folder terpisah, mis.:")
        print(f"  --seed {args.seed} --checkpoint-dir outputs/checkpoints/exp_004_s{args.seed}")
        print("=" * 60)
        sys.exit(2)

    # PENGAMAN: uji cepat (<= 2 epoch) tidak boleh menimpa checkpoint resmi.
    # Kejadian nyata: run uji 1 epoch menimpa best_model.pth epoch 38 karena
    # training_history.json dianggap stale → best_val_loss = inf → epoch-1
    # langsung dianggap "best". Sekarang dipisah atau minta --allow-overwrite.
    _ckpt_dir = config["training"]["checkpoint_dir"]
    _has_best = os.path.exists(os.path.join(_ckpt_dir, "best_model.pth"))
    if _has_best and config["training"]["epochs"] <= 2 and not args.allow_overwrite:
        print("=" * 60)
        print("DIBATALKAN: folder checkpoint sudah berisi best_model.pth")
        print(f"  folder   : {_ckpt_dir}")
        print(f"  epoch run: {config['training']['epochs']} (<= 2 → dianggap uji cepat)")
        print()
        print("Pilih salah satu:")
        print("  1) --checkpoint-dir outputs/checkpoints/_smoke   (folder terpisah, disarankan)")
        print("  2) --allow-overwrite                             (hanya bila memang mau menimpa)")
        print("=" * 60)
        sys.exit(2)

    seed = config.get("seed", 42)
    if args.seed is not None:
        seed = args.seed
        print(f"[SEED OVERRIDE] seed config diganti {config.get('seed', 42)} → {seed}")
    print("=" * 60)
    print("TRAINING EXP_001 — Thermal Image Super Resolution")
    print("=" * 60)
    print(f"Config: {args.config}")
    print(f"Seed: {seed}")
    print(f"Epochs: {config['training']['epochs']}")
    print(f"Batch size: {config['training']['batch_size']}")
    print(f"Learning rate: {config['training']['learning_rate']}")
    print(f"Data dir: {args.data_dir}")
    print(f"AMP (mixed precision): {args.amp}")
    print(f"Cek mask QA_PIXEL: {'ada' if os.path.isdir(os.path.join(args.data_dir, 'train', 'mask')) else 'TIDAK ADA (jalur validitas DN)'}")
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print()

    # Set seed
    set_global_seed(seed)

    # Load datasets
    print("Loading datasets...")
    # --cache-ram: muat semua patch ke RAM (train 30k + val 26k ~ 2,8 GB).
    # Tanpa ini, tiap epoch membuka ~176 ribu berkas .npy kecil; di mesin ini
    # biaya I/O + antivirus membuat epoch 6-8 menit padahal GPU hanya 12 ms/step.
    if args.packed:
        _ds_cls = PackedPatchDataset
    else:
        _ds_cls = InMemoryPatchDataset if args.cache_ram else CachedThermalSRDataset
    if args.cache_ram:
        print("Mode cache-ram: memuat seluruh patch ke RAM (perlu ~3 GB)...")
    def _buat(split: str):
        kw = dict(root_dir=args.packed or args.data_dir, split=split, normalize=True,
                  temp_min=config["data"]["temp_min"],
                  temp_max=config["data"]["temp_max"])
        # Hanya CachedThermalSRDataset yang punya use_era5.
        if _ds_cls is CachedThermalSRDataset:
            kw["use_era5"] = config["model"].get("use_era5_aux", True)
        return _ds_cls(**kw)

    train_ds = _buat("train")
    val_ds = _buat("val")
    print(f"Train patches: {len(train_ds)}")
    print(f"Val patches: {len(val_ds)}")

    if len(train_ds) == 0:
        print("ERROR: Tidak ada patch training. Jalankan preprocess_java_patches.py dulu.")
        sys.exit(1)

    # Strategi sharing multiprocessing (opsional, untuk mesin dengan commit
    # memori sempit / error "shared file mapping ... 1455").
    if args.sharing_strategy == "file_system":
        import torch.multiprocessing as mp
        mp.set_sharing_strategy("file_system")

    # DataLoaders
    pin = torch.cuda.is_available() and not args.no_pin_memory
    nw = max(0, int(args.num_workers))
    print(f"DataLoader: num_workers={nw} pin_memory={pin}")
    train_loader = DataLoader(
        train_ds,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=nw,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=nw,
        pin_memory=pin,
    )

    # Model
    print("\nInitializing model...")
    model = ResidualThermalSR(
        in_channels=1,
        num_blocks=config["model"]["num_residual_blocks"],
        features=config["model"]["channels"],
        upscale_factor=config["model"]["upscale_factor"],
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: ResidualThermalSR")
    print(f"Parameters: {n_params:,}")

    # Training
    print("\nStarting training...")
    t0 = time.time()

    model, history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=config["training"]["epochs"],
        lr=config["training"]["learning_rate"],
        checkpoint_dir=config["training"]["checkpoint_dir"],
        config_path=args.config,
        patience=config["training"]["early_stopping_patience"],
        lr_factor=config["training"]["scheduler_factor"],
        lr_patience=config["training"]["scheduler_patience"],
        seed=seed,
        resume_from=args.resume,
        metric_subset=args.metric_subset,
        amp=args.amp,
        # Kunci `loss:`/`optimizer:` di YAML sebelumnya TIDAK terbaca — selalu
        # jatuh ke default trainer (composite + Adam). Sejak 2026-11-18 dibaca
        # dari config supaya eksperimen (mis. L1 + AdamW, DEC-026) benar-benar
        # dijalankan sesuai yang tertulis.
        loss_name=str(config["training"].get("loss", "composite")),
        optimizer_name=str(config["training"].get("optimizer", "adam")),
        weight_decay=float(config["training"].get("weight_decay", 0.0)),
    )

    elapsed = time.time() - t0
    print(f"\nTraining selesai dalam {elapsed:.1f}s ({elapsed/60:.1f} menit)")

    # Log experiment
    print("\nLogging experiment...")
    # history is a dict with list values (e.g. {"train_loss": [...], "val_loss": [...]})
    val_losses = history.get("val_loss", [])
    epochs = history.get("epoch", list(range(1, len(val_losses) + 1)))
    best_val_loss = min(val_losses) if val_losses else float("inf")
    best_epoch = epochs[val_losses.index(best_val_loss)] if val_losses else 0
    psnrs = history.get("psnr", [])
    best_psnr = max(psnrs) if psnrs else 0.0
    ssims = history.get("ssim", [])
    maes = history.get("mae", [])
    best_idx = val_losses.index(best_val_loss) if val_losses else 0
    best_ssim = ssims[best_idx] if len(ssims) > best_idx else 0.0
    best_mae = maes[best_idx] if len(maes) > best_idx else 0.0
    final_epoch = len(val_losses)

    log_experiment(
        experiment_id=config["experiment"]["id"],
        exp_type="training",
        config_name=config["experiment"]["name"],
        model_name=config["model"]["name"],
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        best_psnr=best_psnr,
        best_ssim=best_ssim,
        best_mae=best_mae,
        total_epochs=final_epoch,
        duration_seconds=elapsed,
        seed=seed,
        notes=(
            f"Resume chain; batch={config['training']['batch_size']}; "
            f"lr={config['training']['learning_rate']}; "
            f"upscale={config['model']['upscale_factor']}x; "
            f"blocks={config['model']['num_residual_blocks']}; "
            f"channels={config['model']['channels']}; "
            f"era5_aux={config['model'].get('use_era5_aux', False)}; "
            f"params={n_params}; "
            f"train_patches={len(train_ds)}; val_patches={len(val_ds)}"
        ),
        tags=["thermal-sr", "residual-cnn", f"factor-{config['model']['upscale_factor']}"],
    )

    print(f"\nBest val_loss: {best_val_loss:.6f}")
    print(f"Final epoch: {final_epoch}")
    print(f"Parameters: {n_params:,}")
    print(f"Training time: {elapsed:.1f}s")
    print("\nSelesai!")


if __name__ == "__main__":
    main()
