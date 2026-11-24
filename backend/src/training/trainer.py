"""Training loop for the super-resolution model.

Fitur:
    - Early stopping (patience berbasis val_loss)
    - LR scheduler (ReduceLROnPlateau)
    - Best model tracking (simpan model dengan val_loss terbaik)
    - Training logger ke Obsidian (metrik per epoch + ringkasan)
    - Checkpoint periodik + checkpoint terbaik

Integrasi:
    - Memakai ThermalSRLoss dari models.residual_thermal_sr
    - Memakai calculate_metrics dari evaluation.evaluator untuk PSNR/SSIM/MAE
    - Memakai training_logger untuk catatan Obsidian
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader


# --------------------------------------------------------------------------- #
#  Helper: setup deterministik (juga dipakai oleh reproducibility module)
# --------------------------------------------------------------------------- #

class _MaskedMSE(nn.Module):
    """MSE yang menghormati mask validitas (pengganti nn.MSELoss untuk loss_name="mse").

    Kenapa perlu: `nn.MSELoss` hanya menerima 2 argumen, sedangkan `train_model`
    meneruskan mask sebagai argumen ke-3 -> TypeError (bug nyata 2026-10-28 pada
    jalur `--loss mse` di dataset yang punya folder mask/). Selain itu target HR
    dataset baru bisa mengandung NaN di piksel tidak valid, dan MSE atas NaN
    menghasilkan loss NaN. Di sini target di-nan_to_num dan hanya piksel valid
    yang dihitung; bila mask None, hasilnya identik dengan F.mse_loss biasa.
    """

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is None:
            return torch.nn.functional.mse_loss(pred, target)
        t = torch.nan_to_num(target, nan=0.0)
        m = mask.to(dtype=pred.dtype)
        if m.ndim == 3:
            m = m.unsqueeze(1)
        return (((pred - t) * m) ** 2).sum() / m.sum().clamp(min=1.0)


class _MaskedL1(nn.Module):
    """L1 (MAE) yang menghormati mask validitas — loss_name="l1".

    L1 adalah loss standar pada literatur SR (EDSR/RCAN/SRGAN): tidak
    mengkuadratkan galat, sehingga tepi objek tidak "dihaluskan" seperti MSE.
    Catatan jujur: PSNR secara matematis dioptimalkan oleh MSE, jadi latihan
    dengan L1 bisa memberi PSNR sedikit lebih rendah walau tepi lebih tajam.
    """

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is None:
            return torch.nn.functional.l1_loss(pred, target)
        t = torch.nan_to_num(target, nan=0.0)
        m = mask.to(dtype=pred.dtype)
        if m.ndim == 3:
            m = m.unsqueeze(1)
        return ((pred - t).abs() * m).sum() / m.sum().clamp(min=1.0)


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Atur seed untuk Python, NumPy, dan PyTorch.

    Bila deterministic=True, pakai mode deterministik PyTorch
    (sedikit lebih lambat tapi hasil dapat direproduksi).
    """
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


# --------------------------------------------------------------------------- #
#  Fungsi utama
# --------------------------------------------------------------------------- #

def _read_previous_best(checkpoint_dir: str) -> Optional[float]:
    r"""Baca val_loss terbaik yang SUDAH tercapai dari artefak di checkpoint_dir.

    Urutan pencarian:
      1. `_meta.val_loss` pada `best_model.pth` (paling akurat),
      2. `min(val_loss)` pada `training_history.json` — tetap dipakai walau
         file itu "stale" terhadap checkpoint, karena nilainya nyata dari run
         sebelumnya dan hanya dipakai sebagai ambang pengaman,
      3. None bila tidak ada yang terbaca.

    Dipakai supaya run uji pendek tidak menimpa model terbaik yang lebih baik
    hanya karena riwayat epoch tidak lengkap.
    """
    best_path = os.path.join(checkpoint_dir, "best_model.pth")
    if os.path.isfile(best_path):
        try:
            ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
            meta = ckpt.get("_meta") or {}
            val = meta.get("val_loss")
            if val is not None and np.isfinite(float(val)):
                return float(val)
        except Exception:
            pass
    hist_path = os.path.join(checkpoint_dir, "training_history.json")
    if os.path.isfile(hist_path):
        try:
            with open(hist_path) as f:
                h = json.load(f)
            vals = [float(v) for v in (h.get("val_loss") or [])
                    if v is not None and np.isfinite(float(v))]
            if vals:
                return min(vals)
        except Exception:
            pass
    return None


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 50,
    lr: float = 1e-4,
    checkpoint_dir: str = "results/checkpoints",
    config_path: str = "configs/exp_001.yaml",
    patience: int = 10,
    lr_factor: float = 0.5,
    lr_patience: int = 5,
    lr_min: float = 1e-7,
    eval_interval: int = 1,
    data_range: float = 1.0,
    seed: int = 42,
    deterministic: bool = True,
    resume_from: Optional[str] = None,
    metric_subset: Optional[int] = None,
    grad_clip: Optional[float] = None,
    loss_name: str = "composite",
    optimizer_name: str = "adam",
    weight_decay: float = 0.0,
    amp: bool = False,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Latih model super-resolution.

    Args:
        model: Model yang akan dilatih.
        train_loader: DataLoader untuk data latih (LR, HR) pairs.
        val_loader: DataLoader untuk data validasi.
        epochs: Jumlah epoch maksimal.
        lr: Learning rate awal.
        checkpoint_dir: Direktori penyimpanan checkpoint.
        config_path: Path ke YAML konfigurasi.
        patience: Jumlah epoch tanpa perbaikan val_loss sebelum early stop.
        lr_factor: Faktor pengurangan LR saat plateau.
        lr_patience: Jumlah epoch tanpa perbaikan sebelum LR diturunkan.
        lr_min: Learning rate minimum.
        eval_interval: Evaluasi metrik (PSNR/SSIM) setiap N epoch.
        data_range: Rentang data untuk PSNR/SSIM.
        seed: Seed untuk reproduksibilitas.
        deterministic: Pakai mode deterministik PyTorch.
        resume_from: Lanjutkan dari checkpoint .pth.
        grad_clip: Bila diisi, gradient norm di-clip ke nilai ini tiap step
            (`clip_grad_norm_`). VDSR (Kim et al.) mensyaratkan adjustable
            gradient clipping; tanpa ini VDSR praktis tidak belajar.
        metric_subset: Bila diisi N, metrik PSNR/SSIM/MAE per epoch dihitung
            hanya dari N patch validasi pertama. Val_loss (dasar early
            stopping & LR scheduler) tetap dihitung dari SELURUH val set —
            opsi ini hanya mempercepat logging metrik, yang di loop Python
            per-patch bisa memakan menit/epoch di 26 ribu patch.
        amp: Mixed precision (fp16 autocast + GradScaler) bila CUDA tersedia.
            Mempercepat training pada GPU server; di CPU otomatis nonaktif.
            CATATAN METODOLOGI: hasil angka dengan AMP bisa sedikit berbeda
            dari run fp32, jadi seluruh model dalam satu tabel perbandingan
            harus memakai setelan AMP yang sama.

    Returns:
        Tuple (model terlatih, riwayat training).
    """
    set_seed(seed, deterministic=deterministic)

    # Load config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f) or {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Mixed precision (opsional). Hanya aktif di CUDA; di CPU otomatis mati
    # supaya unit test & demo di laptop tetap jalan apa adanya.
    use_amp = bool(amp) and device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)  # torch lama
    if amp and not use_amp:
        print("[amp] diminta, tetapi CUDA tidak tersedia → AMP dimatikan (fp32)")
    elif use_amp:
        print("[amp] mixed precision AKTIF (fp16 autocast + GradScaler)")

    # Setup optimizer, loss, scheduler
    # AdamW memisahkan weight decay dari gradien (Adam biasa mencampurnya sebagai
    # L2 di dalam gradien). Dipakai bila optimizer_name="adamw".
    _opt = (optimizer_name or "adam").lower()
    if _opt == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                      weight_decay=weight_decay)
    elif _opt == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                     weight_decay=weight_decay)
    else:
        raise ValueError(f"optimizer tidak dikenal: {optimizer_name} "
                         f"(pilih 'adam' atau 'adamw')")

    # Loss: "composite" (0.6 MAE + 0.2 MSE + 0.2 gradien, dipakai exp_001),
    # "l1" (MAE murni, standar literatur SR), atau "mse" polos (VDSR paper).
    if loss_name == "mse":
        # bukan nn.MSELoss: train_model memanggil criterion(out, hr, mask)
        criterion = _MaskedMSE()
    elif loss_name == "l1":
        criterion = _MaskedL1()
    else:
        try:
            from src.models.residual_thermal_sr import ThermalSRLoss
            criterion = ThermalSRLoss()
        except (ImportError, ModuleNotFoundError):
            criterion = nn.MSELoss()
    print(f"loss={loss_name} | optimizer={_opt} | weight_decay={weight_decay}")

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=lr_factor,
        patience=lr_patience,
        min_lr=lr_min,
    )

    os.makedirs(checkpoint_dir, exist_ok=True)

    # State tracking
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    start_epoch = 1
    history: Dict[str, list] = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "lr": [],
        "psnr": [],
        "ssim": [],
        "mae": [],
    }

    # --- Resume dari checkpoint ---
    if resume_from and os.path.isfile(resume_from):
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        best_epoch = int(ckpt.get("epoch", 0))
        start_epoch = best_epoch + 1
        # Load history dari JSON hanya jika tidak stale (cover sampai ckpt epoch)
        hist_path = os.path.join(checkpoint_dir, "training_history.json")
        if os.path.isfile(hist_path):
            with open(hist_path) as f:
                loaded = json.load(f)
            if loaded.get("epoch") and len(loaded["epoch"]) >= best_epoch:
                history = loaded
                best_val_loss = min(history["val_loss"])
                best_epoch = history["epoch"][history["val_loss"].index(best_val_loss)]
                if history["epoch"]:
                    start_epoch = max(history["epoch"]) + 1  # history bisa lebih maju dari ckpt
            else:
                print(f"   (training_history.json stale — {len(loaded.get('epoch',[]))} epoch, diabaikan)")
                # PENGAMAN: jangan jatuh ke inf. Kalau inf, epoch pertama yang
                # selesai akan menimpa best_model.pth walau lebih buruk dari
                # model terbaik yang sudah ada (kejadian nyata: run uji 1 epoch
                # menimpa checkpoint epoch 38).
                prev = _read_previous_best(checkpoint_dir)
                if prev is not None:
                    best_val_loss = float(prev)
                    print(f"   → best lama dipertahankan: val_loss={best_val_loss:.6f} "
                          "(run baru harus lebih baik untuk menimpa best_model.pth)")
                else:
                    print("   → best lama tidak terbaca; best_model.pth lama tetap "
                          "tidak ditimpa kecuali val_loss lebih baik")
        print(f"🔄 Resume dari {resume_from} — epoch {ckpt.get('epoch', 0)} → lanjut epoch {start_epoch}")
        print(f"   best_val_loss={best_val_loss:.6f} (epoch {best_epoch})")
    elif resume_from:
        print(f"⚠️  Checkpoint tidak ditemukan: {resume_from}, mulai dari epoch 1")

    start_time = time.time()

    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.time()

        # --- Train ---
        model.train()
        total_loss = 0.0
        n_batches = 0
        for batch_idx, batch in enumerate(train_loader):
            # Support dict batch ({"lr":..., "hr":...}) and tuple batch (lr, hr)
            if isinstance(batch, dict):
                lr_imgs, hr_imgs = batch["lr"], batch["hr"]
            else:
                lr_imgs, hr_imgs = batch
            lr_imgs = lr_imgs.to(device)
            hr_imgs = hr_imgs.to(device)

            # Mask valid (QA_PIXEL): hanya piksel valid yang dihitung ke loss.
            # WAJIB dipindah ke device & dijadikan float: dataset mengembalikan
            # mask di CPU (bug nyata 2026-10-28 -> RuntimeError cuda:0 vs cpu).
            # Dataset lama tidak punya folder mask/ sehingga jalur ini belum
            # pernah teruji sebelum rebuild bicubic.
            msk = batch.get("mask") if isinstance(batch, dict) else None
            if msk is not None:
                msk = msk.to(device=device, dtype=torch.float32)
                if msk.ndim == 3:
                    msk = msk.unsqueeze(1)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(lr_imgs)
                loss = criterion(outputs, hr_imgs, msk) if msk is not None \
                    else criterion(outputs, hr_imgs)

            optimizer.zero_grad()
            if use_amp:
                # Urutan wajib untuk AMP: scale → backward → unscale → clip
                # → step → update. Clipping SEBELUM unscale akan memakai
                # gradien yang masih ter-scale (salah besar).
                scaler.scale(loss).backward()
                if grad_clip is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip is not None:
                    # VDSR (Kim et al., 2016) mensyaratkan adjustable gradient
                    # clipping agar 20-layer residual net bisa dilatih stabil.
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_train_loss = total_loss / max(n_batches, 1)

        # --- Validate ---
        model.eval()
        val_loss = 0.0
        n_val = 0
        all_preds: list = []
        all_targets: list = []
        all_masks: list = []          # mask QA_PIXEL (bila ada) untuk metrik

        with torch.no_grad():
            for batch in val_loader:
                if isinstance(batch, dict):
                    lr_imgs, hr_imgs = batch["lr"], batch["hr"]
                else:
                    lr_imgs, hr_imgs = batch
                lr_imgs = lr_imgs.to(device)
                hr_imgs = hr_imgs.to(device)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    outputs = model(lr_imgs)
                msk_v = batch.get("mask") if isinstance(batch, dict) else None
                if msk_v is not None:
                    # sama seperti loop train: pindah ke device + float
                    msk_v = msk_v.to(device=device, dtype=torch.float32)
                    if msk_v.ndim == 3:
                        msk_v = msk_v.unsqueeze(1)
                val_loss += (criterion(outputs, hr_imgs, msk_v).item()
                             if msk_v is not None else criterion(outputs, hr_imgs).item())
                n_val += 1

                if epoch % eval_interval == 0:
                    # Bila metric_subset diisi, hanya kumpulkan N patch pertama
                    # (menghemat RAM & waktu loop metrik per-patch).
                    msk_b = batch.get("mask") if isinstance(batch, dict) else None
                    if metric_subset is None:
                        all_preds.append(outputs.cpu().numpy())
                        all_targets.append(hr_imgs.cpu().numpy())
                        if msk_b is not None:
                            all_masks.append(msk_b.cpu().numpy())
                    else:
                        collected = sum(a.shape[0] for a in all_preds)
                        if collected < metric_subset:
                            take = min(metric_subset - collected, outputs.shape[0])
                            all_preds.append(outputs[:take].cpu().numpy())
                            all_targets.append(hr_imgs[:take].cpu().numpy())
                            if msk_b is not None:
                                all_masks.append(msk_b[:take].cpu().numpy())

        val_loss = val_loss / max(n_val, 1)

        # --- Metrik (opsional, setiap eval_interval) ---
        psnr_val = 0.0
        ssim_val = 0.0
        mae_val = 0.0

        if epoch % eval_interval == 0 and all_preds:
            try:
                from src.evaluation.evaluator import calculate_metrics
                psnrs, ssims, maes = [], [], []
                has_mask = bool(all_masks) and len(all_masks) == len(all_preds)
                for bi, (pred_batch, tgt_batch) in enumerate(zip(all_preds, all_targets)):
                    msk_batch = all_masks[bi] if has_mask else None
                    for i in range(pred_batch.shape[0]):
                        pred = pred_batch[i]
                        tgt = tgt_batch[i]
                        # Flatten ke 2D bila perlu
                        if pred.ndim == 3:
                            pred = pred[0] if pred.shape[0] == 1 else pred.mean(axis=0)
                        if tgt.ndim == 3:
                            tgt = tgt[0] if tgt.shape[0] == 1 else tgt.mean(axis=0)
                        vm_i = None
                        if has_mask and msk_batch is not None:
                            vm_i = msk_batch[i]
                            if vm_i.ndim == 3:
                                vm_i = vm_i[0]
                        m = calculate_metrics(
                            pred, tgt,
                            methods=("psnr", "ssim", "mae"),
                            data_range=data_range,
                            valid_mask=vm_i,
                        )
                        psnrs.append(m["PSNR"])
                        ssims.append(m["SSIM"])
                        maes.append(m["MAE"])
                psnr_val = float(np.mean(psnrs)) if psnrs else 0.0
                ssim_val = float(np.mean(ssims)) if ssims else 0.0
                mae_val = float(np.mean(maes)) if maes else 0.0
            except (ImportError, ModuleNotFoundError, ValueError):
                pass  # metrik tidak kritis, lanjut

        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        # --- Catat history ---
        history["epoch"].append(epoch)
        history["train_loss"].append(float(avg_train_loss))
        history["val_loss"].append(float(val_loss))
        history["lr"].append(float(current_lr))
        history["psnr"].append(float(psnr_val))
        history["ssim"].append(float(ssim_val))
        history["mae"].append(float(mae_val))

        print(
            f"Epoch {epoch}/{epochs} | "
            f"train={avg_train_loss:.6f} val={val_loss:.6f} | "
            f"lr={current_lr:.2e} | "
            f"PSNR={psnr_val:.2f} SSIM={ssim_val:.4f} MAE={mae_val:.4f} | "
            f"{epoch_time:.1f}s"
        )

        # --- LR scheduler ---
        scheduler.step(val_loss)

        # --- Best model tracking ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            save_checkpoint(
                model, optimizer, epoch, config,
                checkpoint_dir,
                filename="best_model.pth",
                meta={"val_loss": float(val_loss), "epoch": int(epoch),
                      "is_best": True, "amp": bool(use_amp),
                      "seed": int(seed)},
            )
            print(f"  ★ Best model disimpan (val_loss={val_loss:.6f})")
        else:
            epochs_no_improve += 1

        # --- Checkpoint periodik ---
        if epoch % 10 == 0:
            save_checkpoint(
                model, optimizer, epoch, config,
                checkpoint_dir,
                filename=f"checkpoint_epoch_{epoch}.pth",
            )

        # --- Early stopping ---
        if epochs_no_improve >= patience:
            print(f"\n⛔ Early stopping pada epoch {epoch}: "
                  f"{patience} epoch tanpa perbaikan val_loss.")
            break

    total_time = time.time() - start_time

    # --- Simpan history JSON ---
    history_path = os.path.join(checkpoint_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    # --- Catat ke Obsidian ---
    summary = {
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "total_epochs_run": len(history["epoch"]),
        "total_time_seconds": float(total_time),
        "final_lr": float(optimizer.param_groups[0]["lr"]),
        "seed": seed,
        "deterministic": deterministic,
        "config": config,
    }

    try:
        from src.data.preprocessing_logger import _project_root as _get_root
        _log_training_to_obsidian(history, summary, config, config_path)
    except Exception as exc:
        print(f"[training_logger] Gagal mencatat ke Obsidian: {exc}")

    print(f"\n✅ Training selesai — Best epoch: {best_epoch} "
          f"(val_loss={best_val_loss:.6f}) "
          f"Total waktu: {total_time:.1f}s")

    return model, history


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    config: dict,
    checkpoint_dir: str,
    filename: Optional[str] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Simpan checkpoint model + optimizer + config + epoch + `_meta`.

    Args:
        model: Model yang dilatih.
        optimizer: Optimizer.
        epoch: Nomor epoch.
        config: Dict konfigurasi.
        checkpoint_dir: Direktori penyimpanan.
        filename: Nama file. Bila None, pakai format default.
        meta: Info audit (mis. val_loss/psnr epoch ini). Disimpan sebagai
            `_meta` supaya nilai terbaik dapat dibaca ulang TANPA menebak —
            inilah dasar pengaman "run pendek tidak boleh menimpa model
            terbaik" saat training_history.json hilang/stale.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    if filename is None:
        filename = f"checkpoint_epoch_{epoch}.pth"

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "config": config,
    }
    if meta:
        checkpoint["_meta"] = dict(meta)
    torch.save(checkpoint, os.path.join(checkpoint_dir, filename))


# --------------------------------------------------------------------------- #
#  Logger ke Obsidian
# --------------------------------------------------------------------------- #

def _log_training_to_obsidian(
    history: Dict[str, list],
    summary: Dict[str, Any],
    config: dict,
    config_path: str,
) -> str:
    """Catat hasil training ke Obsidian/08_Experiments/.

    Format: tabel metrik per epoch + ringkasan + rekomendasi.
    """
    # Tentukan path Obsidian
    # backend/src/training/trainer.py -> parents[3] = project root
    here = Path(__file__).resolve()
    project_root = here.parents[3]
    obsidian_log_dir = project_root / "Obsidian" / "08_Experiments"

    obsidian_log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config_name = Path(config_path).stem
    filename = f"Training_{config_name}_{timestamp}.md"
    out_path = obsidian_log_dir / filename

    # --- Frontmatter ---
    lines = [
        "---",
        f"timestamp: {timestamp}",
        f"experiment: training",
        f"config: {config_name}",
        f"best_epoch: {summary['best_epoch']}",
        f"best_val_loss: {summary['best_val_loss']:.6f}",
        f"total_epochs: {summary['total_epochs_run']}",
        f"duration_s: {summary['total_time_seconds']:.1f}",
        f"seed: {summary['seed']}",
        f"deterministic: {summary['deterministic']}",
        "---",
        "",
        f"# Training Log — {config_name}",
        "",
        f"> Dibuat otomatis: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Ringkasan",
        "",
        f"| Metrik | Nilai |",
        f"|---|---|",
        f"| Best epoch | {summary['best_epoch']} |",
        f"| Best val_loss | {summary['best_val_loss']:.6f} |",
        f"| Total epoch dijalankan | {summary['total_epochs_run']} |",
        f"| Total waktu | {summary['total_time_seconds']:.1f}s "
        f"({summary['total_time_seconds']/60:.1f}m) |",
        f"| Seed | {summary['seed']} |",
        f"| Deterministic | {summary['deterministic']} |",
        f"| Final LR | {summary['final_lr']:.2e} |",
        "",
        "## Konfigurasi",
        "",
        "```yaml",
        yaml.dump(config, default_flow_style=False, sort_keys=False),
        "```",
        "",
        "## Metrik per Epoch",
        "",
        "| Epoch | Train Loss | Val Loss | LR | PSNR (dB) | SSIM | MAE |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]

    n = len(history["epoch"])
    for i in range(n):
        lines.append(
            f"| {history['epoch'][i]} "
            f"| {history['train_loss'][i]:.6f} "
            f"| {history['val_loss'][i]:.6f} "
            f"| {history['lr'][i]:.2e} "
            f"| {history['psnr'][i]:.2f} "
            f"| {history['ssim'][i]:.4f} "
            f"| {history['mae'][i]:.4f} |"
        )

    lines += [
        "",
        "## Rekomendasi",
        "",
    ]

    # --- Rekomendasi otomatis ---
    recs = _training_recommendations(history, summary)
    for r in recs:
        lines.append(f"- {r}")

    lines += [
        "",
        "## History JSON",
        "",
        "```json",
        json.dumps(history, indent=2),
        "```",
        "",
        f"⬅️ [[Status Dashboard]]",
        "",
    ]

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[training_logger] Catatan tersimpan: {out_path}")
    return str(out_path)


def _training_recommendations(
    history: Dict[str, list],
    summary: Dict[str, Any],
) -> list:
    """Hasilkan rekomendasi berdasarkan riwayat training."""
    recs = []
    n = len(history["epoch"])

    if n == 0:
        return ["Tidak ada epoch tercatat."]

    val_losses = history["val_loss"]
    train_losses = history["train_loss"]

    # Cek convergence
    if n < 10:
        recs.append("⚠️ Training berhenti terlalu cepat (<10 epoch). "
                     "Pertimbangkan menambah patience atau cek data.")
    else:
        last_5 = val_losses[-5:]
        if max(last_5) - min(last_5) < 1e-4:
            recs.append("✅ Val loss konvergen di 5 epoch terakhir. "
                         "Model bisa dianggap konvergen.")

    # Cek overfitting
    if train_losses and val_losses:
        gap = val_losses[-1] - train_losses[-1]
        if gap > 0.01 and gap / max(train_losses[-1], 1e-8) > 0.5:
            recs.append("⚠️ Val loss >> train loss — indikasi overfitting. "
                         "Pertimbangkan: dropout, weight decay, data augmentation, "
                         "atau kurangi epoch.")
        elif gap < 0.001:
            recs.append("✅ Train dan val loss sebanding — tidak ada overfitting signifikan.")

    # Cek LR
    lrs = history["lr"]
    if lrs and lrs[-1] < lrs[0] * 0.1:
        recs.append(f"ℹ️ LR diturunkan dari {lrs[0]:.2e} ke {lrs[-1]:.2e} "
                     "(ReduceLROnPlateau aktif). Model mengalami plateau.")
    elif lrs and lrs[-1] == lrs[0]:
        recs.append("ℹ️ LR tidak berubah — model belum mencapai plateau.")

    # Cek PSNR
    psnrs = [p for p in history["psnr"] if p > 0]
    if psnrs:
        best_psnr = max(psnrs)
        final_psnr = psnrs[-1]
        recs.append(f"📊 PSNR terbaik: {best_psnr:.2f} dB | "
                     f"PSNR terakhir: {final_psnr:.2f} dB")
        if best_psnr < 20:
            recs.append("⚠️ PSNR < 20 dB — kualitas rekonstruksi masih rendah. "
                         "Pertimbangkan: model lebih besar, training lebih lama, "
                         "atau cek kualitas data.")
        elif best_psnr >= 30:
            recs.append("✅ PSNR ≥ 30 dB — kualitas rekonstruksi baik.")

    # Cek early stopping
    if summary["total_epochs_run"] < summary.get("epochs", 999):
        recs.append(f"ℹ️ Training berhenti via early stopping "
                     f"(epoch {summary['total_epochs_run']}).")

    # Rekomendasi checkpoint
    recs.append(f"📦 Best model: `best_model.pth` (epoch {summary['best_epoch']}). "
                 "Gunakan untuk evaluasi dan inference.")

    return recs
