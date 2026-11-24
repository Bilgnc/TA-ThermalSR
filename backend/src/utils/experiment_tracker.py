"""Experiment tracker: log metrik training ke Obsidian + tabel perbandingan otomatis.

Fitur:
    1. log_experiment — catat hasil eksperimen (training/eval/inference) ke Obsidian
    2. generate_comparison_table — bandingkan semua eksperimen dalam tabel
    3. ExperimentRegistry — registry eksperimen dengan metadata lengkap

Integrasi:
    - Membaca training_history.json dari results/checkpoints/
    - Membaca catatan di Obsidian/08_Experiments/
    - Output tabel Markdown ke Obsidian/08_Experiments/comparison_table.md
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


# --------------------------------------------------------------------------- #
#  Data class untuk eksperimen
# --------------------------------------------------------------------------- #

@dataclass
class ExperimentRecord:
    """Satu record eksperimen."""
    experiment_id: str
    timestamp: str
    type: str  # "training", "evaluation", "inference"
    config_name: str
    model_name: str
    best_epoch: int = 0
    best_val_loss: float = 0.0
    best_psnr: float = 0.0
    best_ssim: float = 0.0
    best_mae: float = 0.0
    total_epochs: int = 0
    duration_seconds: float = 0.0
    seed: int = 42
    notes: str = ""
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
#  Helper: lokasi Obsidian
# --------------------------------------------------------------------------- #

def _obsidian_dir() -> Path:
    r"""Path ke Obsidian/08_Experiments/.

    `backend/src/utils/experiment_tracker.py` → parents = [utils, src, backend,
    Anthel, TA]; vault proyek ada di parents[3]. Sebelumnya dipakai parents[4]
    sehingga note/registry ditulis ke `G:\TA\Obsidian` (di luar repo).
    """
    here = Path(__file__).resolve()
    project_root = here.parents[3]
    return project_root / "Obsidian" / "08_Experiments"


def _registry_path() -> Path:
    """Path ke file registry JSON."""
    return _obsidian_dir() / "experiment_registry.json"


# --------------------------------------------------------------------------- #
#  1. Log eksperimen
# --------------------------------------------------------------------------- #

def log_experiment(
    experiment_id: str,
    exp_type: str,
    config_name: str,
    model_name: str,
    best_epoch: int = 0,
    best_val_loss: float = 0.0,
    best_psnr: float = 0.0,
    best_ssim: float = 0.0,
    best_mae: float = 0.0,
    total_epochs: int = 0,
    duration_seconds: float = 0.0,
    seed: int = 42,
    notes: str = "",
    tags: Optional[List[str]] = None,
) -> str:
    """Catat eksperimen ke registry + buat note Obsidian.

    Args:
        experiment_id: ID unik (mis. "exp_001_v2").
        exp_type: Jenis ("training", "evaluation", "inference").
        config_name: Nama config (mis. "exp_001").
        model_name: Nama model (mis. "ResidualThermalSR").
        best_epoch: Epoch terbaik.
        best_val_loss: Val loss terbaik.
        best_psnr: PSNR terbaik (dB).
        best_ssim: SSIM terbaik.
        best_mae: MAE terbaik.
        total_epochs: Total epoch dijalankan.
        duration_seconds: Durasi training (detik).
        seed: Seed yang dipakai.
        notes: Catatan tambahan.
        tags: Tag untuk eksperimen.

    Returns:
        Path file note Obsidian.
    """
    obs_dir = _obsidian_dir()
    obs_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    record = ExperimentRecord(
        experiment_id=experiment_id,
        timestamp=timestamp,
        type=exp_type,
        config_name=config_name,
        model_name=model_name,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        best_psnr=best_psnr,
        best_ssim=best_ssim,
        best_mae=best_mae,
        total_epochs=total_epochs,
        duration_seconds=duration_seconds,
        seed=seed,
        notes=notes,
        tags=tags or [],
    )

    # --- Tulis note Obsidian ---
    note_path = obs_dir / f"Experiment_{experiment_id}_{timestamp}.md"
    lines = [
        "---",
        f"experiment_id: {experiment_id}",
        f"timestamp: {timestamp}",
        f"type: {exp_type}",
        f"config: {config_name}",
        f"model: {model_name}",
        f"best_psnr: {best_psnr:.2f}",
        f"best_ssim: {best_ssim:.4f}",
        "---",
        "",
        f"# Experiment {experiment_id}",
        "",
        f"> Dibuat: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Metrik",
        "",
        "| Metrik | Nilai |",
        "|---|---|",
        f"| Type | {exp_type} |",
        f"| Config | {config_name} |",
        f"| Model | {model_name} |",
        f"| Best epoch | {best_epoch} |",
        f"| Best val_loss | {best_val_loss:.6f} |",
        f"| Best PSNR | {best_psnr:.2f} dB |",
        f"| Best SSIM | {best_ssim:.4f} |",
        f"| Best MAE | {best_mae:.4f} |",
        f"| Total epochs | {total_epochs} |",
        f"| Duration | {duration_seconds:.1f}s ({duration_seconds/60:.1f}m) |",
        f"| Seed | {seed} |",
        "",
    ]

    if notes:
        lines += ["## Catatan", "", notes, ""]

    if tags:
        lines += ["## Tags", "", " ".join(f"#{t}" for t in tags), ""]

    lines += [
        "## Registry Entry",
        "",
        "```json",
        json.dumps(record.to_dict(), indent=2),
        "```",
        "",
        "⬅️ [[Status Dashboard]]",
        "",
    ]

    note_path.write_text("\n".join(lines), encoding="utf-8")

    # --- Update registry ---
    _update_registry(record)

    print(f"[experiment_tracker] Eksperimen {experiment_id} dicatat: {note_path}")
    return str(note_path)


def _update_registry(record: ExperimentRecord) -> None:
    """Update registry JSON dengan record baru."""
    reg_path = _registry_path()
    registry: List[Dict] = []

    if reg_path.exists():
        try:
            registry = json.loads(reg_path.read_text(encoding="utf-8"))
            if not isinstance(registry, list):
                registry = []
        except (json.JSONDecodeError, IOError):
            registry = []

    # Cek apakah ID sudah ada → update, bila tidak → tambah
    found = False
    for i, entry in enumerate(registry):
        if entry.get("experiment_id") == record.experiment_id:
            registry[i] = record.to_dict()
            found = True
            break

    if not found:
        registry.append(record.to_dict())

    reg_path.write_text(
        json.dumps(registry, indent=2),
        encoding="utf-8",
    )


# --------------------------------------------------------------------------- #
#  2. Generate comparison table
# --------------------------------------------------------------------------- #

def generate_comparison_table(
    output_path: Optional[str] = None,
    sort_by: str = "best_psnr",
    descending: bool = True,
) -> str:
    """Buat tabel perbandingan semua eksperimen dari registry.

    Args:
        output_path: Path output. Bila None, tulis ke Obsidian/08_Experiments/.
        sort_by: Field untuk sort ("best_psnr", "best_ssim", "best_val_loss").
        descending: Sort menurun (True) atau menaik (False).

    Returns:
        Path file tabel perbandingan.
    """
    reg_path = _registry_path()
    if not reg_path.exists():
        return "Tidak ada registry. Jalankan log_experiment() terlebih dahulu."

    registry = json.loads(reg_path.read_text(encoding="utf-8"))
    if not registry:
        return "Registry kosong."

    # Sort
    reverse = descending
    if sort_by == "best_psnr":
        registry.sort(key=lambda x: x.get("best_psnr", 0), reverse=reverse)
    elif sort_by == "best_ssim":
        registry.sort(key=lambda x: x.get("best_ssim", 0), reverse=reverse)
    elif sort_by == "best_val_loss":
        # Val loss: lower is better → reverse logic
        registry.sort(key=lambda x: x.get("best_val_loss", float("inf")),
                       reverse=not reverse)
    elif sort_by == "timestamp":
        registry.sort(key=lambda x: x.get("timestamp", ""), reverse=reverse)

    # Build table
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    lines = [
        "---",
        f"generated: {timestamp}",
        "type: comparison_table",
        "---",
        "",
        "# 📊 Tabel Perbandingan Eksperimen",
        "",
        f"> Diperbarui: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"> Total eksperimen: {len(registry)}",
        f"> Sort: {sort_by} ({'desc' if descending else 'asc'})",
        "",
        "| # | ID | Config | Model | Epoch | val_loss | PSNR (dB) | SSIM | MAE | Seed | Duration |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for i, exp in enumerate(registry, 1):
        lines.append(
            f"| {i} "
            f"| {exp.get('experiment_id', '-')} "
            f"| {exp.get('config_name', '-')} "
            f"| {exp.get('model_name', '-')} "
            f"| {exp.get('best_epoch', 0)} "
            f"| {exp.get('best_val_loss', 0):.6f} "
            f"| {exp.get('best_psnr', 0):.2f} "
            f"| {exp.get('best_ssim', 0):.4f} "
            f"| {exp.get('best_mae', 0):.4f} "
            f"| {exp.get('seed', 42)} "
            f"| {exp.get('duration_seconds', 0):.0f}s |"
        )

    # Highlight best
    if registry:
        best = registry[0]
        lines += [
            "",
            "## Best Experiment",
            "",
            f"- **ID**: {best.get('experiment_id', '-')}",
            f"- **PSNR**: {best.get('best_psnr', 0):.2f} dB",
            f"- **SSIM**: {best.get('best_ssim', 0):.4f}",
            f"- **val_loss**: {best.get('best_val_loss', 0):.6f}",
            f"- **Model**: {best.get('model_name', '-')}",
            f"- **Config**: {best.get('config_name', '-')}",
            "",
        ]

    lines += [
        "⬅️ [[Status Dashboard]]",
        "",
    ]

    # Output path
    if output_path is None:
        output_path = str(_obsidian_dir() / "comparison_table.md")

    Path(output_path).write_text("\n".join(lines), encoding="utf-8")
    print(f"[experiment_tracker] Tabel perbandingan tersimpan: {output_path}")
    return output_path


# --------------------------------------------------------------------------- #
#  3. Load dari training_history.json
# --------------------------------------------------------------------------- #

def log_experiment_from_history(
    history_path: str,
    experiment_id: str,
    config_name: str = "unknown",
    model_name: str = "unknown",
    seed: int = 42,
    notes: str = "",
) -> str:
    """Buat ExperimentRecord dari training_history.json.

    Args:
        history_path: Path ke training_history.json.
        experiment_id: ID eksperimen.
        config_name: Nama config.
        model_name: Nama model.
        seed: Seed yang dipakai.
        notes: Catatan tambahan.

    Returns:
        Path note Obsidian.
    """
    with open(history_path, "r") as f:
        history = json.load(f)

    # Cari best epoch (val_loss minimum)
    val_losses = history.get("val_loss", [])
    best_idx = 0
    if val_losses:
        best_idx = min(range(len(val_losses)), key=lambda i: val_losses[i])
        best_epoch = history["epoch"][best_idx]
        best_val_loss = val_losses[best_idx]
    else:
        best_epoch = 0
        best_val_loss = 0.0

    # Best PSNR
    psnrs = history.get("psnr", [0])
    best_psnr = max(psnrs) if psnrs else 0.0

    # PSNR/SSIM/MAE pada best epoch
    if val_losses and len(psnrs) > best_idx:
        best_psnr = psnrs[best_idx]
        ssims = history.get("ssim", [0])
        maes = history.get("mae", [0])
        best_ssim = ssims[best_idx] if len(ssims) > best_idx else 0.0
        best_mae = maes[best_idx] if len(maes) > best_idx else 0.0
    else:
        best_ssim = 0.0
        best_mae = 0.0

    total_epochs = len(history.get("epoch", []))

    return log_experiment(
        experiment_id=experiment_id,
        exp_type="training",
        config_name=config_name,
        model_name=model_name,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        best_psnr=best_psnr,
        best_ssim=best_ssim,
        best_mae=best_mae,
        total_epochs=total_epochs,
        duration_seconds=0.0,
        seed=seed,
        notes=notes,
    )


# --------------------------------------------------------------------------- #
#  4. List eksperimen
# --------------------------------------------------------------------------- #

def list_experiments() -> List[Dict[str, Any]]:
    """Baca registry dan kembalikan list semua eksperimen."""
    reg_path = _registry_path()
    if not reg_path.exists():
        return []
    try:
        return json.loads(reg_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, IOError):
        return []
