"""Catat setiap hasil preprocessing ke Obsidian untuk dokumentasi TA.

Modul ini menghasilkan catatan Markdown di vault Obsidian setiap kali
preprocessing dijalankan. Catatan berisi:

1. Statistik suhu lengkap (min/max/mean/std/median)
2. Parameter preprocessing (scale factor, rentang valid, dll)
3. Kualitas data (valid fraction, nodata fraction, fill fraction)
4. Rekomendasi untuk training (apakah data layak dipakai, perlu
   augmentasi, perlu mask tambahan, dll)

Catatan ditujukan untuk:
- Mendokumentasikan setiap eksperimen preprocessing
- Menjadi acuan saat menyusun Bab III (Metodologi) dan Bab IV (Hasil)
- Melacak kualitas data dari waktu ke waktu agar training selalu optimal
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


# ---------------------------------------------------------------------------
# Path vault Obsidian
# ---------------------------------------------------------------------------

def _project_root() -> Path:
    r"""Path root proyek (Anthel/).

    `backend/src/data/preprocessing_logger.py` → parents = [data, src, backend,
    Anthel, TA]; root proyek = parents[3]. parents[4] pernah dipakai dan membuat
    catatan praproses tertulis ke `G:\TA\Obsidian` (di luar repo).
    """
    return Path(__file__).resolve().parents[3]


def _obsidian_log_dir() -> Path:
    """Direktori catatan preprocessing di vault Obsidian."""
    return _project_root() / "Obsidian" / "08_Experiments"


def _ensure_log_dir() -> Path:
    d = _obsidian_log_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Klasifikasi kualitas data untuk rekomendasi training
# ---------------------------------------------------------------------------

def _classify_quality(valid_fraction: float, fill_fraction: float) -> str:
    """Klasifikasikan kualitas data berdasarkan valid fraction."""
    if valid_fraction >= 0.90:
        return "BAIK"
    if valid_fraction >= 0.70:
        return "LAYAK"
    if valid_fraction >= 0.50:
        return "MARJINAL"
    return "TIDAK_LAYAK"


def _recommendations(
    valid_fraction: float,
    fill_fraction: float,
    temp_min: float,
    temp_max: float,
    temp_mean: float,
    temp_std: float,
    source: str,
) -> list[str]:
    """Hasilkan rekomendasi training berdasarkan statistik data."""
    recs: list[str] = []
    quality = _classify_quality(valid_fraction, fill_fraction)

    # --- Kelayakan data ---
    if quality == "TIDAK_LAYAK":
        recs.append(
            "Data **tidak layak** untuk training. Hanya "
            f"{valid_fraction*100:.1f}% piksel valid. Cari scene lain "
            "atau perbaiki akuisisi."
        )
    elif quality == "MARJINAL":
        recs.append(
            f"Data **marjinal** ({valid_fraction*100:.1f}% valid). "
            "Bisa dipakai tetapi pertimbangkan augmentasi rotasi/flip "
            "untuk memperbanyak sampel."
        )
    elif quality == "LAYAK":
        recs.append(
            f"Data **layak** untuk training ({valid_fraction*100:.1f}% "
            "valid). Mask piksel fill sebelum masuk model."
        )
    else:
        recs.append(
            f"Data **baik** untuk training ({valid_fraction*100:.1f}% "
            "valid). Tidak perlu tindakan khusus."
        )

    # --- Fill/nodata ---
    if fill_fraction > 0.20:
        recs.append(
            f"Fill fraction tinggi ({fill_fraction*100:.1f}%). "
            "Pastikan loss function mengabaikan piksel fill (masked MSE)."
        )
    elif fill_fraction > 0.05:
        recs.append(
            f"Fill fraction moderat ({fill_fraction*100:.1f}%). "
            "Mask piksel fill sebelum masuk model."
        )

    # --- Rentang suhu ---
    if temp_min < -10 or temp_max > 60:
        recs.append(
            f"Rentang suhu tidak wajar ({temp_min:.1f}–{temp_max:.1f}°C). "
            "Kemungkinan ada nilai DN mentah yang belum dikonversi. "
            "Periksa SCALE_FACTOR dan ADD_OFFSET."
        )

    if temp_std < 1.0:
        recs.append(
            f"Std deviasi sangat rendah ({temp_std:.2f}°C). "
            "Data kurang variatif — model mungkin tidak belajar banyak. "
            "Pertimbangkan menambah scene dari tanggal/lokasi berbeda."
        )
    elif temp_std > 15.0:
        recs.append(
            f"Std deviasi tinggi ({temp_std:.2f}°C). "
            "Data variatif — bagus untuk training, tetapi pastikan "
            "normalisasi dilakukan dengan benar."
        )

    # --- Sumber data ---
    if source == "era5":
        recs.append(
            "Data ERA5 berperan sebagai **auxiliary input** (DEC-006). "
            "Pastikan dimensi dan CRS sudah di-resample agar cocok "
            "dengan Landsat sebelum digabung."
        )
    elif source == "landsat":
        recs.append(
            "Data Landsat ST_B10 sebagai **target HR**. Pastikan "
            "resolusi benar-benar 30 m (bukan 655 m). Bila piksel "
            "masih kasar, unduh ulang dari GEE dengan setting benar."
        )

    if not recs:
        recs.append("Tidak ada rekomendasi khusus. Data siap untuk training.")

    return recs


# ---------------------------------------------------------------------------
# Generator catatan Obsidian
# ---------------------------------------------------------------------------

def log_preprocessing_result(
    *,
    source: str,
    file_name: str,
    statistics: Dict[str, Any],
    parameters: Optional[Dict[str, Any]] = None,
    quality_flags: Optional[Dict[str, Any]] = None,
    notes: str = "",
) -> str:
    """Catat hasil preprocessing ke vault Obsidian.

    Args:
        source: "landsat" atau "era5".
        file_name: Nama berkas yang diproses.
        statistics: Statistik suhu (min, max, mean, std, median, valid_fraction).
        parameters: Parameter preprocessing (scale_factor, valid_range, dll).
        quality_flags: Flag kualitas (fill_fraction, nodata_pixels, dll).
        notes: Catatan tambahan bebas.

    Returns:
        Path ke berkas Markdown yang dibuat.
    """
    parameters = parameters or {}
    quality_flags = quality_flags or {}

    now = datetime.now()
    ts = now.strftime("%Y-%m-%d %H:%M:%S")
    ts_file = now.strftime("%Y%m%d_%H%M%S")

    # Ekstrak statistik
    temp_min = float(statistics.get("temperature_min_celsius",
                                    statistics.get("min", 0.0)))
    temp_max = float(statistics.get("temperature_max_celsius",
                                    statistics.get("max", 0.0)))
    temp_mean = float(statistics.get("temperature_mean_celsius",
                                     statistics.get("mean", 0.0)))
    temp_std = float(statistics.get("temperature_std_celsius",
                                    statistics.get("std", 0.0)))
    temp_median = float(statistics.get("temperature_median_celsius",
                                       statistics.get("median", 0.0)))
    valid_fraction = float(statistics.get("valid_fraction",
                                          statistics.get("valid_percentage",
                                                         0.0) / 100.0))
    if valid_fraction > 1.0:
        valid_fraction /= 100.0
    fill_fraction = float(quality_flags.get("fill_fraction",
                                            1.0 - valid_fraction))

    quality = _classify_quality(valid_fraction, fill_fraction)
    recs = _recommendations(
        valid_fraction, fill_fraction, temp_min, temp_max,
        temp_mean, temp_std, source,
    )

    # Nama berkas
    safe_name = file_name.replace(" ", "_").replace(".", "_")[:40]
    md_name = f"Preproc_{source}_{safe_name}_{ts_file}.md"
    md_path = _ensure_log_dir() / md_name

    # --- Isi Markdown ---
    lines = [
        "---",
        f"title: Preprocessing {source} - {file_name}",
        f"created: {ts}",
        "type: preprocessing_log",
        f"source: {source}",
        f"quality: {quality}",
        f"valid_fraction: {valid_fraction:.4f}",
        f"temp_mean: {temp_mean:.2f}",
        f"temp_std: {temp_std:.2f}",
        "tags: [preprocessing, log, {}]".format(source),
        "---",
        "",
        f"# Preprocessing — {source.upper()} — {file_name}",
        "",
        f"> **Dibuat:** {ts}  ",
        f"> **Sumber:** `{file_name}`  ",
        f"> **Kualitas:** **{quality}**  ",
        "",
        "## Statistik Suhu",
        "",
        "| Metrik | Nilai |",
        "|---|---|",
        f"| Minimum | {temp_min:.2f} °C |",
        f"| Maksimum | {temp_max:.2f} °C |",
        f"| Mean | {temp_mean:.2f} °C |",
        f"| Median | {temp_median:.2f} °C |",
        f"| Std Deviasi | {temp_std:.2f} °C |",
        f"| Rentang | {temp_max - temp_min:.2f} °C |",
        "",
        "## Kualitas Data",
        "",
        "| Metrik | Nilai |",
        "|---|---|",
        f"| Valid fraction | {valid_fraction*100:.2f}% |",
        f"| Fill fraction | {fill_fraction*100:.2f}% |",
        f"| Valid pixels | {int(statistics.get('valid_pixels', 0)):,} |",
        f"| Nodata pixels | {int(statistics.get('nodata_pixels', 0)):,} |",
        "",
        "## Parameter Preprocessing",
        "",
    ]

    if parameters:
        lines.append("| Parameter | Nilai |")
        lines.append("|---|---|")
        for k, v in parameters.items():
            lines.append(f"| {k} | {v} |")
    else:
        lines.append("(tidak ada parameter dicatat)")
    lines.append("")

    # --- Rekomendasi training ---
    lines.append("## Rekomendasi untuk Training")
    lines.append("")
    for i, rec in enumerate(recs, 1):
        lines.append(f"{i}. {rec}")
    lines.append("")

    # --- Quality flags mentah ---
    if quality_flags:
        lines.append("## Quality Flags (mentah)")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(quality_flags, indent=2, default=str))
        lines.append("```")
        lines.append("")

    # --- Catatan tambahan ---
    if notes:
        lines.append("## Catatan Tambahan")
        lines.append("")
        lines.append(notes)
        lines.append("")

    # --- Tautan ---
    lines.append("---")
    lines.append("Terkait: [[Results Log]] · [[Status Dashboard]] · "
                 "[[Landasan Kerja Sama Joint Supervision BL-ITB]] · "
                 "[[Audit Panduan TA dan Notebook Colab]]")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return str(md_path)


# ---------------------------------------------------------------------------
# Convenience: catat dari hasil EDA yang sudah ada
# ---------------------------------------------------------------------------

def log_from_eda_results(
    results: Dict[str, Any],
    source: str = "landsat",
    file_name: str = "",
) -> str:
    """Catat dari struktur hasil EDA yang sudah ada.

    Args:
        results: Dict hasil dari create_landsat_eda_outputs().
        source: "landsat" atau "era5".
        file_name: Nama berkas (opsional, diisi dari results bila kosong).

    Returns:
        Path ke berkas Markdown yang dibuat.
    """
    if results.get("status") != "SUCCESS":
        return ""

    stats = results.get("statistics", {})
    if not file_name:
        file_name = Path(results.get("metadata_path", "")).stem or "unknown"

    return log_preprocessing_result(
        source=source,
        file_name=file_name,
        statistics=stats,
        parameters={
            "scale_factor": results.get("config", {}).get("scale_factor", "?"),
            "status": results.get("config", {}).get("status", "?"),
        },
        quality_flags={
            "fill_fraction": 1.0 - float(stats.get("valid_percentage", 100)) / 100.0,
            "nodata_pixels": stats.get("nodata_pixels", 0),
        },
    )
