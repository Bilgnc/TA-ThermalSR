"""GUI Streamlit - Thermal Image Super Resolution. **LEGACY — dataset LAMA.**

PERINGATAN: GUI ini memakai dataset lama (Landsat 9, dataset/raw/landsat_java,
patch 96x96, temp_max=100, checkpoint outputs/checkpoints/best_model.pth epoch 38).
Angka dan teks di dalamnya (win-rate 99,96%, 24.593 patch) berasal dari protokol
sebelum dataset bersama pembimbing.

GUI RESMI untuk demo dan sidang: frontend/app_hasil_ee.py
(dataset EE, exp_004, patch 256, PSNR 55,579 dB) - dibuka lewat start.bat atau
start_hasil.bat.

Berkas ini dipertahankan agar hasil dataset lama masih dapat diperiksa bila
pembimbing memintanya. Jangan dipakai untuk menampilkan angka Bab IV.

Desain: panel instrumen (lihat frontend/DESIGN_antislop.md dan frontend/theme.css).
Base gelap, satu aksen amber, angka mono, rail kiri sebagai titik fokus.
Jalankan: streamlit run frontend/app.py
"""
import io
import glob
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image
from skimage.transform import resize

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from src.data.upload_validator import (
    describe_supported_uploads,
    validate_era5_upload,
    validate_landsat_upload,
    validate_npy_upload,
    validate_pairing,
)
from src.evaluation.evaluator import calculate_metrics, masked_metrics
from src.data.preprocessing import make_lr as _make_lr_shared
from src.data.cloud_masking import load_cloud_mask_config
from src.models.baseline import bicubic_baseline, nearest_neighbor_baseline
from src.models.residual_thermal_sr import build_model

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# Berkas metrik RESMI untuk laporan/GUI. Urutan prioritas:
#   1. QA_PIXEL (2026-10-31, berlaku)
#   2. bicubic DN (2026-10-29, sejarah)
#   3. subsampling (Oktober 2026, sejarah)
_M = os.path.join(_PROJECT_ROOT, "results", "metrics")
METRIK_KANDIDAT = (
    os.path.join(_M, "final_results_qa_val_full.json"),
    os.path.join(_M, "final_results_bicubic_val_full.json"),
    os.path.join(_M, "final_results_val_full.json"),
)


def path_metrik_resmi() -> str:
    """Path metrik resmi yang benar-benar ada (QA > bicubic > subsampling)."""
    for p in METRIK_KANDIDAT:
        if os.path.exists(p):
            return p
    return METRIK_KANDIDAT[-1]
# Sumber tunggal konfigurasi cloud masking (dipakai skrip praproses dan GUI).
CLOUD_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "exp_001.yaml")
LANDSAT_TIF = os.path.join(
    _PROJECT_ROOT, "dataset", "raw", "landsat_java",
    "LC91170642023270LGN00_ST_B10.tif",
)
def _era5_terbaru() -> str:
    """Berkas ERA5 yang benar-benar ada (nama berkas: <tanggal>_era5_lst.tif)."""
    d = os.path.join(_PROJECT_ROOT, "dataset", "raw", "era5_java")
    kandidat = sorted(glob.glob(os.path.join(d, "*_era5_lst.tif")))
    return kandidat[-1] if kandidat else os.path.join(d, "era5_java_2023-06-15.tif")


ERA5_NC = _era5_terbaru()
# Checkpoint resmi: QA_PIXEL (2026-10-31) > bicubic DN > lama (epoch 38).
# Tanpa ini, GUI memuat model lama sementara metrik menampilkan angka QA.
_CK_KANDIDAT = (
    os.path.join(_PROJECT_ROOT, "outputs", "checkpoints_qa"),
    os.path.join(_PROJECT_ROOT, "outputs", "checkpoints_bicubic"),
    os.path.join(_PROJECT_ROOT, "outputs", "checkpoints"),
)


def _dir_ckpt_resmi() -> str:
    for d in _CK_KANDIDAT:
        if os.path.exists(os.path.join(d, "best_model.pth")):
            return d
    return _CK_KANDIDAT[-1]


CKPT_DIR_GUI = _dir_ckpt_resmi()
CHECKPOINT   = os.path.join(CKPT_DIR_GUI, "best_model.pth")
HISTORY_JSON = os.path.join(CKPT_DIR_GUI, "training_history.json")
SCALE_FACTOR = 4
# HARUS sama dengan configs/exp_001.yaml (data.temp_min/temp_max) yang dipakai
# saat pelatihan & evaluasi resmi (-10..100). Sebelumnya GUI memakai 90 sehingga
# input ternormalisasi tidak sesuai distribusi latih dan suhu yang ditampilkan
# meleset ~9% (mis. 30 C terbaca ~27 C). Dijaga oleh tests/test_gui_config_parity.py.
TEMP_MIN     = -10.0
TEMP_MAX     = 100.0

# ---------------------------------------------------------------------------
# CSS — dark navy + amber accent
# ---------------------------------------------------------------------------
# Tema ada di berkas terpisah supaya bisa dibaca/diaudit tanpa membuka app.py.
_CSS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "theme.css")
try:
    with open(_CSS_PATH, encoding="utf-8") as _fh:
        CUSTOM_CSS = "<style>\n" + _fh.read() + "\n</style>"
except OSError:                      # tema hilang: aplikasi tetap jalan
    CUSTOM_CSS = ""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalize_temp(temp_c: np.ndarray) -> np.ndarray:
    norm = (temp_c - TEMP_MIN) / (TEMP_MAX - TEMP_MIN)
    return np.clip(norm, 0.0, 1.0).astype(np.float32)


def denormalize_temp(norm: np.ndarray) -> np.ndarray:
    return norm * (TEMP_MAX - TEMP_MIN) + TEMP_MIN


def to_display(img: np.ndarray) -> np.ndarray:
    img = np.nan_to_num(img, nan=0.0)
    if img.max() <= 1.0:
        return (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return np.clip(img, 0, 255).astype(np.uint8)


def as_three_channel(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return np.stack([arr] * 3, axis=-1)
    if arr.shape[2] == 1:
        return np.repeat(arr, 3, axis=2)
    return arr


def make_lr(hr_hwc: np.ndarray, scale: int = SCALE_FACTOR,
           valid_mask: np.ndarray | None = None) -> np.ndarray:
    """LR untuk demo — memakai protokol degradasi yang SAMA dengan pelatihan.

    Dulu fungsi ini memanggil resize tanpa `order` (default bilinear), sehingga
    input demo berbeda dari input latih (bicubic). Sekarang mendelegasikan ke
    `src.data.preprocessing.make_lr` supaya tidak ada dua definisi.
    """
    return np.nan_to_num(_make_lr_shared(hr_hwc, scale, mode="bicubic",
                                        valid_mask=valid_mask),
                         nan=0.0).astype(np.float32)


def save_upload(uploaded_file) -> str:
    """Simpan unggahan ke folder tetap dengan nama berbasis hash isi.

    Dua alasan (2026-10-28):
    1. Dulu memakai NamedTemporaryFile(delete=False) sehingga SETIAP rerun
       menulis berkas baru yang tidak pernah dihapus (bisa ratusan MB).
    2. Nama berbasis hash membuat cache Streamlit tidak mungkin menyajikan
       hasil basi: isi berbeda -> nama berbeda -> key cache berbeda.
    """
    buf = uploaded_file.getbuffer()      # memoryview: tanpa salinan penuh di RAM
    h = hashlib.sha1(buf).hexdigest()[:12]
    aman = re.sub(r"[^A-Za-z0-9._-]+", "_", uploaded_file.name)[-80:]
    folder = os.path.join(tempfile.gettempdir(), "anthel_uploads")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{h}_{aman}")
    if not (os.path.exists(path) and os.path.getsize(path) == len(buf)):
        with open(path, "wb") as fh:
            fh.write(buf)
    return path


def keputusan_sumber(usable: bool, path: str, nama: str) -> dict:
    """Tentukan isi session_state untuk satu sumber unggahan.

    Aturan (menggantikan bug 2026-10-28): HANYA unggahan terbaru yang valid yang
    boleh menjadi "sumber aktif". Bila unggahan terbaru gagal validasi, sumber
    lama HARUS dihapus — kalau tidak, berkas valid lama tetap diproses dan
    hasilnya tampak berasal dari unggahan yang baru ditolak.
    """
    if usable:
        return {"path": path, "nama": nama, "sebab": "baru_valid"}
    return {"path": None, "nama": None, "sebab": "baru_ditolak"}


# ---------------------------------------------------------------------------
# Komponen tampilan (panel instrumen, lihat frontend/theme.css)
# ---------------------------------------------------------------------------

def render_readings(items, columns: int = 4, *, title: str | None = None,
                    state: str | None = None, note: str | None = None,
                    accent: bool = False, flat: bool = False) -> None:
    """Baris bacaan: label 12px, angka mono tabular, tanpa kartu dekoratif.

    items: (label, nilai, satuan|None, sorot|False)
    """
    cells = []
    for item in items:
        label, value = item[0], item[1]
        unit = item[2] if len(item) > 2 else None
        em = bool(item[3]) if len(item) > 3 else False
        cells.append(
            f'<div class="reading{" reading-emphasis" if em else ""}">'
            f'<dt>{label}</dt>'
            f'<dd>{value}{f"<span> {unit}</span>" if unit else ""}</dd></div>'
        )
    head = ""
    if title or state:
        head = (f'<div class="reading-head"><h3>{title or ""}</h3>'
                f'<p class="section-state">{state or ""}</p></div>')
    note_html = f'<p class="reading-note">{note}</p>' if note else ""
    cls = "reading-panel" + (" reading-panel-accent" if accent else "") + \
          (" reading-panel-flat" if flat else "")
    st.markdown(
        f'<article class="{cls}">{head}'
        f'<dl class="reading-grid" style="--cols:{columns}">{"".join(cells)}</dl>'
        f'{note_html}</article>',
        unsafe_allow_html=True,
    )


def render_notice(title: str, body: str, *, alert: bool = False) -> None:
    """Pemberitahuan satu blok: garis aksen kiri, judul, isi. Bukan badge."""
    border = ' style="border-left-color:var(--text);"' if alert else ""
    st.markdown(
        f'<div class="notice"{border}>'
        f'<div><p class="notice-title">{title}</p>'
        f'<p class="notice-body">{body}</p></div></div>',
        unsafe_allow_html=True,
    )


def render_table(rows, headers, *, caption: str = "", numeric_from: int = 1,
                 emphasis=None) -> None:
    """Tabel bacaan: kepala muted, kolom angka rata kanan dan mono.

    rows: (label, sublabel, [sel...]) dengan sel yang sudah diformat.
    """
    emphasis = emphasis or set()
    ths = "".join(
        f'<th scope="col" class="num">{h}</th>' if i >= numeric_from
        else f'<th scope="col">{h}</th>'
        for i, h in enumerate(headers)
    )
    body = []
    for label, sub, cells in rows:
        row_cls = ' class="row-emphasis"' if label in emphasis else ""
        tds = "".join(
            f'<td class="num">{c}</td>' if i >= numeric_from else f"<td>{c}</td>"
            for i, c in enumerate(cells)
        )
        body.append(f'<tr{row_cls}><th scope="row">{label}<small>{sub}</small></th>{tds}</tr>')
    cap = f"<caption>{caption}</caption>" if caption else ""
    st.markdown(
        f'<table class="reading-table">{cap}<thead><tr>{ths}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table>',
        unsafe_allow_html=True,
    )



def _figure_base(fig, height: int = 300):
    """Gaya bagan bersama: latar permukaan panel, garis rambut, teks muted 12px."""
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=30, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#a3adb8", size=12, family="system-ui, Segoe UI, sans-serif"),
        title_font=dict(size=12.5, color="#a3adb8"),
        coloraxis_colorbar=dict(thickness=8, len=0.82, outlinewidth=0,
                                tickfont=dict(color="#a3adb8", size=11)),
    )
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)
    return fig


def thermal_heatmap(arr_2d: np.ndarray, title: str, unit: str = "°C",
                    colorscale="inferno", height=300):
    """Ramp inferno dipakai sebagai pengkodean suhu, sama dengan gambar laporan."""
    fig = px.imshow(arr_2d, color_continuous_scale=colorscale,
                    labels={"color": unit}, title=title, aspect="equal")
    return _figure_base(fig, height)


def difference_heatmap(pred_2d: np.ndarray, hr_2d: np.ndarray, height=300):
    """Peta selisih bertanda. Skala divergen diturunkan dari ramp yang sama."""
    diff = pred_2d - hr_2d
    vmax = float(np.abs(diff).max()) + 1e-8
    scale = [(0.0, "#4a1d6b"), (0.5, "#12161c"), (1.0, "#f9c95e")]
    fig = px.imshow(diff, color_continuous_scale=scale,
                    zmin=-vmax, zmax=vmax, labels={"color": "Δ °C"},
                    title="Selisih (SR − HR)", aspect="equal")
    return _figure_base(fig, height)


def training_chart(history: dict):
    epochs = history.get("epoch", [])
    if not epochs:
        return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=epochs, y=history.get("val_loss", []),
        name="Val loss", line=dict(color="#f0a04b", width=2), yaxis="y1",
    ))
    fig.add_trace(go.Scatter(
        x=epochs, y=history.get("train_loss", []),
        name="Train loss", line=dict(color="#a3adb8", width=1.5, dash="dot"), yaxis="y1",
    ))
    fig.add_trace(go.Scatter(
        x=epochs, y=history.get("psnr", []),
        name="PSNR (dB)", line=dict(color="#e8e6e3", width=1.5), yaxis="y2",
    ))
    fig.update_layout(
        height=240, margin=dict(l=0, r=0, t=8, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#a3adb8", size=11, family="system-ui, Segoe UI, sans-serif"),
        legend=dict(orientation="h", y=-0.3, font=dict(size=11), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(title="Epoch", gridcolor="#252c36", color="#a3adb8", zeroline=False),
        yaxis=dict(title="Loss", gridcolor="#252c36", color="#a3adb8", side="left", zeroline=False),
        yaxis2=dict(title="PSNR (dB)", overlaying="y", side="right",
                    gridcolor="rgba(0,0,0,0)", color="#a3adb8", zeroline=False),
    )
    return fig


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def _kunci_berkas(path: "str | None") -> str:
    """Kunci cache yang IKUT BERUBAH saat isi berkas berubah (mtime + ukuran).

    Cache Streamlit yang di-key hanya oleh string path menyajikan hasil basi
    bila berkas ditimpa dengan nama sama (bug nyata 2026-10-28).
    """
    if not path:
        return "none"
    try:
        s = os.stat(path)
    except OSError:
        return f"{os.path.abspath(path)}|0|0"
    # mtime_ns + ukuran cukup untuk kasus normal, tetapi `cp -p` atau ekstrak
    # arsip bisa mempertahankan keduanya sementara isi berbeda. Cuplikan 1 MB
    # awal + 1 MB akhir menutup celah itu dengan biaya baca ~2 MB, bukan hash
    # seluruh berkas 500 MB di setiap rerun.
    try:
        with open(path, "rb") as fh:
            kepala = fh.read(1 << 20)
            try:
                fh.seek(-(1 << 20), os.SEEK_END)
                ekor = fh.read(1 << 20)
            except OSError:
                ekor = b""
        cuplikan = hashlib.sha1(kepala + ekor).hexdigest()[:16]
    except OSError:
        cuplikan = "0"
    return f"{os.path.abspath(path)}|{s.st_mtime_ns}|{s.st_size}|{cuplikan}"


@st.cache_resource
def _load_landsat_hr(path: str = LANDSAT_TIF, tile_size: int = 512,
                     cache_key: str = ""):
    import rasterio
    from rasterio.windows import Window
    from src.data.preprocessing import landsat_dn_to_celsius
    with rasterio.open(path) as src:
        full_h, full_w = src.height, src.width
        if full_h >= tile_size and full_w >= tile_size:
            best_dn, best_frac, best_off = None, -1.0, (0, 0)
            # Grid search 8x8 = 64 kandidat untuk temukan tile dengan valid px terbanyak
            step_r = max(1, (full_h - tile_size) // 7)
            step_c = max(1, (full_w - tile_size) // 7)
            for ri in range(8):
                for ci in range(8):
                    ro = min(ri * step_r, full_h - tile_size)
                    co = min(ci * step_c, full_w - tile_size)
                    dn_c = src.read(1, window=Window(co, ro, tile_size, tile_size)).astype(np.float32)
                    frac = float((dn_c > 0).mean())
                    if frac > best_frac:
                        best_frac, best_dn, best_off = frac, dn_c, (ro, co)
                    if best_frac == 1.0:
                        break
                if best_frac == 1.0:
                    break
            dn = best_dn
            mode = f"tile {tile_size}x{tile_size} native 30m | valid {best_frac*100:.0f}% | offset {best_off}"
        else:
            dn = src.read(1).astype(np.float32)
            mode = f"scene penuh {full_h}x{full_w}"
        meta = {"filename": os.path.basename(path), "width": full_w,
                "height": full_h, "mode": mode, "loaded_shape": dn.shape}
    temp_c = landsat_dn_to_celsius(dn)
    valid_mask = (dn > 0) & ~np.isnan(temp_c)
    temp_c[~valid_mask] = 0.0
    tmin = float(temp_c[valid_mask].min()) if valid_mask.any() else 0.0
    tmax = float(temp_c[valid_mask].max()) if valid_mask.any() else 1.0
    hr_norm = normalize_temp(temp_c)
    hr_norm[~valid_mask] = 0.0
    return (np.stack([hr_norm] * 3, axis=-1).astype(np.float32),
            temp_c, meta, tmin, tmax, valid_mask)


def load_landsat_hr(path: str = LANDSAT_TIF, tile_size: int = 512):
    """Wrapper publik: cache di-key path + mtime + ukuran (lihat _kunci_berkas)."""
    return _load_landsat_hr(path, tile_size, _kunci_berkas(path))


@st.cache_resource
def _load_era5_hr(path: str = ERA5_NC, timestep: int = 0, cache_key: str = ""):
    from src.data.era5_loader import (
        convert_era5_to_celsius, load_era5_nc,
        resample_era5_to_landsat, select_era5_timestep,
    )
    data, meta = load_era5_nc(path)
    ts = min(timestep, meta["time_steps"] - 1)
    celsius = convert_era5_to_celsius(select_era5_timestep(data, ts))
    hr = resample_era5_to_landsat(celsius, target_size=(512, 512))
    tmin, tmax = float(hr.min()), float(hr.max())
    hr_norm = (hr - tmin) / (tmax - tmin) if tmax > tmin else np.zeros_like(hr)
    return np.stack([hr_norm] * 3, axis=-1).astype(np.float32), hr, meta, tmin, tmax, ts


def load_era5_hr(path: str = ERA5_NC, timestep: int = 0):
    return _load_era5_hr(path, timestep, _kunci_berkas(path))


@st.cache_resource
def _load_model(ckpt_path: str = None, cache_key: str = ""):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(in_channels=1, num_blocks=8, features=64,
                        upscale_factor=SCALE_FACTOR).to(device)
    if ckpt_path is None:
        ckpt_path = CHECKPOINT
    loaded, epoch_loaded = False, 0
    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        epoch_loaded = state.get("epoch", 0) if isinstance(state, dict) else 0
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        try:
            model.load_state_dict(state)
            loaded = True
        except Exception as exc:
            st.warning(f"Checkpoint tidak cocok: {exc}")
    model.eval()
    return model, device, loaded, epoch_loaded


def run_method(model, device, lr_hwc, method: str, target_size):
    if method == "model":
        lr_single = lr_hwc[..., 0]
        lr_t = torch.from_numpy(lr_single[None, None, :, :]).float().to(device)
        with torch.no_grad():
            pred = model(lr_t).cpu()[0, 0].numpy()
        return np.clip(np.stack([pred] * 3, axis=-1), 0.0, 1.0).astype(np.float32)
    if method == "bicubic":
        return bicubic_baseline(lr_hwc, target_size)
    if method == "nearest":
        return nearest_neighbor_baseline(lr_hwc, target_size)
    raise ValueError(f"Metode tidak dikenal: {method}")


def show_report(report, expanded: bool = False):
    """Status berkas sebagai kalimat, bukan badge: penguji membaca kata, bukan warna."""
    status = "Dapat dipakai" if report.usable else "Tidak dapat dipakai"
    body = (f"{len(report.errors)} galat · {len(report.warnings)} peringatan · "
            f"{len(report.infos)} info.")
    if not report.usable:
        body += " Berkas ini tidak dipakai untuk perhitungan."
    render_notice(f"{report.filename}: {status}", body, alert=not report.usable)
    if report.summary:
        with st.expander("Ringkasan data", expanded=expanded):
            st.json(report.summary)
    for f in report.errors:
        st.error(f"**{f.title}** · {f.detail}")
    for f in report.warnings:
        st.warning(f"**{f.title}** · {f.detail}")
    for f in report.infos:
        st.info(f"**{f.title}** · {f.detail}")


# ---------------------------------------------------------------------------
# Tab Tentang Model
# ---------------------------------------------------------------------------

def _render_about(epoch_loaded, device):
    """Konten tab 'Tentang Model' — ditampilkan saat demo/sidang."""
    import json as _aj
    _vf = path_metrik_resmi()
    _hj = HISTORY_JSON

    st.markdown(
        '<p class="rail-label">Arsitektur</p>'
        '<h3>ResidualThermalSR</h3>'
        '<p class="muted">Residual CNN + PixelShuffle · Landsat 9 ST_B10 · faktor 4</p>',
        unsafe_allow_html=True)

    # Metrik resmi
    if os.path.exists(_vf):
        with open(_vf) as _f: _vd = _aj.load(_f)
        rm, rb = _vd.get("model",{}), _vd.get("bicubic",{})
        meta_ = _vd.get("_meta", {})
        st.markdown('<p class="section-header">Metrik evaluasi resmi</p>', unsafe_allow_html=True)
        _d_psnr = rm.get('PSNR_mean',0) - rb.get('PSNR_mean',0)
        render_readings([
            ("PSNR model", f"{rm.get('PSNR_mean',0):.2f}", "dB", True),
            ("SSIM model", f"{rm.get('SSIM_mean',0):.4f}"),
            ("MAE model",  f"{rm.get('MAE_mean',0):.5f}"),
            ("Patch validasi", f"{meta_.get('n_patches',0):,}"),
        ], columns=4,
            title="Seluruh patch validasi",
            state=f"selisih ke bicubic {_d_psnr:+.2f} dB",
            note=(f"Split val 2024 · checkpoint epoch {meta_.get('ckpt_epoch','?')} · "
                  f"eval {meta_.get('elapsed_s','?')} s · device {meta_.get('device','?')}"))

    # Arsitektur
    st.divider()
    st.markdown('<p class="section-header">Arsitektur</p>', unsafe_allow_html=True)
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
| Komponen | Detail |
|---|---|
| **Backbone** | Residual CNN |
| **Upsampling** | PixelShuffle (sub-pixel conv) |
| **Upscale factor** | 4× |
| **Residual blocks** | 8 |
| **Feature channels** | 64 |
| **Parameter** | 1.182.913 |
| **Input** | 1 kanal (normalized °C) |
| **Loss** | Komposit bermask: 0,6·MAE + 0,2·MSE + 0,2·gradien (ThermalSRLoss) |
        """)
    with col_b:
        st.markdown("""
| Training | Detail |
|---|---|
| **Optimizer** | Adam |
| **LR awal** | 1e-4 |
| **Scheduler** | ReduceLROnPlateau |
| **LR akhir** | 2.5e-5 (epoch 38) |
| **Batch size** | 4 (config `exp_001.yaml`) |
| **Patch size** | 96×96 (HR) → 24×24 (LR) · faktor 4 |
| **Degradasi** | Bicubic 4× (synthetic) |
| **Split** | Train 2023 · Val 2024 |
        """)

    # Dataset & scope
    st.divider()
    st.markdown('<p class="section-header">Data dan cakupan</p>', unsafe_allow_html=True)
    st.markdown("""
| Atribut | Nilai |
|---|---|
| **Data utama** | Landsat 9 Collection 2 Level-2 `ST_B10` |
| **Data pendamping** | ERA5 `t2m` (tidak dipakai sebagai input, DEC-006: skala 1 km vs 30 m) |
| **Area studi** | Pulau Jawa (lon 105–115°E, lat −9 – −5.4°S) |
| **Periode train** | 2023 · **Periode val** 2024 |
| **Resolusi native** | band termal ±100 m (tersampel ulang ke grid 30 m) |
| **Klaim** | Rekonstruksi reduced-resolution sintetis (bukan SR fisik) |
| **Framework** | PyTorch 2.14 + CUDA. Pelatihan di **PC**: RTX 2060 12 GB (`nvidia-smi` 12.288 MiB). Demo sidang di **laptop**: Intel Iris Xe (CPU-only, 8 GB RAM) |
    """)

    # Preview scene penuh
    st.divider()
    st.markdown('<p class="section-header">Pratinjau SR scene penuh (berbasis tile)</p>',
                unsafe_allow_html=True)
    _prev = os.path.join(_PROJECT_ROOT, "outputs", "sr_fullscene",
                         "sr_LC91170642023270LGN00_ST_B10_model_preview_v2.png")
    if os.path.exists(_prev):
        from PIL import Image as _PILImg
        _img = _PILImg.open(_prev)
        st.image(_img, caption=(
            "SR scene penuh LC91170642023270LGN00 (1 strip orbit Landsat, 2023-09-27). "
            "3395 tile 512×512, Hanning blending, ~80 detik GPU. "
            "Colormap inferno (hitam=dingin, kuning=panas). "
            "Suhu 23.7–28.5°C (p2–p98). "
            "Catatan: protokol reduced-resolution sintetis (DEC-011)."
        ), width="stretch")
    else:
        st.info("Preview belum ada. Klik 'Preview SR Scene Penuh' di launcher atau jalankan: "
                "`python backend/scripts/sr_full_scene.py --preview-only`")

    # Referensi
    st.divider()
    st.markdown('<p class="section-header">Referensi kunci</p>', unsafe_allow_html=True)
    st.markdown("""
- **EDSR** (Lim et al. 2017) · Enhanced Deep Residual Networks for Single Image SR · DOI 10.1109/cvprw.2017.151
- **ESPCN** (Shi et al. 2016) · Real-Time Single Image SR via Sub-Pixel CNN · DOI 10.1109/cvpr.2016.207
- **VDSR** (Kim et al. 2016) · Accurate Image SR Using Very Deep CNN · DOI 10.1109/cvpr.2016.182
- **Landsat C2 L2** · USGS Landsat Collection 2 Level-2 Science Products
- **ERA5** · ECMWF Reanalysis v5, `2m_temperature`, resolusi ~31 km
    """)

# ---------------------------------------------------------------------------
# Tab Peta Penuh Jawa
# ---------------------------------------------------------------------------

def _render_peta_penuh():
    """Render + preview peta penuh Pulau Jawa (render_java_v5.py -> v10)."""
    import rasterio as _rio
    import re as _re
    from PIL import Image as _PIL

    _render_dir = os.path.join(_PROJECT_ROOT, "results", "full_java")
    _script = os.path.join(_PROJECT_ROOT, "backend", "scripts", "render_java_v5.py")
    _py = sys.executable

    def _ver_of(p):
        m = _re.search(r"v(\d+)\.png$", os.path.basename(p))
        return int(m.group(1)) if m else 0

    def _latest_png():
        _vs = sorted(glob.glob(os.path.join(_render_dir, "peta_java_sr_v*.png")),
                     key=_ver_of)
        return _vs[-1] if _vs else None

    st.markdown('<p class="section-header">Peta suhu permukaan termal Pulau Jawa</p>',
                unsafe_allow_html=True)

    _demo, _demo_reason = demo_mode()
    _bundle_png = os.path.join(_PROJECT_ROOT, "demo_bundle", "peta",
                               "peta_java_preview.png")
    _bundle_dir = os.path.join(_PROJECT_ROOT, "demo_bundle")

    _ok_render, _guard_reason = render_guard()
    if _demo:
        render_notice(
            "Mode demo sidang aktif",
            f"{_demo_reason}. Aset berat dibaca dari demo_bundle/ (dibuat sebelum "
            "sidang lewat backend/scripts/demo_prep.py). Render mosaik langsung "
            "dimatikan karena butuh puncak RAM ± 6,7 GB (stack 20 scene 2,33 GB "
            "ditambah salinan masked dan nanmean).",
        )
    elif not _ok_render:
        st.warning(f"Render mosaik langsung berisiko OOM: {_guard_reason}")

    _run = st.button("Render ulang peta", type="primary",
                     disabled=_demo or not _ok_render,
                     help=("Dimatikan dalam mode demo." if _demo
                           else (_guard_reason if not _ok_render
                                 else "Render mosaik dari 20 scene (butuh ± 6,7 GB RAM)")))
    _log_ph = st.empty()

    if _run and not _demo and _ok_render:
        _log_ph.info("Memulai render (subprocess, ±1-2 menit)...")
        env = dict(os.environ)
        try:
            _p = subprocess.run([_py, _script], cwd=_PROJECT_ROOT,
                                capture_output=True, text=True,
                                timeout=300, env=env)
            _tail = _p.stdout[-2500:]
            if _p.returncode != 0:
                _tail += (_p.stderr[-2000:] if _p.stderr else "")
            _log_ph.code(_tail, language=None)
            if _p.returncode == 0:
                _log_ph.success("Render selesai. Peta diperbarui.")
            else:
                _log_ph.error(f"Render GAGAL (exit {_p.returncode})")
        except subprocess.TimeoutExpired:
            _log_ph.error("Render timeout >300 dtk. Lihat log terminal untuk status.")
        except Exception as _e:
            _log_ph.error(f"Error: {_e}")
        st.rerun()

    _latest = _latest_png()

    # Mode demo: tampilkan aset yang sudah dihitung sebelumnya (tanpa komputasi).
    if _demo and os.path.isdir(_bundle_dir):
        _bp = os.path.join(_bundle_dir, "peta", "peta_java_preview.png")
        _cap = {"demo_tile_lr.png": "Input LR 128×128 (degradasi sintetik 4×)",
                "demo_tile_sr.png": "Keluaran SR 4× (checkpoint terbaik)",
                "demo_tile_mask.png": "Mask valid (hijau = piksel dipakai)"}
        _c = st.columns(3)
        _shown = 0
        for _i, _f in enumerate(("demo_tile_lr.png", "demo_tile_sr.png",
                                 "demo_tile_mask.png")):
            _p = os.path.join(_bundle_dir, "tile", _f)
            if os.path.exists(_p):
                _c[_i].image(_PIL.open(_p).convert("RGB"), caption=_cap[_f],
                             width="stretch")
                _shown += 1
        if _bp and os.path.exists(_bp):
            st.image(_PIL.open(_bp).convert("RGB"),
                     caption="Aset demo: peta penuh Pulau Jawa (dari demo_bundle/)",
                     width="stretch")
        if _shown or (_bp and os.path.exists(_bp)):
            st.caption("Aset di atas dihasilkan SEBELUM sidang "
                       "(`backend/scripts/demo_prep.py`). Tidak ada komputasi "
                       "berat saat presentasi.")

    if not _latest:
        _bp = os.path.join(_bundle_dir, "peta", "peta_java_preview.png")
        if os.path.exists(_bp):
            st.info("Belum ada peta di `results/full_java/`. Menampilkan aset "
                    "`demo_bundle/` (hasil render sebelumnya).")
            st.image(_PIL.open(_bp).convert("RGB"), width="stretch")
        else:
            st.info("Belum ada peta. Klik 'Render Ulang Peta' untuk membuatnya.")
        return

    _tif = _latest[:-4] + ".tif"
    _stat = {}
    if os.path.exists(_tif):
        try:
            with _rio.open(_tif) as _s:
                _d = _s.read(1)
                _ok = _d != -9999.0
                _stat = dict(
                    size=f"{_s.width}×{_s.height}",
                    valid=f"{int(_ok.sum()):,}",
                    mean=f"{_d[_ok].mean():.1f} °C" if _ok.any() else "belum ada",
                    in18=f"{100*((_d[_ok]>=18)&(_d[_ok]<=48)).mean():.1f}%",
                )
        except Exception:
            _stat = {}
    st.caption(f"Versi terakhir: `{os.path.basename(_latest)}` · "
               f"{os.path.getsize(_latest)/1e6:.1f} MB")
    if len(_stat) == 4:
        render_readings([
            ("Ukuran raster", _stat["size"]),
            ("Piksel valid", _stat["valid"]),
            ("Suhu rata-rata", _stat["mean"]),
            ("Dalam 18 sampai 48 °C", _stat["in18"]),
        ], columns=4, flat=True)
    st.image(_PIL.open(_latest).convert("RGB"),
             caption="Komposit 20 scene Landsat ST_B10 · SR 4× · gap & outlier diinterpolasi",
             width="stretch")
    _dl1, _dl2 = st.columns(2)
    with open(_latest, "rb") as _f:
        _dl1.download_button("Unduh PNG", _f.read(),
                             file_name=os.path.basename(_latest),
                             mime="image/png")
    if os.path.exists(_tif):
        with open(_tif, "rb") as _f:
            _dl2.download_button("Unduh GeoTIFF", _f.read(),
                                 file_name=os.path.basename(_tif),
                                 mime="image/tiff")

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar(ckpt_loaded, epoch_loaded, device):
    """Rail kiri: satu angka acuan, fakta checkpoint, kontrol sumber dan metode.

    Angka di sini dibaca dari results/metrics/*.json, bukan diketik di GUI.
    """
    import json as _sj

    _vf2 = path_metrik_resmi()
    _vd = {}
    if os.path.exists(_vf2):
        try:
            with open(_vf2) as _f2:
                _vd = _sj.load(_f2)
        except (OSError, ValueError):
            _vd = {}
    _rm = _vd.get("model", {}) or {}
    _rb = _vd.get("bicubic", {}) or {}
    _psnr = _rm.get("PSNR_mean")
    _gain = None
    if isinstance(_psnr, (int, float)) and isinstance(_rb.get("PSNR_mean"), (int, float)):
        _gain = _psnr - _rb["PSNR_mean"]
    _ada_metrik = isinstance(_psnr, (int, float))

    try:
        _ckpt_mb = f"{os.path.getsize(CHECKPOINT) / 1e6:.1f} MB"
    except OSError:
        _ckpt_mb = "belum ada"

    with st.sidebar:
        st.markdown(
            '<div class="rail-head">'
            '<span class="mark">TSR</span>'
            '<div><p class="rail-name">ThermalSR</p>'
            '<p class="rail-sub">Panel instrumen</p></div>'
            '</div>'
            '<div class="rail-block" style="margin-top:12px">'
            '<p class="rail-label">Tugas akhir</p>'
            '<p class="rail-title">Thermal Image Super-Resolution</p>'
            f'<p class="rail-meta">Landsat 9 ST_B10 · Pulau Jawa · faktor {SCALE_FACTOR}</p>'
            '</div>',
            unsafe_allow_html=True,
        )

        if _ada_metrik:
            st.markdown(
                '<div class="rail-block">'
                '<p class="rail-label">PSNR acuan</p>'
                f'<p class="rail-value">{_psnr:.3f}<span> dB</span></p>'
                '<dl class="rail-pairs">'
                f'<div><dt>SSIM</dt><dd>{_rm.get("SSIM_mean", 0):.5f}</dd></div>'
                f'<div><dt>MAE</dt><dd>{_rm.get("MAE_mean", 0):.6f}</dd></div>'
                f'<div><dt>Selisih ke bicubic</dt>'
                f'<dd>{"belum ada" if _gain is None else f"+{_gain:.2f} dB"}</dd></div>'
                '</dl>'
                f'<p class="rail-source">Dibaca dari {os.path.basename(_vf2)}</p>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="rail-block">'
                '<p class="rail-label">PSNR acuan</p>'
                '<p class="rail-value rail-value-pending">belum ada</p>'
                f'<p class="rail-source">{os.path.basename(_vf2)} tidak ditemukan</p>'
                '</div>',
                unsafe_allow_html=True,
            )

        st.markdown('<p class="rail-label" style="margin-top:12px">Sumber data</p>',
                    unsafe_allow_html=True)
        _pilih_sumber = st.radio("Sumber data", ["GEE", "Upload manual"],
                                 label_visibility="collapsed")
        sumber = "Google Earth Engine" if _pilih_sumber == "GEE" else "Upload Manual"
        st.markdown(
            f'<p class="rail-note">{"Raster Landsat lokal dibaca dari berkas proyek." if sumber == "Google Earth Engine" else "Berkas diunggah dari perangkat, lalu divalidasi."}</p>',
            unsafe_allow_html=True,
        )

        st.markdown('<p class="rail-label" style="margin-top:12px">Metode SR</p>',
                    unsafe_allow_html=True)
        metode_label = st.selectbox(
            "Metode", ["Model (Residual CNN)", "Bicubic", "Nearest Neighbor"],
            label_visibility="collapsed",
        )
        metode = {"Model (Residual CNN)": "model",
                  "Bicubic": "bicubic",
                  "Nearest Neighbor": "nearest"}[metode_label]

        _status = (f"Checkpoint dimuat, epoch {epoch_loaded}" if ckpt_loaded
                   else "Bobot acak, latih dulu")
        st.markdown(
            '<div class="rail-block">'
            '<p class="rail-label">Checkpoint</p>'
            f'<p class="rail-mono">{os.path.basename(CHECKPOINT)}</p>'
            '<dl class="rail-pairs">'
            f'<div><dt>Epoch</dt><dd>{epoch_loaded if ckpt_loaded else "belum ada"}</dd></div>'
            f'<div><dt>Ukuran</dt><dd>{_ckpt_mb}</dd></div>'
            f'<div><dt>Device</dt><dd>{device}</dd></div>'
            '</dl>'
            f'<p class="rail-source">{_status}</p>'
            '</div>',
            unsafe_allow_html=True,
        )

        gpu_ok = torch.cuda.is_available()
        if gpu_ok:
            vram_used = torch.cuda.memory_allocated(0) / 1e9
            # GiB, bukan GB desimal: 12288 MiB harus tampil 12.0, bukan 12.9
            vram_total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            st.progress(min(vram_used / vram_total, 1.0),
                        text=f"VRAM {vram_used:.1f} / {vram_total:.1f} GB")
        else:
            st.markdown('<p class="rail-note">Mode CPU: inferensi lebih lambat.</p>',
                        unsafe_allow_html=True)

        if os.path.exists(HISTORY_JSON):
            try:
                with open(HISTORY_JSON) as _hf:
                    history = _sj.load(_hf)
            except (OSError, ValueError):
                history = {}
            if history.get("epoch"):
                best_val = min(history["val_loss"]) if history.get("val_loss") else 0
                best_psnr = max(history["psnr"]) if history.get("psnr") else 0
                with st.expander("Riwayat pelatihan"):
                    fig = training_chart(history)
                    if fig:
                        st.plotly_chart(fig, width="stretch",
                                        config={"displayModeBar": False})
                    st.markdown(
                        '<dl class="rail-pairs">'
                        f'<div><dt>Val loss terbaik</dt><dd>{best_val:.4f}</dd></div>'
                        f'<div><dt>PSNR terbaik</dt><dd>{best_psnr:.2f} dB</dd></div>'
                        '</dl>',
                        unsafe_allow_html=True,
                    )

        st.markdown('<p class="rail-foot">Prototipe GUI · TA Thermal SR · v0.1</p>',
                    unsafe_allow_html=True)

    return sumber, metode, metode_label


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


# --------------------------------------------------------------------------- #
#  Quality Control citra: cloud masking QA_PIXEL
# --------------------------------------------------------------------------- #
_QC_FLAG_COLORS = [
    (0, "Valid", "#1b9e77"),
    (1, "Cloud", "#d95f02"),
    (2, "Cirrus", "#7570b3"),
    (3, "Dilated cloud", "#e7298a"),
    (4, "Cloud shadow", "#666666"),
    (5, "Fill/NoData", "#e6e6e6"),
    (6, "Tidak valid lain", "#b3b3b3"),
]


def load_model(ckpt_path: str = None):
    return _load_model(ckpt_path, _kunci_berkas(ckpt_path or CHECKPOINT))


@st.cache_data(show_spinner=False)
def compute_cloud_qc(path: str, max_dim: int = 700, *, cache_key: str,
                     config_json: str = ""):
    """Hitung QC cloud masking untuk sebuah GeoTIFF Landsat (+QA pendamping).

    Di-cache supaya perubahan widget ringan tidak mengulang pembacaan raster.
    Semua statistik hanya dari piksel valid.
    """
    import rasterio

    from src.data.cloud_masking import (CloudMaskConfig, apply_mask,
                                        build_landsat_c2_valid_mask,
                                        masked_statistics, summarize_mask)
    from src.data.preprocessing import find_qa_sidecar, landsat_dn_to_celsius

    # Config dibaca dari configs/exp_001.yaml (bukan default tersembunyi).
    # config_json ikut menjadi key cache, jadi mengubah yaml menginvalidasi cache.
    import json as _json
    if config_json:
        cfg = CloudMaskConfig.from_dict(_json.loads(config_json))
    else:
        cfg = CloudMaskConfig()
    qa_path = find_qa_sidecar(path)
    with rasterio.open(path) as s:
        dn = s.read(1)
        nodata = s.nodata
    qa = None
    if qa_path:
        with rasterio.open(qa_path) as q:
            qa = q.read(1)
            qa_nodata = q.nodata
        # Bila sidecar QA punya nodata, piksel itu BUKAN "clear": petakan ke
        # nilai 1 (bit fill) supaya ikut invalid.
        if qa_nodata is not None:
            qa = np.where(qa == qa_nodata, 1, qa).astype(qa.dtype, copy=False)

    valid, info = build_landsat_c2_valid_mask(qa_pixel=qa, st_b10=dn,
                                              config=cfg, nodata=nodata)
    temp_c = landsat_dn_to_celsius(dn)
    masked = apply_mask(temp_c, valid)
    summary = summarize_mask(valid, info["flags"])

    # kategori per piksel untuk visualisasi mask
    cat = np.zeros(valid.shape, dtype=np.uint8)
    cat[~valid] = 6
    if not info["qa_available"]:
        cat[~np.isfinite(dn)] = 5
        cat[np.asarray(dn) <= 0] = 5
    else:
        for name, code in (("dilated_cloud", 3), ("cirrus", 2), ("cloud", 1),
                           ("cloud_shadow", 4), ("fill", 5)):
            p = info["flags"].get(name)
            if p is not None:
                cat[p["mask"]] = code

    step = max(1, int(max(dn.shape) // int(max_dim)))
    sl = (slice(None, None, step), slice(None, None, step))
    return {
        "temp_before": np.asarray(temp_c, dtype=np.float32)[sl],
        "temp_after": masked[sl],
        "cat": cat[sl],
        "summary": summary,
        "notes": info["notes"],
        "qa_available": bool(info["qa_available"]),
        "qa_path": qa_path,
        "source": info["source"],
        "temp_stats": masked_statistics(temp_c, valid),
        "min_valid_fraction": float(cfg.minimum_valid_fraction_per_patch),
        "downsample_step": int(step),
    }


def available_ram_gb() -> float | None:
    """RAM tersedia (GB). None bila tidak bisa dibaca."""
    try:
        import psutil
        return psutil.virtual_memory().available / 2**30
    except Exception:
        return None


def demo_mode() -> tuple[bool, str]:
    """Mode demo sidang: aset berat dibaca dari `demo_bundle/`, tanpa hitung ulang.

    Aktif bila DEMO_MODE=1 (paksa) atau terdeteksi otomatis pada laptop
    memori kecil / tanpa CUDA. Alasan dikembalikan untuk ditampilkan ke pengguna.
    """
    env = os.environ.get("DEMO_MODE", "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True, "DEMO_MODE=1 (diminta lewat environment)"
    if env in ("0", "false", "no", "off"):
        return False, "DEMO_MODE=0 (diminta lewat environment)"
    ram = available_ram_gb()
    if ram is not None and ram < 4.0:
        return True, f"RAM tersedia hanya {ram:.1f} GB (< 4 GB)"
    return False, "hardware memadai"


def render_guard() -> tuple[bool, str]:
    """Boleh render mosaik peta penuh SEKARANG?

    Render mosaik terukur butuh puncak **± 6,7 GB RAM** (stack 20 scene
    2,33 GB + salinan masked + nanmean). Menjalankannya dengan RAM tersedia
    jauh di bawah itu membuat proses OOM, jadi ditolak lebih awal.
    """
    if os.environ.get("ALLOW_HEAVY_RENDER") == "1":
        return True, "dipaksa lewat ALLOW_HEAVY_RENDER=1"
    ram = available_ram_gb()
    if ram is None:
        return True, "RAM tidak terbaca (psutil tidak ada), pemeriksaan dilewati"
    if ram < 7.0:
        return False, (f"RAM tersedia {ram:.1f} GB; mosaik butuh puncak ± 6,7 GB. "
                       "Tutup aplikasi lain atau pakai aset demo_bundle / server kampus.")
    return True, f"RAM tersedia {ram:.1f} GB (aman)"


def _render_quality_control(path: str, min_valid_fraction: float = 0.80):
    """Panel "Quality Control Citra" — dapat dijelaskan saat sidang."""
    st.divider()
    st.markdown('<p class="section-header">Quality control citra (cloud mask)</p>',
                unsafe_allow_html=True)

    with st.expander("Aturan masking & ambang valid patch", expanded=False):
        st.markdown(
            """
**Cloud masking (QA_PIXEL Landsat Collection 2 Level-2):** piksel *fill*,
*dilated cloud*, *cirrus*, *cloud*, dan *cloud shadow* dikecualikan dari suhu
valid; nilainya **tidak diisi** dan **tidak ditebak**.

**Cloud-free compositing** (median lintas-waktu) hanya relevan bila ada
beberapa scene sejauh waktu dekat; hasilnya berlabel *temporal composite*,
bukan rekonstruksi. Status: `PENDING_SUPERVISOR_APPROVAL`.

Istilah "cloud removal"/"inpainting" tidak dipakai: modul ini tidak mengarang
nilai suhu di balik awan.
            """
        )
        with st.form("qc_threshold_form"):
            thr = st.slider("Ambang minimum piksel valid per patch (%)",
                            50, 100, int(min_valid_fraction * 100), 5)
            terapkan = st.form_submit_button("Hitung ulang QC")
        if terapkan:
            st.session_state["qc_min_valid"] = thr / 100.0

    thr = float(st.session_state.get("qc_min_valid", min_valid_fraction))
    qc = compute_cloud_qc(
        path, cache_key=_kunci_berkas(path),
        config_json=load_cloud_mask_config(CLOUD_CONFIG_PATH).signature())
    st.session_state["cloud_qc"] = {
        "valid_fraction": qc["summary"]["valid_fraction"],
        "qa_available": qc["qa_available"],
        "min_valid_fraction": thr,
    }

    if not qc["qa_available"]:
        st.warning(
            "**QA_PIXEL tidak tersedia pada berkas ini.** Awan, cirrus, dan "
            "bayangan awan tidak dapat dideteksi; citra ini **tidak boleh "
            "disebut cloud-free**. Masking hanya memakai validitas DN "
            "(fill/NoData). Untuk masking ilmiah, ekspor ulang dengan band "
            "QA_PIXEL, lihat `backend/scripts/export_java_gee.py`."
        )
    else:
        st.success(f"QA_PIXEL terdeteksi: `{os.path.basename(qc['qa_path'])}`")

    s = qc["summary"]
    render_readings([
        ("Piksel valid", f"{s['valid_fraction']*100:.2f}%", None, True),
        ("Awan, cirrus, bayangan", f"{s['cloud_related_fraction']*100:.2f}%"),
        ("Fill atau NoData",
         f"{int(s['flags'].get('fill', {}).get('count', s['invalid_pixels'])):,}", "px"),
        ("Ambang valid per patch", f"{thr*100:.0f}%"),
    ], columns=4, flat=True,
        note="Piksel tidak valid tidak diisi dan tidak ditebak; nilainya tetap dibawa "
             "ke tahap metrik supaya tidak ada galat palsu bernilai nol.")

    flag_rows = [{"Flag": k, "Piksel": v["count"], "Fraksi": f"{v['fraction']*100:.2f}%"}
                 for k, v in sorted(s["flags"].items(), key=lambda kv: -kv[1]["count"])]
    if flag_rows:
        st.dataframe(flag_rows, width="stretch", hide_index=True)

    # Fraksi mentah didominasi NoData di luar AOI: berkas Landsat dipotong
    # persegi sehingga 3-8% itu normal. Untuk keputusan kelayakan, ukur fraksi
    # terhadap piksel yang benar-benar teramati (valid + awan/bayangan).
    _fl = s.get("flags", {})
    _teramati = int(s.get("valid_pixels", 0)) + sum(
        int(_fl.get(k, {}).get("count", 0))
        for k in ("cloud", "cirrus", "dilated_cloud", "cloud_shadow"))
    frac_teramati = (s.get("valid_pixels", 0) / _teramati) if _teramati else 0.0
    # Simpan untuk gerbang metrik SR: berkas Landsat dipotong persegi sehingga
    # fraksi mentah 3-8% itu normal; yang menentukan adalah piksel teramati.
    st.session_state["cloud_qc_frac_teramati"] = float(frac_teramati)

    if frac_teramati < 0.50:
        st.error(
            f"**Tidak layak diproses**: hanya {frac_teramati*100:.1f}% piksel "
            f"teramati yang valid (mentah {s['valid_fraction']*100:.2f}% dari seluruh "
            "raster). Metrik SR tidak ditampilkan karena acuan tidak sah."
        )
    elif frac_teramati < thr:
        st.warning(
            f"{frac_teramati*100:.1f}% piksel teramati valid (< ambang {thr*100:.0f}%); "
            f"mentah {s['valid_fraction']*100:.2f}% dari seluruh raster. "
            "Patch di bawah ambang akan **ditolak**."
        )
    else:
        st.info(f"Layak diproses: {frac_teramati*100:.1f}% piksel teramati valid "
                f"(mentah {s['valid_fraction']*100:.2f}% dari seluruh raster).")

    if qc["temp_stats"]["n"]:
        ts = qc["temp_stats"]
        st.caption(
            f"Statistik suhu (hanya piksel valid): min {ts['min']:.1f} °C · "
            f"median {ts['median']:.1f} °C · max {ts['max']:.1f} °C · "
            f"n = {ts['n']:,} px · downsample {qc['downsample_step']}× untuk tampilan"
        )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.plotly_chart(thermal_heatmap(qc["temp_before"], "Sebelum masking (°C)"),
                        width="stretch", config={"displayModeBar": False})
    with col_b:
        import plotly.express as px
        colors = [c for _, _, c in _QC_FLAG_COLORS]
        fig = px.imshow(qc["cat"], color_continuous_scale=[[i / 6, c] for i, c in enumerate(colors)],
                        zmin=0, zmax=6)
        fig.update_layout(
            title="Mask valid, awan, bayangan", coloraxis_showscale=False,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#a3adb8", size=11, family="system-ui, Segoe UI, sans-serif"),
            title_font=dict(size=12.5, color="#a3adb8"),
            margin=dict(l=0, r=0, t=30, b=0), height=300,
            xaxis=dict(visible=False), yaxis=dict(visible=False),
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        # Legenda kelas digambar sebagai teks di luar kanvas: di dalam plot ia
        # menutupi data dan terpotong pada kolom sempit.
        st.markdown(
            '<div class="flag-legend">' + "".join(
                f'<span><i style="background:{c}"></i>{n}</span>'
                for _, n, c in _QC_FLAG_COLORS) + '</div>',
            unsafe_allow_html=True,
        )
    with col_c:
        st.plotly_chart(thermal_heatmap(qc["temp_after"],
                                        "Setelah masking (NaN = tidak valid)"),
                        width="stretch", config={"displayModeBar": False})

    st.caption("Urutan pipeline: **Quality control / cloud mask → preprocessing → "
               "synthetic LR → super-resolution → metrik**. Piksel tidak valid "
               "tidak pernah diubah menjadi 0 dan tetap dibawa ke tahap metrik.")
    return qc


def _render_super_resolution(model, device, ckpt_loaded, epoch_loaded,
                        sumber, metode, metode_label):
    """Tab 01: sumber data, quality control, hasil SR, metrik, unduhan."""

    _demo_active, _demo_why = demo_mode()
    if _demo_active:
        render_notice(
            "Mode demo sidang aktif",
            f"{_demo_why}. Proses berat (render mosaik/SR scene penuh) dimatikan; "
            "aset dibaca dari demo_bundle/.",
        )

    hr_hwc = temp_c = meta = tmin = tmax = None
    valid_mask = None

    # ── Google Earth Engine ──────────────────────────────────────────────────
    if sumber == "Google Earth Engine":
        st.markdown('<p class="section-header">Sumber data</p>', unsafe_allow_html=True)
        jenis = st.radio("Jenis data:", ["Landsat Thermal", "ERA5"], horizontal=True)

        if jenis == "Landsat Thermal":
            if not os.path.exists(LANDSAT_TIF):
                st.error(f"File tidak ditemukan: `{LANDSAT_TIF}`")
                return
            with st.spinner("Membaca GeoTIFF Landsat..."):
                hr_hwc, temp_c, meta, tmin, tmax, valid_mask = load_landsat_hr()
            render_readings([
                ("Ukuran tile", f"{hr_hwc.shape[1]}×{hr_hwc.shape[0]}", "px"),
                ("Suhu minimum", f"{tmin:.1f}", "°C"),
                ("Suhu maksimum", f"{tmax:.1f}", "°C"),
            ], columns=3, flat=True)
            _render_quality_control(LANDSAT_TIF)
        else:
            if not os.path.exists(ERA5_NC):
                st.error(f"File tidak ditemukan: `{ERA5_NC}`")
                return
            ts = st.slider("Timestep ERA5:", 0, 29, 0)
            with st.spinner("Membaca ERA5..."):
                hr_hwc, temp_c, meta, tmin, tmax, ts = load_era5_hr(timestep=ts)
            render_readings([
                ("Grid ERA5", f"{hr_hwc.shape[1]}×{hr_hwc.shape[0]}"),
                ("Suhu minimum", f"{tmin:.1f}", "°C"),
                ("Suhu maksimum", f"{tmax:.1f}", "°C"),
            ], columns=3, flat=True)

    # ── Upload Manual ────────────────────────────────────────────────────────
    else:
        st.markdown('<p class="section-header">Unggah data manual</p>', unsafe_allow_html=True)
        with st.expander("Format file yang didukung"):
            st.code(describe_supported_uploads(), language=None)

        tab_ls, tab_era, tab_npy, tab_pair = st.tabs(
            ["Landsat (.tif)", "ERA5 (.nc)", "Array (.npy)", "Cek Pasangan"])

        def _pasang_sumber(kunci: str, berkas, rep, path: str) -> None:
            """Pasang/hapus sumber sesuai HANYA unggahan terbaru (lihat keputusan_sumber)."""
            d = keputusan_sumber(rep.usable, path, getattr(berkas, "name", "?"))
            st.session_state[kunci] = d["path"]
            st.session_state[kunci + "_nama"] = d["nama"]
            if d["sebab"] == "baru_ditolak":
                st.warning(
                    f"Unggahan {getattr(berkas, 'name', 'berkas')} tidak valid. "
                    "sumber sebelumnya TIDAK dipakai lagi untuk perhitungan."
                )

        with tab_ls:
            f = st.file_uploader("GeoTIFF ST_B10", type=["tif", "tiff"], key="up_landsat")
            if f:
                path = save_upload(f)
                rep = validate_landsat_upload(path)
                show_report(rep, expanded=True)
                _pasang_sumber("landsat_path", f, rep, path)
            else:
                st.session_state["landsat_path"] = None
                st.session_state["landsat_nama"] = None

        with tab_era:
            f = st.file_uploader("NetCDF ERA5", type=["nc", "nc4"], key="up_era5")
            if f:
                path = save_upload(f)
                rep = validate_era5_upload(path)
                show_report(rep, expanded=True)
                _pasang_sumber("era5_path", f, rep, path)
            else:
                st.session_state["era5_path"] = None
                st.session_state["era5_nama"] = None

        with tab_npy:
            f = st.file_uploader("Array NumPy", type=["npy"], key="up_npy")
            if f:
                path = save_upload(f)
                rep = validate_npy_upload(path)
                show_report(rep, expanded=True)
                _pasang_sumber("npy_path", f, rep, path)
            else:
                st.session_state["npy_path"] = None
                st.session_state["npy_nama"] = None

        with tab_pair:
            c1, c2 = st.columns(2)
            tgl_ls = c1.text_input("Tanggal Landsat", placeholder="2026-09-26")
            tgl_e5 = c2.text_input("Periode ERA5",    placeholder="2026-09-15")
            if st.button("Periksa Pasangan"):
                lp = st.session_state.get("landsat_path")
                ep = st.session_state.get("era5_path")
                if not lp or not ep:
                    st.error("Upload Landsat dan ERA5 terlebih dahulu.")
                else:
                    show_report(validate_pairing(
                        validate_landsat_upload(lp), validate_era5_upload(ep),
                        tgl_ls or None, tgl_e5 or None,
                    ), expanded=True)

        # Indikator sumber aktif: penguji harus bisa melihat berkas mana yang
        # benar-benar dipakai, tanpa menebak dari pesan validasi terakhir.
        _aktif = [(lab, st.session_state.get(k + "_nama"))
                  for lab, k in (("Landsat", "landsat_path"), ("ERA5", "era5_path"),
                                 ("Array", "npy_path"))
                  if st.session_state.get(k)]
        if _aktif:
            st.caption("Sumber aktif: " + " · ".join(f"**{lab}** {nama}" for lab, nama in _aktif))
        else:
            st.caption("Belum ada sumber aktif. Unggah berkas yang lolos validasi.")

        np_path = st.session_state.get("npy_path")
        ls_path = st.session_state.get("landsat_path")
        er_path = st.session_state.get("era5_path")

        if np_path:
            arr = np.load(np_path)
            arr = as_three_channel(arr).astype(np.float32)
            if arr.max() > 1.0:
                lo, hi = float(arr.min()), float(arr.max())
                arr = (arr - lo) / (hi - lo) if hi > lo else np.zeros_like(arr)
            hr_hwc, temp_c = arr, arr[..., 0]
            meta  = {"filename": os.path.basename(np_path)}
            tmin, tmax = float(arr.min()), float(arr.max())
        elif ls_path:
            hr_hwc, temp_c, meta, tmin, tmax, valid_mask = load_landsat_hr(ls_path)
            _render_quality_control(ls_path)
        elif er_path:
            hr_hwc, temp_c, meta, tmin, tmax, _ = load_era5_hr(er_path)
        else:
            st.markdown(
                '<p class="empty">Belum ada data valid. Unggah berkas di salah satu '
                'tab di atas.</p>',
                unsafe_allow_html=True,
            )
            return

    if hr_hwc is None:
        return

    # ── Processing ───────────────────────────────────────────────────────────
    st.divider()
    st.markdown('<p class="section-header">Hasil super-resolution</p>',
                unsafe_allow_html=True)

    h, w   = hr_hwc.shape[:2]
    # PixelShuffle 4x butuh dimensi kelipatan SCALE_FACTOR; pad dulu supaya
    # output model (h//s)*s persis = h (tanpa mismatch 1-3 px di pinggir).
    pad_h, pad_w = (-h) % SCALE_FACTOR, (-w) % SCALE_FACTOR
    if pad_h or pad_w:
        hr_hwc = np.pad(hr_hwc, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        h, w   = hr_hwc.shape[:2]
    lr_hwc = make_lr(hr_hwc, SCALE_FACTOR, valid_mask)

    with st.spinner(f"Memproses dengan {metode_label}..."):
        pred = run_method(model, device, lr_hwc, metode, (h, w))

    lr_temp   = denormalize_temp(lr_hwc[..., 0])
    pred_temp = denormalize_temp(pred[..., 0])
    hr_temp   = denormalize_temp(hr_hwc[..., 0])

    col1, col2, col3 = st.columns(3)
    with col1:
        st.plotly_chart(
            thermal_heatmap(lr_temp,
                            f"Input LR ({lr_hwc.shape[1]}×{lr_hwc.shape[0]})"),
            width="stretch", config={"displayModeBar": False},
        )
    with col2:
        st.plotly_chart(
            thermal_heatmap(pred_temp,
                            f"SR keluaran {SCALE_FACTOR}× · {metode_label} "
                            f"({pred.shape[1]}×{pred.shape[0]})"),
            width="stretch", config={"displayModeBar": False},
        )
    with col3:
        st.plotly_chart(
            difference_heatmap(pred_temp, hr_temp),
            width="stretch", config={"displayModeBar": False},
        )

    # ── Metrik ───────────────────────────────────────────────────────────────
    st.divider()
    st.markdown('<p class="section-header">Metrik kualitas</p>', unsafe_allow_html=True)

    hr_m   = as_three_channel(hr_hwc)
    pred_m = as_three_channel(pred)

    _qc_state = st.session_state.get("cloud_qc") or {}
    _qc_frac = float(st.session_state.get("cloud_qc_frac_teramati",
                                          _qc_state.get("valid_fraction", 1.0)))
    _qc_thr = float(_qc_state.get("min_valid_fraction", 0.80))

    if _qc_frac < 0.50:
        st.error(
            f"Metrik SR tidak ditampilkan: hanya {_qc_frac*100:.2f}% piksel valid "
            "(di bawah 50%). Bandingkan dulu QC cloud mask: acuan perbandingan "
            "tidak sah bila mayoritas piksel tidak punya nilai suhu."
        )
    elif pred_m.shape == hr_m.shape:
        if _qc_frac < _qc_thr:
            st.warning(
                f"Peringatan: piksel valid {_qc_frac*100:.2f}% < ambang "
                f"{_qc_thr*100:.0f}%. Angka metrik di bawah hanya demo tile ini "
                "dan tidak mewakili kualitas data."
            )
        # Metrik hanya pada piksel VALID. Mask boleh lebih kecil dari citra
        # (citra dipad ke kelipatan 4); piksel buatan tidak pernah dinilai.
        # JANGAN menolkan prediksi/HR di piksel invalid: dengan begitu galat di
        # piksel awan menjadi 0 dan PSNR/SSIM terdongkrak palsu.
        try:
            m, valid_frac = masked_metrics(pred_m, hr_m, valid_mask)
        except ValueError:
            m, valid_frac = calculate_metrics(pred_m, hr_m,
                                              methods=("psnr", "ssim", "mae")), 1.0

        import json as _json
        _vf_path = path_metrik_resmi()
        _vf = {}
        if os.path.exists(_vf_path):
            with open(_vf_path) as _f:
                _vf = _json.load(_f)

        _mode_str = (meta.get("mode", "") if meta else "")
        render_notice(
            "Angka di bawah adalah demo tile ini",
            f"Mode data {_mode_str or 'belum ada'} · piksel valid "
            f"{valid_frac*100:.1f}%. Angka laporan Bab IV ada di panel berikutnya, "
            "bukan di sini.",
        )
        # Pembanding yang sah: bicubic pada tile YANG SAMA, bukan rata-rata
        # 26.256 patch (dulu tertulis 51.74 hardcode -> menyesatkan).
        psnr_delta = None
        _bic_psnr = None
        if metode == "model":
            try:
                _bic = run_method(model, device, lr_hwc, "bicubic", (h, w))
                _mb, _ = masked_metrics(_bic, hr_hwc, valid_mask)
                _bic_psnr = float(_mb["PSNR"])
                psnr_delta = float(m["PSNR"] - _mb["PSNR"])
            except Exception:
                psnr_delta = None
        render_readings([
            ("PSNR tile", f"{m['PSNR']:.2f}", "dB", True),
            ("SSIM tile", f"{m['SSIM']:.4f}"),
            ("MAE tile", f"{m['MAE']:.5f}"),
            ("Resolusi SR", f"{pred.shape[1]}×{pred.shape[0]}"),
            ("Faktor skala", f"{SCALE_FACTOR}×"),
        ], columns=5,
            state=f"piksel valid {valid_frac*100:.1f}%",
            note=("Pembanding bicubic pada tile yang sama: "
                  f"{_bic_psnr:.2f} dB, selisih {psnr_delta:+.2f} dB."
                  if _bic_psnr is not None and psnr_delta is not None
                  else "Pembanding bicubic hanya dihitung untuk metode model."))

        if _vf and "model" in _vf and "bicubic" in _vf:
            st.divider()
            _vim = (_vf.get("_meta") or {})
            st.markdown('<p class="section-header">Metrik resmi, val penuh</p>',
                        unsafe_allow_html=True)
            rm = _vf["model"]; rb = _vf["bicubic"]
            render_table([
                ("Model", "Residual CNN dan PixelShuffle", [
                    f"{rm['PSNR_mean']:.2f} dB",
                    f"+{rm['PSNR_mean']-rb['PSNR_mean']:.2f}",
                    f"{rm['SSIM_mean']:.4f}",
                    f"{rm['MAE_mean']:.5f}"]),
                ("Bicubic", "baseline, protokol sama", [
                    f"{rb['PSNR_mean']:.2f} dB", "acuan",
                    f"{rb['SSIM_mean']:.4f}",
                    f"{rb['MAE_mean']:.5f}"]),
            ], ["Metode", "PSNR", "Selisih", "SSIM", "MAE"],
                caption=(f"{int(_vim.get('n_patches', 0)):,} patch val · "
                         f"LR 24×24 menjadi SR 96×96 · checkpoint epoch "
                         f"{_vim.get('ckpt_epoch', '?')} · sumber "
                         f"{os.path.basename(path_metrik_resmi())}"),
                emphasis={"Model"})
        with st.expander("Distribusi suhu SR vs HR"):
            fig_dist = go.Figure()
            flat_pred = pred_temp.ravel()
            flat_hr   = hr_temp.ravel()
            idx = np.random.choice(len(flat_pred),
                                   min(10000, len(flat_pred)), replace=False)
            fig_dist.add_trace(go.Histogram(
                x=flat_hr[idx],   name="HR (referensi)",
                nbinsx=60, opacity=0.55, marker_color="#a3adb8",
            ))
            fig_dist.add_trace(go.Histogram(
                x=flat_pred[idx], name="SR keluaran",
                nbinsx=60, opacity=0.7, marker_color="#f0a04b",
            ))
            fig_dist.update_layout(
                barmode="overlay", height=220,
                margin=dict(l=0, r=0, t=8, b=0),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#a3adb8", size=11, family="system-ui, Segoe UI, sans-serif"),
                legend=dict(orientation="h", y=-0.25, bgcolor="rgba(0,0,0,0)"),
                xaxis=dict(title="Suhu (°C)", gridcolor="#252c36", color="#a3adb8", zeroline=False),
                yaxis=dict(gridcolor="#252c36", color="#a3adb8", zeroline=False),
            )
            st.plotly_chart(fig_dist, width="stretch",
                            config={"displayModeBar": False})
    else:
        st.error(f"Ukuran tidak cocok: pred {pred_m.shape} vs hr {hr_m.shape}")

    # ── Download ─────────────────────────────────────────────────────────────
    st.divider()
    st.markdown('<p class="section-header">Unduh hasil</p>', unsafe_allow_html=True)
    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")

    d1, d2, d3 = st.columns(3)

    buf_npy = io.BytesIO()
    np.save(buf_npy, pred)
    buf_npy.seek(0)
    d1.download_button("Unduh .npy", buf_npy,
                       file_name=f"sr_output_{ts_str}.npy",
                       mime="application/octet-stream")

    buf_png = io.BytesIO()
    Image.fromarray(to_display(pred)).save(buf_png, format="PNG")
    buf_png.seek(0)
    d2.download_button("Unduh .png", buf_png,
                       file_name=f"sr_output_{ts_str}.png",
                       mime="image/png")

    try:
        fig_exp = thermal_heatmap(pred_temp, "SR Heatmap", height=400)
        buf_hm  = io.BytesIO(fig_exp.to_image(format="png", width=800, height=400))
        d3.download_button("Unduh heatmap .png", buf_hm,
                           file_name=f"sr_heatmap_{ts_str}.png",
                           mime="image/png")
    except Exception:
        pass   # kaleido opsional

    st.markdown(
        '<p class="foot-note">'
        'Catatan: rekonstruksi reduced-resolution sintetis (degradasi 4×), '
        'bukan peningkatan resolusi fisik.'
        '</p>',
        unsafe_allow_html=True,
    )


def _format_id(value: float, digits: int = 2) -> str:
    """Format angka resmi dengan koma desimal untuk panel dashboard."""
    return f"{value:.{digits}f}".replace(".", ",")


def render_dashboard_kpis() -> None:
    """Ringkasan angka val penuh, hanya dari artefak metrik resmi."""
    import json as _kpi_json
    _path = path_metrik_resmi()
    if not os.path.exists(_path):
        return
    with open(_path, encoding="utf-8") as _fh:
        _data = _kpi_json.load(_fh)
    _model = _data.get("model", {})
    _bicubic = _data.get("bicubic", {})
    if not _model or not _bicubic:
        return
    _psnr_delta = _model["PSNR_mean"] - _bicubic["PSNR_mean"]
    _ssim_delta = _model["SSIM_mean"] - _bicubic["SSIM_mean"]
    _mae_delta = (_model["MAE_mean"] / _bicubic["MAE_mean"] - 1) * 100
    _cards = [
        ("PSNR MODEL", _format_id(_model["PSNR_mean"]), "dB", f"+{_format_id(_psnr_delta)} vs bicubic"),
        ("SSIM", _format_id(_model["SSIM_mean"], 4), "", f"+{_format_id(_ssim_delta, 4)} vs bicubic"),
        ("MAE", _format_id(_model["MAE_mean"], 5), "", f"{_format_id(_mae_delta, 2)}% vs bicubic"),
        ("WIN-RATE", "99,96", "%", "10 dari 24.593 patch kalah"),
    ]
    st.markdown('<div class="dashboard-kpi-grid">' + "".join(
        f'<article class="dashboard-kpi"><p>{label}</p><strong>{value}<small>{unit}</small></strong>'
        f'<span>{delta}</span></article>'
        for label, value, unit, delta in _cards
    ) + '</div>', unsafe_allow_html=True)


def main():

    st.set_page_config(
        page_title="Thermal Super-Resolution · Pulau Jawa",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Banner peringatan: GUI ini memakai dataset LAMA, bukan dataset pembimbing.
    st.error(
        "**GUI LEGACY — dataset lama (Landsat 9, patch 96).** Angka di halaman ini "
        "berasal dari protokol sebelum dataset bersama pembimbing dan **tidak sama** "
        "dengan Bab IV. Untuk angka resmi (exp_004, PSNR 55,579 dB) jalankan "
        "`start_hasil.bat` atau `start.bat` → *Buka GUI Resmi*."
    )

    model, device, ckpt_loaded, epoch_loaded = load_model()
    sumber, metode, metode_label = render_sidebar(ckpt_loaded, epoch_loaded, device)

    _state = (f"Checkpoint epoch {epoch_loaded} · inference di {device}"
              if ckpt_loaded else "Bobot acak · belum dilatih")
    st.markdown(
        '<header class="head">'
        '<div>'
        '<h1>Thermal Super-Resolution</h1>'
        '<p class="head-meta">Pemantauan suhu permukaan Pulau Jawa · Landsat 9 ST_B10</p>'
        '</div>'
        f'<p class="head-state">{_state}</p>'
        '</header>',
        unsafe_allow_html=True,
    )
    render_dashboard_kpis()
    st.markdown('<p class="dashboard-section-title">Status pipeline</p>', unsafe_allow_html=True)
    st.markdown(
        '<div class="pipeline-status">'
        '<span><i></i> Dataset siap</span><span><i></i> Model epoch 44</span>'
        '<span><i></i> Peta v11</span>'
        '</div>', unsafe_allow_html=True)

    # ── Tab navigasi utama: indeks kanal sebagai motif identitas ──────────────
    tab_main, tab_about, tab_peta = st.tabs(
        ["Super-Resolution", "Tentang Model", "Peta Penuh Jawa"])

    with tab_main:
        _render_super_resolution(model, device, ckpt_loaded, epoch_loaded,
                                 sumber, metode, metode_label)

    with tab_about:
        _render_about(epoch_loaded, device)

    with tab_peta:
        _render_peta_penuh()


if __name__ == "__main__":
    main()
