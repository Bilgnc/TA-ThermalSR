"""GUI hasil eksperimen dataset EE — Streamlit. **GUI RESMI untuk demo sidang.**

Memvisualkan keluaran model per patch: LR (baseline bicubic), hasil SR model,
ground truth HR, dan peta galat — semuanya dalam satuan °C.

Eksperimen yang tersedia (default: **exp_004**, model yang dilaporkan di Bab IV):
    exp_004 — resep pembimbing L1 + AdamW + 5e-4  → PSNR 55,579 dB
    exp_002 — resep lama (loss gabungan + Adam)   → PSNR 55,565 dB
    exp_003 — patch 96 (uji pengaruh ukuran patch) → PSNR 56,49 dB

Jalankan:
    .venv\\Scripts\\python.exe -m streamlit run frontend/app_hasil_ee.py --server.port 8502
atau klik dua kali `start_hasil.bat`, atau lewat menu `start.bat`.

Catatan: aplikasi ini hanya MEMBACA dataset/checkpoint yang sudah ada.
Tidak mengubah berkas hasil apa pun.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from src.data.cached_dataset import CachedThermalSRDataset  # noqa: E402
from src.evaluation.evaluator import calculate_metrics  # noqa: E402
from src.models.residual_thermal_sr import ResidualThermalSR  # noqa: E402

EXPERIMENTS = {
    "exp_004 — patch 256, L1 + AdamW + 5e-4 (RESMI, Bab IV)": {
        "config": ROOT / "configs" / "exp_004.yaml",
        "ckpt": ROOT / "outputs/checkpoints/exp_004/best_model.pth",
    },
    "exp_002 — patch 256, resep lama (loss gabungan + Adam)": {
        "config": ROOT / "configs" / "exp_002.yaml",
        "ckpt": ROOT / "outputs/checkpoints/exp_002/best_model.pth",
    },
    "exp_003 — patch 96 (uji pengaruh ukuran patch)": {
        "config": ROOT / "configs" / "exp_003.yaml",
        "ckpt": ROOT / "outputs/checkpoints/exp_003/best_model.pth",
    },
}
CMAPS = ["inferno", "turbo", "viridis", "magma", "cividis", "RdYlBu_r"]


# --------------------------------------------------------------------------- #
#  Cache
# --------------------------------------------------------------------------- #

@st.cache_data(show_spinner=False)
def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@st.cache_resource(show_spinner="Memuat model...")
def load_model(ckpt_path: str, cfg: dict):
    ck = torch.load(ckpt_path, map_location="cpu")
    mcfg = (ck.get("config") or {}).get("model", {})
    m = ResidualThermalSR(
        in_channels=ck["model_state_dict"]["head.weight"].shape[1],
        num_blocks=mcfg.get("num_residual_blocks", cfg["model"]["num_residual_blocks"]),
        features=mcfg.get("channels", cfg["model"]["channels"]),
        upscale_factor=mcfg.get("upscale_factor", cfg["model"]["upscale_factor"]),
    )
    m.load_state_dict(ck["model_state_dict"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m.to(device).eval()
    return m, device, int(ck.get("epoch", 0))


@st.cache_data(show_spinner=False)
def load_index(patches_dir: str, split: str, tmin: float, tmax: float, use_era5: bool):
    ds = CachedThermalSRDataset(patches_dir, split=split, use_era5=use_era5,
                                normalize=True, temp_min=tmin, temp_max=tmax)
    return [p["name"] for p in ds.patches]


@st.cache_data(show_spinner=False)
def load_per_patch(npz_path: str):
    if not os.path.exists(npz_path):
        return None
    d = np.load(npz_path, allow_pickle=True)
    return {k: d[k] for k in d.files}


@st.cache_data(show_spinner=False)
def load_patch(patches_dir: str, split: str, name: str):
    """Muat satu patch dalam satuan °C (nilai .npy memang sudah Celsius).

    Penting: model dilatih pada data TERNORMALISASI [0,1]. Normalisasi dilakukan
    di `run_inference` — memberi Celsius mentah ke model membuat output saturasi
    di 1.0 dan panel SR tampak hitam/blok warna.
    """
    base = Path(patches_dir) / split
    hr = np.load(base / "hr" / f"{name}.npy").astype(np.float32)
    lr = np.load(base / "lr" / f"{name}.npy").astype(np.float32)
    mp = base / "mask" / f"{name}.npy"
    mask = np.load(mp).astype(bool) if mp.exists() else np.ones_like(hr, dtype=bool)
    return lr, hr, mask


@st.cache_data(show_spinner=False)
def load_history(ckpt_dir: str):
    p = Path(ckpt_dir) / "training_history.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(show_spinner=False)
def load_manifest(patches_dir: str):
    p = Path(patches_dir) / "manifest.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
#  Visual
# --------------------------------------------------------------------------- #

def to_celsius(arr: np.ndarray, tmin: float, tmax: float) -> np.ndarray:
    return arr * (tmax - tmin) + tmin


def panel(ax, img, title, cmap, vmin, vmax, cbar_label="°C"):
    im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=7)
    cb.set_label(cbar_label, fontsize=7)


# --------------------------------------------------------------------------- #
#  App
# --------------------------------------------------------------------------- #

st.set_page_config(page_title="Hasil Thermal SR — dataset EE", layout="wide")
st.title("Hasil Super-Resolution Termal — dataset pembimbing")
st.caption("exp_004 (resmi, patch 256, L1 + AdamW + 5×10⁻⁴) · exp_002 (resep lama) · "
           "exp_003 (patch 96) · model ResidualThermalSR (CNN) · dibandingkan terhadap "
           "baseline bicubic 4× · metrik hanya pada piksel valid")

exp_name = st.sidebar.selectbox("Eksperimen", list(EXPERIMENTS))
spec = EXPERIMENTS[exp_name]
cfg = load_config(str(spec["config"]))
pdir = ROOT / cfg["data"]["patches_dir"]

# Fallback verifikasi: repo publikasi tidak memuat dataset penuh (1,5 GB), hanya
# subset 30 patch di dataset/uji_verifikasi/. Tanpa fallback ini GUI langsung
# berhenti dengan "Tidak ada patch" sehingga orang yang baru clone tidak melihat apa pun.
_VERIF = ROOT / "dataset" / "uji_verifikasi"
MODE_VERIFIKASI = False
if not (pdir / "test").is_dir() and (_VERIF / "test").is_dir():
    pdir = _VERIF
    MODE_VERIFIKASI = True

tmin, tmax = float(cfg["data"]["temp_min"]), float(cfg["data"]["temp_max"])
patch_hr = int(cfg["data"]["patch_size_hr"])
scale = int(cfg["data"]["upscale_factor"])

if not spec["ckpt"].exists():
    st.error(f"Checkpoint tidak ditemukan: {spec['ckpt']}")
    st.stop()

split = st.sidebar.radio("Split", ["test", "val", "train"], horizontal=True)
names = load_index(str(pdir), split, tmin, tmax, False)
if not names:
    st.warning(f"Tidak ada patch pada split '{split}'.")
    st.stop()

if MODE_VERIFIKASI:
    st.info(
        "**Mode verifikasi (subset).** Dataset penuh tidak disertakan di repository ini, "
        "jadi GUI membaca 30 patch uji di `dataset/uji_verifikasi/`. Angka yang tampil di "
        "sini untuk memeriksa bahwa program berjalan — **bukan** angka resmi "
        "(904 patch: PSNR 55,579 dB vs bicubic 54,067 dB). Untuk dataset penuh, letakkan "
        "patch di `dataset/processed/ee_patches_256/`.",
        icon="ℹ️",
    )

npz_path = ROOT / cfg.get("evaluation", {}).get("results_dir", f"results/{cfg['experiment']['id']}") \
    / f"per_patch_{split}.npz"
pp = load_per_patch(str(npz_path))

model, device, ck_epoch = load_model(str(spec["ckpt"]), cfg)

# ---- Sidebar: pemilihan patch
st.sidebar.markdown("---")
if pp is not None:
    delta = pp["psnr_model"] - pp["psnr_bicubic"]
    order_mode = st.sidebar.selectbox(
        "Urutkan patch", ["Gain terbesar", "Gain terkecil", "PSNR tertinggi", "Nama (A–Z)"])
    if order_mode == "Gain terbesar":
        idx_order = np.argsort(-np.nan_to_num(delta, nan=-999))
    elif order_mode == "Gain terkecil":
        idx_order = np.argsort(np.nan_to_num(delta, nan=999))
    elif order_mode == "PSNR tertinggi":
        idx_order = np.argsort(-np.nan_to_num(pp["psnr_model"], nan=-999))
    else:
        idx_order = np.argsort(np.asarray(pp["nama"]).astype(str))
    idx_order = [int(i) for i in idx_order]
    pos = st.sidebar.slider("Patch ke-", 1, len(idx_order), 1, help="1 = paling atas sesuai urutan")
    sel = idx_order[pos - 1]
    default_name = str(pp["nama"][sel])
else:
    default_name = names[0]
    sel = 0

pick = st.sidebar.selectbox(
    "Patch", names,
    index=names.index(default_name) if default_name in names else 0,
)
if default_name not in names:
    # Terjadi bila per_patch_*.npz berisi lebih banyak patch daripada folder data
    # (mis. subset verifikasi 30 patch vs metrik 904 patch). Tanpa penjagaan ini,
    # names.index() melempar ValueError dan seluruh GUI berhenti.
    st.sidebar.caption(
        f"Catatan: metrik per patch memuat {len(pp['nama']) if pp is not None else 0} entri, "
        f"sedangkan folder data berisi {len(names)} patch. Daftar patch mengikuti folder data."
    )
st.sidebar.caption(f"Model: {device.upper()} · checkpoint epoch {ck_epoch} · {len(names)} patch")

base_mode = st.sidebar.selectbox(
    "Baseline pembanding", ["bicubic", "bilinear", "nearest"], index=0,
    help="Metode interpolasi pembanding pada panel kedua (model selalu di panel ketiga)")
cmap = st.sidebar.selectbox("Colormap", CMAPS, index=0)
mode_warna = st.sidebar.radio("Rentang warna", ["Per patch (auto)", "Global dataset"], horizontal=False)
show_err = st.sidebar.checkbox("Tampilkan peta galat |SR − HR|", value=True)

# ---- Hitung inferensi (model butuh data TERNORMALISASI, bukan Celsius)
lr, hr, mask = load_patch(str(pdir), split, pick)
span = tmax - tmin
lr_n = (lr - tmin) / span
hr_n = (hr - tmin) / span
with torch.no_grad():
    t = torch.from_numpy(lr_n)[None, None].to(device)
    sr_n = model(t)[0, 0].cpu().numpy()
base_n = torch.nn.functional.interpolate(
    torch.from_numpy(lr_n)[None, None], scale_factor=scale,
    mode=base_mode,
    align_corners=False if base_mode != "nearest" else None,
)[0, 0].numpy()
if not np.isfinite(sr_n).all() or float(np.std(sr_n)) < 1e-6:
    st.error("Output model konstan/NaN — periksa normalisasi input atau checkpoint.")
    st.stop()

m_metrics = calculate_metrics(sr_n, hr_n, methods=("psnr", "ssim", "mae"), data_range=1.0,
                              valid_mask=mask)
b_metrics = calculate_metrics(base_n, hr_n, methods=("psnr", "ssim", "mae"), data_range=1.0,
                              valid_mask=mask)

# Nilai .npy sudah Celsius; output model masih ternormalisasi → kembalikan ke °C.
hr_c = hr
sr_c = to_celsius(sr_n, tmin, tmax)
base_c = to_celsius(base_n, tmin, tmax)
lr_up_c = np.repeat(np.repeat(lr, scale, axis=0), scale, axis=1)

v = hr_c[mask]
if mode_warna == "Global dataset":
    vmin, vmax = tmin, tmax
else:
    vmin, vmax = float(np.floor(v.min())), float(np.ceil(v.max()))

# ---- Header metrik
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("PSNR model", f"{m_metrics['PSNR']:.2f} dB",
          f"{m_metrics['PSNR'] - b_metrics['PSNR']:+.2f} vs {base_mode}")
c2.metric(f"PSNR {base_mode}", f"{b_metrics['PSNR']:.2f} dB")
c3.metric("SSIM model", f"{m_metrics['SSIM']:.4f}",
          f"{m_metrics['SSIM'] - b_metrics['SSIM']:+.4f}")
c4.metric("MAE model", f"{m_metrics['MAE']:.4f}",
          f"{m_metrics['MAE'] - b_metrics['MAE']:+.4f}", delta_color="inverse")
c5.metric("Piksel valid", f"{mask.mean()*100:.1f}%")

st.caption(f"Patch: `{pick}` · HR {hr.shape[0]}×{hr.shape[1]} · LR {lr.shape[0]}×{lr.shape[1]} "
           f"· suhu tampilan {vmin:.1f}–{vmax:.1f} °C")

# ---- Panel gambar
n_panel = 4 if show_err else 3
fig, axes = plt.subplots(1, n_panel, figsize=(4.0 * n_panel, 4.3))
panel(axes[0], lr_up_c, f"Input LR {lr.shape[0]}×{lr.shape[1]} (diperbesar)", cmap, vmin, vmax)
panel(axes[1], base_c, f"Baseline {base_mode} 4× — PSNR {b_metrics['PSNR']:.2f} dB",
          cmap, vmin, vmax)
panel(axes[2], sr_c, f"SR model — PSNR {m_metrics['PSNR']:.2f} dB", cmap, vmin, vmax)
if show_err:
    err = np.where(mask, np.abs(sr_c - hr_c), np.nan)
    emax = float(np.nanpercentile(err, 99)) if np.isfinite(err).any() else 1.0
    emax = max(emax, 1e-3)
    panel(axes[3], err, f"|SR − HR| (maks p99 = {emax:.2f} °C)", "magma", 0, emax, "°C")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.markdown("**Ground truth HR (Landsat 30 m) vs SR**")
fig2, axes2 = plt.subplots(1, 2, figsize=(9.5, 4.3))
panel(axes2[0], hr_c, "Ground truth HR", cmap, vmin, vmax)
diff_vis = np.where(mask, hr_c - sr_c, np.nan)
dmax = float(np.nanpercentile(np.abs(diff_vis), 99)) if np.isfinite(diff_vis).any() else 1.0
dmax = max(dmax, 1e-3)
panel(axes2[1], diff_vis, "HR − SR (bertanda)", "coolwarm", -dmax, dmax, "°C")
fig2.tight_layout()
st.pyplot(fig2)
plt.close(fig2)

# ---- Distribusi & kurva
if pp is not None:
    st.markdown("---")
    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"**Distribusi ΔPSNR per patch ({split}, {len(pp['nama'])} patch)**")
        d = (pp["psnr_model"] - pp["psnr_bicubic"])
        d = d[np.isfinite(d)]
        fig3, ax = plt.subplots(figsize=(7, 2.8))
        ax.hist(d, bins=50, color="#4a90d9", edgecolor="white", linewidth=0.3)
        ax.axvline(0, color="black", linewidth=1)
        ax.axvline(float(np.mean(d)), color="red", linestyle="--", linewidth=1.2,
                   label=f"mean {np.mean(d):+.2f} dB")
        ax.set_xlabel("ΔPSNR (model − bicubic), dB"); ax.set_ylabel("jumlah patch")
        ax.legend(fontsize=8); ax.grid(alpha=0.25)
        fig3.tight_layout()
        st.pyplot(fig3); plt.close(fig3)
        st.caption(f"Model lebih baik pada {int((d > 0).sum())} dari {d.size} patch "
                   f"({(d > 0).mean()*100:.1f}%) · median {np.median(d):+.2f} dB")
    with right:
        hist = load_history(str(spec["ckpt"].parent))
        if hist and "val_loss" in hist:
            st.markdown("**Kurva training (val_loss)**")
            fig4, ax = plt.subplots(figsize=(5, 3))
            ep = hist.get("epoch", list(range(1, len(hist["val_loss"]) + 1)))
            ax.plot(ep, hist["val_loss"], label="val", color="#d94a6a")
            if "train_loss" in hist:
                ax.plot(ep, hist["train_loss"], label="train", color="#4a90d9", alpha=0.7)
            ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.legend(fontsize=8); ax.grid(alpha=0.25)
            fig4.tight_layout()
            st.pyplot(fig4); plt.close(fig4)
        else:
            st.info("training_history.json tidak ditemukan untuk eksperimen ini.")

man = load_manifest(str(pdir))
if man:
    with st.expander("Ringkasan dataset (manifest preprocessing)"):
        tot = man.get("totals", {})
        st.write("Jumlah patch per split:", tot, "| total", sum(tot.values()) if tot else "-")
        rows = [{"scene": s.get("scene"), "split": s.get("split"),
                 "valid scene": s.get("scene_valid_frac"),
                 "patch diterima": s.get("accepted"),
                 "slot": s.get("slots")} for s in man.get("scenes", [])]
        st.dataframe(rows, width="stretch")

with st.expander("Cara membaca hasil ini"):
    st.markdown(
        "- **Input LR** adalah hasil penurunan bicubic 4× dari HR — protokol degradasi sintetis (DEC-003/014), "
        "bukan citra termal resolusi rendah yang direkam langsung.\n"
        "- **Baseline bicubic** memperbesar LR kembali ke ukuran HR tanpa belajar apa pun; selisih PSNR "
        "model − bicubic adalah ukuran manfaat model.\n"
        "- Metrik hanya dihitung pada piksel yang lolos mask (LST 250–345 K); piksel di luar rentang "
        "fisik tidak ikut dinilai.\n"
        "- PSNR tinggi di sini karena rentang data dinormalisasi ke [0,1] dan citra termal relatif halus — "
        "bandingkan **selisih terhadap bicubic**, bukan nilai absolutnya, dengan angka dataset lain.")