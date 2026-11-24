"""Evaluation module for measuring super-resolution quality."""
import warnings

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def calculate_metrics(predicted: np.ndarray, target: np.ndarray,
                      methods=("psnr", "ssim", "mae"),
                      data_range: float = 1.0,
                      valid_mask: np.ndarray | None = None) -> dict:
    """Hitung metrik evaluasi antara citra prediksi dan citra acuan.

    Args:
        predicted: Citra hasil super-resolution, bentuk (H, W) atau (H, W, C)
        target: Citra acuan, bentuk sama dengan predicted
        methods: Metrik yang dihitung: psnr, ssim, mae
        data_range: Rentang nilai data. Nilai default 1.0 hanya benar bila
            kedua citra sudah dinormalisasi ke [0, 1]. Untuk data suhu
            (Celsius atau Kelvin) isi rentang yang sesuai, misalnya 60.0.
        valid_mask: Mask QA_PIXEL (True = piksel sah). Bila diisi, metrik
            HANYA dihitung pada piksel valid — piksel awan/fill tidak boleh
            menggeser angka evaluasi.

    Returns:
        Dictionary metrik, kunci huruf besar.
    """
    predicted = np.asarray(predicted, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    if predicted.shape != target.shape:
        raise ValueError(
            f"Bentuk tidak sama: predicted {predicted.shape} vs target {target.shape}"
        )

    # Mask piksel tidak valid pada kedua citra agar NaN/Inf tidak merusak metrik.
    # Peringatkan bila NaN justru ada di PREDIKSI: itu tanda bug inferensi,
    # bukan data invalid, dan tanpa peringatan ia tersembunyi oleh mask.
    n_pred_nan = int((~np.isfinite(predicted)).sum())
    if n_pred_nan:
        warnings.warn(
            f"predicted mengandung {n_pred_nan} piksel NaN/Inf; piksel itu "
            "dikeluarkan dari perhitungan metrik.", RuntimeWarning, stacklevel=2)
    valid = np.isfinite(predicted) & np.isfinite(target)
    if predicted.ndim == 3:
        valid = np.all(valid, axis=-1)

    # Mask QA_PIXEL (bila ada) — hanya piksel sah yang dinilai.
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.ndim == 3:
            vm = vm[..., 0]
        if vm.shape != valid.shape:
            raise ValueError(f"bentuk valid_mask {vm.shape} != citra {valid.shape}")
        valid = valid & vm

    if not np.any(valid):
        raise ValueError("Tidak ada piksel valid untuk dihitung.")

    metrics = {}

    if "psnr" in methods:
        # PSNR hanya bermakna bila ada piksel valid; gunakan versi aman
        # terhadap nilai konstan (yang membuat MSE nol dan PSNR tak hingga).
        diff = predicted - target
        mse = float(np.mean(diff[valid] ** 2))
        if mse == 0:
            metrics["PSNR"] = float("inf")
        else:
            metrics["PSNR"] = float(10.0 * np.log10((data_range ** 2) / mse))

    if "ssim" in methods:
        # skimage >= 0.19 memakai channel_axis; argumen 'multichannel' sudah
        # dihapus pada 0.26 sehingga tidak boleh dipakai lagi.
        channel_axis = -1 if predicted.ndim == 3 else None

        # FIX (2026-10-28): SSIM dihitung pada array PENUH dengan jendela
        # gaussian, sehingga NaN pada piksel invalid (awan/fill) menyebar ke
        # piksel valid di sekitarnya dan membuat SSIM = nan walaupun piksel
        # valid sehat. Bukti: 8 dari 60 patch validasi berisi NaN di dalam
        # mask -> SSIM epoch jadi nan. Isi piksel invalid dengan rata-rata
        # target valid pada KEDUA citra (nilai sama) sebelum SSIM dihitung,
        # lalu tetap rata-ratakan peta SSIM hanya pada piksel valid.
        tgt_ssim, pred_ssim = target, predicted
        if not np.all(valid):
            isi = float(np.nanmean(target[valid])) if np.any(valid) else 0.5 * data_range
            if target.ndim == 3:
                v3 = valid[..., None]
            else:
                v3 = valid
            tgt_ssim = np.where(v3, target, isi)
            pred_ssim = np.where(v3, predicted, isi)

        try:
            if valid_mask is None:
                metrics["SSIM"] = float(structural_similarity(
                    tgt_ssim, pred_ssim,
                    data_range=data_range,
                    channel_axis=channel_axis,
                ))
            else:
                # SSIM dihitung per piksel (full=True) lalu dirata-ratakan
                # HANYA pada piksel valid, supaya piksel awan/fill tidak
                # menaikkan skor secara palsu.
                _, ssim_map = structural_similarity(
                    tgt_ssim, pred_ssim, data_range=data_range,
                    channel_axis=channel_axis, full=True,
                )
                sm = np.asarray(ssim_map)
                if sm.ndim == 3:
                    sm = sm.mean(axis=-1)
                v = valid
                if sm.shape != v.shape:
                    # peta SSIM bisa sedikit lebih kecil; crop tengah
                    dh = (v.shape[0] - sm.shape[0]) // 2
                    dw = (v.shape[1] - sm.shape[1]) // 2
                    v = v[dh:dh + sm.shape[0], dw:dw + sm.shape[1]]
                metrics["SSIM"] = float(sm[v].mean()) if v.any() else float("nan")
        except TypeError:
            # Cadangan untuk versi skimage lama.
            metrics["SSIM"] = float(structural_similarity(
                target, predicted,
                data_range=data_range,
                multichannel=(predicted.ndim == 3),
            ))

    if "mae" in methods:
        metrics["MAE"] = float(np.mean(np.abs((predicted - target)[valid])))

    if "rmse" in methods:
        diff = (predicted - target)[valid]
        metrics["RMSE"] = float(np.sqrt(np.mean(diff ** 2)))

    if "r2" in methods:
        # Koefisien determinasi dihitung pada piksel valid.
        y_true = target[valid]
        y_pred = predicted[valid]
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        metrics["R2"] = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    return metrics


def masked_metrics(predicted: np.ndarray, target: np.ndarray,
                   valid_mask: np.ndarray | None = None,
                   methods=("psnr", "ssim", "mae"),
                   data_range: float = 1.0) -> tuple[dict, float]:
    """Hitung metrik HANYA pada piksel valid, dengan mask yang boleh lebih kecil.

    Dipakai GUI untuk metrik per-tile: citra bisa sudah dipad ke kelipatan
    faktor skala, sedangkan mask masih berukuran asli. Padding mask memakai
    False (piksel buatan tidak pernah dinilai).

    Mengembalikan (metrics, valid_fraction). Berbeda dari pendekatan lama
    "nolkan pred dan target di piksel invalid" — cara itu membuat galat di
    piksel awan menjadi 0 sehingga PSNR/SSIM terdongkrak palsu.
    """
    predicted = np.asarray(predicted)
    target = np.asarray(target)
    if predicted.shape != target.shape:
        raise ValueError(
            f"Bentuk tidak sama: predicted {predicted.shape} vs target {target.shape}")
    h, w = predicted.shape[:2]

    if valid_mask is None:
        return calculate_metrics(predicted, target, methods=methods,
                                 data_range=data_range), 1.0

    vm = np.asarray(valid_mask, dtype=bool)
    if vm.ndim == 3:
        vm = vm[..., 0]
    if vm.shape != (h, w):
        if vm.shape[0] > h or vm.shape[1] > w:
            raise ValueError(f"valid_mask {vm.shape} lebih besar dari citra {(h, w)}")
        vm = np.pad(vm, ((0, h - vm.shape[0]), (0, w - vm.shape[1])),
                    mode="constant", constant_values=False)
    if not vm.any():
        raise ValueError("Tidak ada piksel valid pada tile ini.")
    return calculate_metrics(predicted, target, methods=methods,
                             data_range=data_range, valid_mask=vm), float(vm.mean())


def compare_baseline(baseline_metrics: dict, model_metrics: dict) -> dict:
    """Bandingkan metrik baseline vs model (model dikurangi baseline).

    Selisih positif berarti model lebih baik. Untuk MAE dan RMSE, nilai
    lebih kecil lebih baik, sehingga tandanya dibalik.
    """
    smaller_is_better = {"MAE", "RMSE"}
    delta = {}
    for key in (set(baseline_metrics) & set(model_metrics)):
        diff = model_metrics[key] - baseline_metrics[key]
        if key in smaller_is_better:
            diff = -diff
        delta[key] = diff
    return delta