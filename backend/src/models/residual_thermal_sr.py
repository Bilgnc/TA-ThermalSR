"""Model super-resolution termal - Residual CNN dengan residual learning.

Model ini adalah implementasi ulang (PyTorch) dari arsitektur yang dipakai
pada eksperimen referensi, dengan satu perbedaan penting yang bersifat
metodologis:

    Residual head diinisialisasi NOL.

Akibatnya, pada awal pelatihan residual = 0 sehingga output model sama
persis dengan baseline bicubic. Model baru belajar menambahkan koreksi
setelah itu. Cara ini mencegah keruntuhan (collapse) yang terjadi pada
eksperimen awal ketika model langsung memprediksi citra penuh.

Arsitektur:
    input (4 kanal) -> Conv 64 -> 8 x ResidualBlock -> Conv 1 (zero-init)
                    -> residual_scale * tanh(.) -> ditambah ke kanal thermal

Kanal 0 dari input adalah hasil upsampling bicubic dari citra LR. Kanal
lainnya (ERA5, indeks) bersifat opsional dan hanya berperan sebagai konteks.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Dua konvolusi 3x3 dengan koneksi pintas (shortcut)."""

    def __init__(self, channels: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

        # Inisialisasi He untuk menjaga skala aktivasi tetap stabil.
        nn.init.kaiming_normal_(self.conv1.weight, nonlinearity="relu")
        nn.init.kaiming_normal_(self.conv2.weight, nonlinearity="relu")
        nn.init.zeros_(self.conv1.bias)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        return self.relu(out + identity)


class ResidualThermalSR(nn.Module):
    """Jaringan residual untuk rekonstruksi citra termal.

    Args:
        in_channels: Jumlah kanal masukan. Kanal 0 harus berupa hasil
            upsampling bicubic dari citra termal LR.
        num_blocks: Jumlah residual block.
        features: Jumlah kanal fitur internal.
        residual_scale: Batas maksimum koreksi yang boleh ditambahkan.
            Nilai kecil (mis. 0.06) membuat model hanya menyempurnakan
            hasil bicubic, bukan menimpanya.
    """

    def __init__(self,
                 in_channels: int = 4,
                 num_blocks: int = 8,
                 features: int = 64,
                 residual_scale: float = 0.06,
                 upscale_factor: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.residual_scale = residual_scale
        self.upscale_factor = upscale_factor

        # Ekstraksi fitur awal.
        self.head = nn.Conv2d(in_channels, features, 3, padding=1)
        nn.init.kaiming_normal_(self.head.weight, nonlinearity="relu")
        nn.init.zeros_(self.head.bias)

        # Tumpukan residual block.
        self.blocks = nn.Sequential(
            *[ResidualBlock(features) for _ in range(num_blocks)]
        )

        # Upsampling via PixelShuffle (opsional, jika upscale_factor > 1).
        # PixelShuffle rearranges (B, C*r^2, H, W) -> (B, C, H*r, W*r)
        if upscale_factor > 1:
            self.upsample = nn.Sequential(
                nn.Conv2d(features, features * upscale_factor ** 2, 3, padding=1),
                nn.PixelShuffle(upscale_factor),
            )
        else:
            self.upsample = None

        # Residual head. Bobot dan bias sengaja NOL supaya output awal
        # sama dengan bicubic.
        self.residual_head = nn.Conv2d(features, 1, 3, padding=1)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Hasilkan citra termal terekonstruksi.

        Args:
            x: Tensor (B, C, H, W). Kanal 0 adalah citra termal.

        Returns:
            Tensor (B, 1, H', W') di rentang [0, 1].
            H' = H * upscale_factor jika upsampling aktif, H jika tidak.
        """
        if x.dim() != 4:
            raise ValueError(f"Masukan harus 4 dimensi (B, C, H, W), dapat {x.dim()}")
        if x.shape[1] < 1:
            raise ValueError("Masukan harus memiliki minimal 1 kanal")

        feat = F.relu(self.head(x))
        feat = self.blocks(feat)

        # Upsampling via PixelShuffle jika aktif.
        if self.upsample is not None:
            feat = self.upsample(feat)

        # Koreksi dibatasi oleh tanh agar tidak meledak.
        raw = self.residual_head(feat)
        residual = self.residual_scale * torch.tanh(raw)

        # Basis: bicubic upsampling dari kanal thermal LR.
        if self.upscale_factor > 1:
            base = F.interpolate(
                x[:, 0:1, :, :], scale_factor=self.upscale_factor,
                mode="bicubic", align_corners=False,
            )
        else:
            base = x[:, 0:1, :, :]

        out = base + residual
        return torch.clamp(out, 0.0, 1.0)

    def forward_base_only(self, x: torch.Tensor) -> torch.Tensor:
        """Keluarkan hanya basis bicubic (tanpa koreksi).

        Dipakai untuk memastikan pada epoch 0 model benar-benar sama
        dengan baseline bicubic.
        """
        if self.upscale_factor > 1:
            base = F.interpolate(
                x[:, 0:1, :, :], scale_factor=self.upscale_factor,
                mode="bicubic", align_corners=False,
            )
        else:
            base = x[:, 0:1, :, :]
        return torch.clamp(base, 0.0, 1.0)


class ThermalSRLoss(nn.Module):
    """Fungsi kerugian gabungan: MAE + MSE + kemiripan gradien.

    Bobot 0.6 / 0.2 / 0.2 mengikuti komposisi pada eksperimen referensi.
    Komponen gradien membantu mempertahankan tepi, yang penting untuk citra
    termal karena batas antara objek panas dan dingin biasanya tajam.
    """

    def __init__(self, w_mae: float = 0.60, w_mse: float = 0.20,
                 w_grad: float = 0.20):
        super().__init__()
        self.w_mae = w_mae
        self.w_mse = w_mse
        self.w_grad = w_grad

    @staticmethod
    def _sobel_magnitude(x: torch.Tensor) -> torch.Tensor:
        """Magnitudo gradien Sobel untuk citra satu kanal."""
        kx = torch.tensor([[1, 0, -1],
                           [2, 0, -2],
                           [1, 0, -1]], dtype=x.dtype, device=x.device)
        ky = torch.tensor([[1, 2, 1],
                           [0, 0, 0],
                           [-1, -2, -1]], dtype=x.dtype, device=x.device)
        kx = kx.view(1, 1, 3, 3)
        ky = ky.view(1, 1, 3, 3)

        gx = F.conv2d(x, kx, padding=1)
        gy = F.conv2d(x, ky, padding=1)
        return torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        """Loss gabungan; bila `mask` diberikan, hanya piksel valid yang dihitung.

        Ini mencegah piksel awan/fill (yang tidak punya nilai suhu sah) ikut
        menggeser training. `mask` berbentuk (B,1,H,W) atau (B,H,W), nilai 1 = valid.
        """
        if mask is None:
            mae = F.l1_loss(pred, target)
            mse = F.mse_loss(pred, target)
            grad = F.l1_loss(self._sobel_magnitude(pred),
                             self._sobel_magnitude(target))
            return self.w_mae * mae + self.w_mse * mse + self.w_grad * grad

        m = mask.to(pred.dtype)
        if m.dim() == 3:
            m = m.unsqueeze(1)
        denom = m.sum().clamp(min=1.0)
        # PENTING: piksel tidak valid menyimpan NaN, dan 0 * NaN = NaN, jadi
        # target harus dinetralkan dulu sebelum dikalikan mask.
        tgt = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
        diff = (pred - tgt) * m
        mae = diff.abs().sum() / denom
        mse = (diff ** 2).sum() / denom
        grad = ((self._sobel_magnitude(pred) - self._sobel_magnitude(tgt)).abs()
                * m).sum() / denom
        return self.w_mae * mae + self.w_mse * mse + self.w_grad * grad


def build_model(in_channels: int = 4, num_blocks: int = 8,
                features: int = 64,
                residual_scale: float = 0.06,
                upscale_factor: int = 1) -> ResidualThermalSR:
    """Bangun model Residual Thermal SR."""
    return ResidualThermalSR(
        in_channels=in_channels,
        num_blocks=num_blocks,
        features=features,
        residual_scale=residual_scale,
        upscale_factor=upscale_factor,
    )


def build_model_input(thermal_lr_hwc: np.ndarray,
                      context_hwc: Optional[np.ndarray] = None,
                      in_channels: int = 4) -> torch.Tensor:
    """Susun tensor masukan model dari citra termal LR.

    Kanal 0 selalu berisi hasil upsampling bicubic dari citra termal LR,
    karena model memakai kanal ini sebagai basis. Kanal sisanya diisi oleh
    data konteks (misalnya ERA5 atau indeks spektral). Bila data konteks
    tidak tersedia, kanal sisa diisi dengan basis yang sama supaya bentuk
    tensor tetap benar.

    Args:
        thermal_lr_hwc: Citra termal LR, bentuk (H, W) atau (H, W, C).
        context_hwc: Data konteks, bentuk (H, W, k) pada grid target.
        in_channels: Jumlah kanal yang diharapkan model.

    Returns:
        Tensor (1, in_channels, H, W) siap dimasukkan ke model.
    """
    from skimage.transform import resize as sk_resize

    arr = np.asarray(thermal_lr_hwc, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]

    target_h, target_w = arr.shape[:2]
    base = arr[..., None]  # (H, W, 1)

    if context_hwc is not None:
        ctx = np.asarray(context_hwc, dtype=np.float32)
        if ctx.ndim == 2:
            ctx = ctx[..., None]
        if ctx.shape[:2] != (target_h, target_w):
            ctx = sk_resize(ctx, (target_h, target_w, ctx.shape[2]),
                            order=1, preserve_range=True, anti_aliasing=True)
        stacked = np.concatenate([base, ctx], axis=-1)
    else:
        stacked = base

    # Sesuaikan jumlah kanal dengan kebutuhan model.
    if stacked.shape[2] < in_channels:
        reps = int(np.ceil(in_channels / stacked.shape[2]))
        stacked = np.tile(stacked, (1, 1, reps))
    stacked = stacked[..., :in_channels]

    tensor = torch.from_numpy(np.transpose(stacked, (2, 0, 1)))
    return tensor.unsqueeze(0).float()


def count_parameters(model: nn.Module) -> int:
    """Hitung jumlah parameter yang dapat dilatih."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model(in_channels: int = 4) -> nn.Module:
    """Factory untuk GUI dan skrip. Mengembalikan model Residual Thermal SR."""
    return build_model(in_channels=in_channels)
