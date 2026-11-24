"""Model pembanding untuk Bab IV — ESPCN, VDSR, EDSR.

Semua menerima LR (B, 1, 24, 24) dan mengembalikan SR (B, 1, 96, 96) pada
ruang ternormalisasi [0, 1] — sama dengan ResidualThermalSR, supaya evaluasi
memakai protokol identik (degradasi sintetis 4x, split val yang sama).

Catatan adaptasi (dicatat di laporan):
- ESPCN  (Shi et al., CVPR 2016): sub-pixel convolution di layer terakhir.
- VDSR   (Kim et al., CVPR 2016): residual learning terhadap input yang
  di-upsample bicubic (sesuai paper), 20 layer konvolusi.
- EDSR   (Lim et al., CVPRW 2017): residual blocks TANPA batch-norm,
  residual scaling 0.1, upsampling di akhir.
- Semua output di-`clamp(0, 1)` karena target ternormalisasi (paper asli
  tidak memakai clamp; adaptasi ini agar PSNR dibandingkan apple-to-apple).
"""
from __future__ import annotations

import torch
import torch.nn as nn

SCALE = 4


class ESPCN(nn.Module):
    """Efficient Sub-Pixel CNN (sub-pixel convolution), 3 conv + PixelShuffle."""

    def __init__(self, in_channels: int = 1, features: int = 64, upscale_factor: int = SCALE):
        super().__init__()
        self.upscale_factor = upscale_factor
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, features, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, features, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, in_channels * upscale_factor ** 2,
                      kernel_size=3, padding=1),
            nn.PixelShuffle(upscale_factor),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.net(x), 0.0, 1.0)


class VDSR(nn.Module):
    """Very Deep SR: 20 conv layer, residual terhadap bicubic-upsample input."""

    def __init__(self, in_channels: int = 1, features: int = 64,
                 num_layers: int = 20, upscale_factor: int = SCALE):
        super().__init__()
        self.upscale_factor = upscale_factor
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, features, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        ]
        for _ in range(num_layers - 2):
            layers += [nn.Conv2d(features, features, kernel_size=3, padding=1),
                       nn.ReLU(inplace=True)]
        tail = nn.Conv2d(features, in_channels, kernel_size=3, padding=1)
        # Inisialisasi default (Kaiming), BUKAN zero-init.
        # Riwayat: sebelumnya tail di-zero-init agar "output awal = bicubic".
        # Pada patch 256x256 dataset EE, zero-init membuat gradien ke 20 layer
        # sebelumnya ~1e-7 (tail bernilai 0 memutus aliran gradien) sehingga
        # VDSR berhenti di solusi identitas: train loss tetap 0.005051 dan
        # PSNR 47.95 dB selama 9 epoch (dibuktikan 2026-11-17). Kim et al.
        # (CVPR 2016) memang tidak memakai zero-init untuk VDSR.
        layers.append(tail)
        self.body = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = torch.nn.functional.interpolate(
            x, scale_factor=self.upscale_factor, mode="bicubic",
            align_corners=False,
        )
        return torch.clamp(base + self.body(base), 0.0, 1.0)


class ResidualBlockNoBN(nn.Module):
    """EDSR residual block: conv-ReLU-conv, tanpa BN, dengan residual scaling."""

    def __init__(self, features: int = 64, res_scale: float = 0.1):
        super().__init__()
        self.res_scale = res_scale
        self.body = nn.Sequential(
            nn.Conv2d(features, features, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, features, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x) * self.res_scale


class EDSR(nn.Module):
    """Enhanced Deep SR: head + N residual block (no BN) + PixelShuffle 4x."""

    def __init__(self, in_channels: int = 1, features: int = 64,
                 num_blocks: int = 16, res_scale: float = 0.1,
                 upscale_factor: int = SCALE):
        super().__init__()
        self.upscale_factor = upscale_factor
        self.head = nn.Conv2d(in_channels, features, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(
            *[ResidualBlockNoBN(features, res_scale) for _ in range(num_blocks)]
        )
        self.tail = nn.Conv2d(features, in_channels * upscale_factor ** 2,
                              kernel_size=3, padding=1)
        self.shuffle = nn.PixelShuffle(upscale_factor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.blocks(self.head(x))
        return torch.clamp(self.shuffle(self.tail(feats)), 0.0, 1.0)


ARCHS = ("espcn", "vdsr", "edsr")


def build_comparison_model(name: str, in_channels: int = 1,
                           features: int = 64, upscale_factor: int = SCALE) -> nn.Module:
    """Factory model pembanding berdasarkan namanya (lowercase)."""
    key = name.lower().strip()
    if key == "espcn":
        return ESPCN(in_channels, features, upscale_factor)
    if key == "vdsr":
        return VDSR(in_channels, features, upscale_factor=upscale_factor)
    if key == "edsr":
        return EDSR(in_channels, features, upscale_factor=upscale_factor)
    raise ValueError(f"arch tidak dikenal: {name!r} (pilih: {', '.join(ARCHS)})")


if __name__ == "__main__":  # sanity check cepat
    for arch in ARCHS:
        m = build_comparison_model(arch)
        n = sum(p.numel() for p in m.parameters())
        out = m(torch.zeros(2, 1, 24, 24))
        print(f"{arch:6s} params={n:>10,} out={tuple(out.shape)} "
              f"range=[{out.min():.3f}, {out.max():.3f}]")