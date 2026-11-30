"""Multi-scale Spectral-Spatial Residual U-Net (SpectralResUNet) for periodic/moire restoration.

Combines a 3-scale encoder-decoder receptive field (>80 px) with a lightweight
2D-FFT spectral mixing block in the bottleneck for global periodic context,
while keeping parameter count compact (~60k matched to CourseCNN, or ~140k for real moire).
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import torch
from torch import nn
import torch.nn.functional as F


class SpatialResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, padding_mode="replicate"),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, padding_mode="replicate"),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.2 * self.net(x)


class SpectralFFTBlock(nn.Module):
    """Global 2D-FFT frequency-domain channel mixing + local spatial residual branch."""

    def __init__(self, channels: int):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, padding_mode="replicate"),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, padding_mode="replicate"),
        )
        self.freq_mix = nn.Sequential(
            nn.Conv2d(2 * channels, 2 * channels, 1),
            nn.GELU(),
            nn.Conv2d(2 * channels, 2 * channels, 1),
        )
        nn.init.zeros_(self.freq_mix[-1].weight)
        nn.init.zeros_(self.freq_mix[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        spec = torch.fft.rfft2(x, norm="ortho")
        real_imag = torch.cat([spec.real, spec.imag], dim=1)
        delta = self.freq_mix(real_imag)
        dr, di = torch.chunk(delta, 2, dim=1)
        spec_out = torch.complex(spec.real + dr, spec.imag + di)
        freq_spatial = torch.fft.irfft2(spec_out, s=(h, w), norm="ortho")
        return x + 0.2 * self.spatial(x) + 0.2 * (freq_spatial - x)


class SpectralResUNet(nn.Module):
    """Compact 3-scale spectral-spatial residual U-Net with arbitrary-size padding."""

    def __init__(self, in_channels: int = 4, base: int = 16, mid: int = 24, bot: int = 32):
        super().__init__()
        self.in_channels = in_channels
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, base, 3, padding=1, padding_mode="replicate"),
            nn.GELU(),
        )
        self.enc1 = SpatialResBlock(base)
        self.down1 = nn.Sequential(
            nn.Conv2d(base, mid, 3, stride=2, padding=1, padding_mode="replicate"),
            nn.GELU(),
        )
        self.enc2 = SpatialResBlock(mid)
        self.down2 = nn.Sequential(
            nn.Conv2d(mid, bot, 3, stride=2, padding=1, padding_mode="replicate"),
            nn.GELU(),
        )
        self.bot = nn.Sequential(SpectralFFTBlock(bot), SpectralFFTBlock(bot))
        self.up2 = nn.Sequential(
            nn.Conv2d(bot + mid, mid, 3, padding=1, padding_mode="replicate"),
            nn.GELU(),
        )
        self.dec2 = SpatialResBlock(mid)
        self.up1 = nn.Sequential(
            nn.Conv2d(mid + base, base, 3, padding=1, padding_mode="replicate"),
            nn.GELU(),
        )
        self.dec1 = SpatialResBlock(base)
        self.tail = nn.Conv2d(base, 3, 3, padding=1, padding_mode="replicate")
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        pad_h = (4 - h % 4) % 4
        pad_w = (4 - w % 4) % 4
        inp = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else x

        e1 = self.enc1(self.head(inp))
        e2 = self.enc2(self.down1(e1))
        b = self.bot(self.down2(e2))

        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(self.up2(torch.cat([u2, e2], dim=1)))

        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(self.up1(torch.cat([u1, e1], dim=1)))

        residual = self.tail(d1)
        if pad_h or pad_w:
            residual = residual[:, :, :h, :w]
        return x[:, :3] - residual


def sobel_edge_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Luminance Sobel gradient L1 loss to protect fine text and sharp edges."""
    weights = pred.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    py = (pred * weights).sum(dim=1, keepdim=True)
    ty = (target * weights).sum(dim=1, keepdim=True)
    kx = pred.new_tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(2, 3)
    gx_p = F.conv2d(F.pad(py, (1, 1, 1, 1), mode="replicate"), kx)
    gy_p = F.conv2d(F.pad(py, (1, 1, 1, 1), mode="replicate"), ky)
    gx_t = F.conv2d(F.pad(ty, (1, 1, 1, 1), mode="replicate"), kx)
    gy_t = F.conv2d(F.pad(ty, (1, 1, 1, 1), mode="replicate"), ky)
    return (gx_p - gx_t).abs().mean() + (gy_p - gy_t).abs().mean()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
