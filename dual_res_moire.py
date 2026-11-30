"""Dual-Resolution Global-Local Spectral Demoiring Network (DualResSpectralNet).

Directly addresses the two physical failure modes observed on real UHDM moire:
  1. Global color/white-balance cast (22.41/255 RMSE) & ultra-wide moire waves (100-400 px),
     which 64x64 / 128x128 patch networks cannot observe. Solved by a Global Coarse Branch
     operating on the entire frame downsampled to 256x256 with a 2D-FFT bottleneck +
     global statistics (mean/std) affine color calibration.
  2. Fine high-frequency moire & sharp edge detail at native 1024x1024 resolution. Solved
     by a Local Detail Refinement Branch conditioned on the smoothly upsampled coarse delta.

Total parameters: ~210k (~15x smaller than ESDNet's 3.26M).
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import torch
from torch import nn
import torch.nn.functional as F

from spectral_unet import SpatialResBlock, SpectralFFTBlock, count_parameters


class GlobalColorAffine(nn.Module):
    """Predict a residual 3x3 color matrix + 3-channel bias from global image statistics."""

    def __init__(self, feat_channels: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feat_channels * 2 + 6, 64),
            nn.GELU(),
            nn.Linear(64, 12),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, rgb: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        b = rgb.shape[0]
        f_mean = feat.mean(dim=(2, 3))
        f_std = feat.std(dim=(2, 3), unbiased=False)
        r_mean = rgb.mean(dim=(2, 3))
        r_std = rgb.std(dim=(2, 3), unbiased=False)
        stats = torch.cat([f_mean, f_std, r_mean, r_std], dim=1)
        params = self.mlp(stats)
        delta_m = params[:, :9].view(b, 3, 3)
        delta_b = params[:, 9:].view(b, 3, 1, 1)
        eye = torch.eye(3, device=rgb.device, dtype=rgb.dtype).unsqueeze(0)
        mat = eye + 0.25 * delta_m
        flat = rgb.view(b, 3, -1)
        out = torch.bmm(mat, flat).view_as(rgb) + 0.25 * delta_b
        return out


class CoarseGlobalNet(nn.Module):
    """3-scale 2D-FFT U-Net + Global Affine Color Calibration on 256x256 whole-frame view."""

    def __init__(self, base: int = 20, mid: int = 28, bot: int = 36):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(4, base, 3, padding=1, padding_mode="replicate"),
            nn.GELU(),
        )
        self.enc1 = SpatialResBlock(base)
        self.down1 = nn.Sequential(nn.Conv2d(base, mid, 3, stride=2, padding=1, padding_mode="replicate"), nn.GELU())
        self.enc2 = SpatialResBlock(mid)
        self.down2 = nn.Sequential(nn.Conv2d(mid, bot, 3, stride=2, padding=1, padding_mode="replicate"), nn.GELU())
        self.bot = nn.Sequential(SpectralFFTBlock(bot), SpectralFFTBlock(bot))
        self.color_cal = GlobalColorAffine(bot)
        self.up2 = nn.Sequential(nn.Conv2d(bot + mid, mid, 3, padding=1, padding_mode="replicate"), nn.GELU())
        self.dec2 = SpatialResBlock(mid)
        self.up1 = nn.Sequential(nn.Conv2d(mid + base, base, 3, padding=1, padding_mode="replicate"), nn.GELU())
        self.dec1 = SpatialResBlock(base)
        self.tail = nn.Conv2d(base, 3, 3, padding=1, padding_mode="replicate")
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, x_coarse: torch.Tensor) -> torch.Tensor:
        # x_coarse: (B, 4, Hc, Wc) -> RGB + sigma
        rgb = x_coarse[:, :3]
        e1 = self.enc1(self.head(x_coarse))
        e2 = self.enc2(self.down1(e1))
        b = self.bot(self.down2(e2))
        cal_rgb = self.color_cal(rgb, b)
        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(self.up2(torch.cat([u2, e2], dim=1)))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(self.up1(torch.cat([u1, e1], dim=1)))
        return cal_rgb - self.tail(d1)


class LocalDetailNet(nn.Module):
    """Lightweight 2-scale native-resolution refinement branch."""

    def __init__(self, base: int = 16, mid: int = 24):
        super().__init__()
        # Input: [base_hi (3), coarse_delta_hi (3), sigma (1)] = 7 channels
        self.head = nn.Sequential(nn.Conv2d(7, base, 3, padding=1, padding_mode="replicate"), nn.GELU())
        self.enc1 = SpatialResBlock(base)
        self.down1 = nn.Sequential(nn.Conv2d(base, mid, 3, stride=2, padding=1, padding_mode="replicate"), nn.GELU())
        self.bot = nn.Sequential(SpatialResBlock(mid), SpatialResBlock(mid))
        self.up1 = nn.Sequential(nn.Conv2d(mid + base, base, 3, padding=1, padding_mode="replicate"), nn.GELU())
        self.dec1 = SpatialResBlock(base)
        self.tail = nn.Conv2d(base, 3, 3, padding=1, padding_mode="replicate")
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, base_hi: torch.Tensor, delta_hi: torch.Tensor, sigma_hi: torch.Tensor) -> torch.Tensor:
        h, w = base_hi.shape[-2:]
        pad_h = h % 2
        pad_w = w % 2
        inp = torch.cat([base_hi, delta_hi, sigma_hi], dim=1)
        if pad_h or pad_w:
            inp = F.pad(inp, (0, pad_w, 0, pad_h), mode="replicate")
        e1 = self.enc1(self.head(inp))
        b = self.bot(self.down1(e1))
        u1 = F.interpolate(b, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(self.up1(torch.cat([u1, e1], dim=1)))
        res = self.tail(d1)
        if pad_h or pad_w:
            res = res[:, :, :h, :w]
        return base_hi - res


class DualResSpectralNet(nn.Module):
    """End-to-end Dual-Resolution Global-Local Spectral Demoiring Network."""

    def __init__(self, coarse_size: int = 256):
        super().__init__()
        self.coarse_size = coarse_size
        self.coarse = CoarseGlobalNet(base=20, mid=28, bot=36)
        self.local = LocalDetailNet(base=16, mid=24)

    def forward_train(
        self,
        coarse_x: torch.Tensor,
        hi_rgb: torch.Tensor,
        hi_sigma: torch.Tensor,
        boxes_norm: torch.Tensor,
    ):
        """Training forward with exact spatial alignment between whole-frame coarse and native crop.

        boxes_norm: (B, 4) normalized crop coords [y0, x0, y1, x1] in [-1, 1] for grid_sample.
        """
        coarse_pred = self.coarse(coarse_x)
        coarse_delta = coarse_pred - coarse_x[:, :3]

        b, _, ph, pw = hi_rgb.shape
        device, dtype = hi_rgb.device, hi_rgb.dtype
        # Build per-sample sampling grid matching the exact native crop region
        grids = []
        for i in range(b):
            y0, x0, y1, x1 = boxes_norm[i]
            ys = torch.linspace(float(y0), float(y1), ph, device=device, dtype=dtype)
            xs = torch.linspace(float(x0), float(x1), pw, device=device, dtype=dtype)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            grids.append(torch.stack([gx, gy], dim=-1))
        grid = torch.stack(grids, dim=0)
        delta_hi = F.grid_sample(coarse_delta, grid, mode="bilinear", padding_mode="border", align_corners=False)
        base_hi = hi_rgb + delta_hi
        hi_pred = self.local(base_hi, delta_hi, hi_sigma)
        return hi_pred, coarse_pred

    def forward(self, full_x: torch.Tensor) -> torch.Tensor:
        """Full-frame inference forward: full_x has shape (B, 4, H, W)."""
        h, w = full_x.shape[-2:]
        cs = self.coarse_size
        coarse_x = F.interpolate(full_x, size=(cs, cs), mode="area") if (h != cs or w != cs) else full_x
        coarse_pred = self.coarse(coarse_x)
        coarse_delta = coarse_pred - coarse_x[:, :3]
        delta_hi = F.interpolate(coarse_delta, size=(h, w), mode="bilinear", align_corners=False)
        base_hi = full_x[:, :3] + delta_hi
        return self.local(base_hi, delta_hi, full_x[:, 3:4])


def charbonnier_fft_loss(pred: torch.Tensor, target: torch.Tensor, fft_weight: float = 0.08) -> torch.Tensor:
    diff = pred - target
    spatial = torch.sqrt(diff * diff + 1e-6).mean()
    if fft_weight <= 0.0:
        return spatial
    sp_p = torch.fft.rfft2(pred, norm="ortho").abs()
    sp_t = torch.fft.rfft2(target, norm="ortho").abs()
    freq = (sp_p - sp_t).abs().mean()
    return spatial + fft_weight * freq
