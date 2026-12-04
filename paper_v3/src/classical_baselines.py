"""Fair, Val-Calibrated Classical Literature Baselines for Periodic & Moire Interference Removal.

Implements three established signal-processing / variational methods under strict non-strawman tuning:
  1. Wavelet-FFT Spectral Damping (Munch et al., Optics Express 17(10):8567-8591, 2009),
     generalized to multi-orientation 2D wavelet detail subbands (LH, HL, HH across L=4 scales).
  2. VSNR — Variational Stationary Noise Remover (Fehrenbach, Weiss & Escande, SIAM J. Imaging Sci.
     5(3):900-949, 2012), solved via Chambolle-Pock primal-dual optimization on PyTorch CUDA with
     automatic spectral Gabor filter-bank construction.
  3. Windowed 2D Local-STFT Adaptive Median-Ratio Notch Filter (overlapping Hann partition-of-unity
     short-time Fourier transform outlier attenuation).
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, maximum_filter, median_filter


# =============================================================================
# 1. Wavelet-FFT Destriping (Munch et al., Optics Express 2009)
# =============================================================================
def _haar2d_forward(img_hwc: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]]:
    h, w, c = img_hwc.shape
    pad_h = h % 2
    pad_w = w % 2
    x = np.pad(img_hwc, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    a = x[0::2, 0::2, :]
    b = x[0::2, 1::2, :]
    d = x[1::2, 0::2, :]
    e = x[1::2, 1::2, :]
    ll = 0.5 * (a + b + d + e)
    lh = 0.5 * (a - b + d - e)
    hl = 0.5 * (a + b - d - e)
    hh = 0.5 * (a - b - d + e)
    return ll, (lh, hl, hh, (h, w))


def _haar2d_inverse(ll: np.ndarray, details: tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]) -> np.ndarray:
    lh, hl, hh, (orig_h, orig_w) = details
    h2, w2, c = ll.shape
    out = np.empty((h2 * 2, w2 * 2, c), dtype=np.float64)
    out[0::2, 0::2, :] = 0.5 * (ll + lh + hl + hh)
    out[0::2, 1::2, :] = 0.5 * (ll - lh + hl - hh)
    out[1::2, 0::2, :] = 0.5 * (ll + lh - hl - hh)
    out[1::2, 1::2, :] = 0.5 * (ll - lh - hl + hh)
    return out[:orig_h, :orig_w, :]


def _damp_subband_fft(sub: np.ndarray, ratio_thresh: float = 4.8, sigma_notch: float = 1.4) -> np.ndarray:
    """Damp narrowband spectral spikes and axial ridges in a wavelet detail subband."""
    h, w, c = sub.shape
    if min(h, w) < 12:
        return sub
    spec = np.fft.fft2(sub, axes=(0, 1))
    mag = np.abs(spec).mean(axis=2)
    bg = median_filter(mag, size=min(7, max(3, (min(h, w) // 4) | 1)), mode="wrap") + 1e-9
    ratio = mag / bg

    fy = np.fft.fftfreq(h) * h
    fx = np.fft.fftfreq(w) * w
    ky, kx = np.meshgrid(fy, fx, indexing="ij")
    # Protect DC / lowest-frequency structure in each subband
    outliers = (ratio > ratio_thresh) & (np.hypot(ky, kx) > 2.5)
    if not np.any(outliers):
        return sub

    # Smooth soft notch mask in Fourier domain (Munch 2009 Gaussian spectral damping)
    notch = 1.0 - np.clip((ratio - ratio_thresh) / (ratio + 1e-9), 0.0, 0.92) * outliers.astype(np.float64)
    notch = np.minimum(notch, gaussian_filter(notch, sigma=sigma_notch, mode="wrap"))
    notch[0, 0] = 1.0
    filtered = np.real(np.fft.ifft2(spec * notch[:, :, None], axes=(0, 1)))
    return filtered


def wavelet_fft_destripe(
    rgb: np.ndarray, *, levels: int = 4, ratio_thresh: float = 4.8, sigma_notch: float = 1.2
) -> np.ndarray:
    """Multi-scale 2D Wavelet-FFT spectral damping (Munch et al., Optics Express 2009)."""
    cur = np.asarray(rgb, dtype=np.float64)
    pyr = []
    for _ in range(levels):
        if min(cur.shape[:2]) < 16:
            break
        cur, det = _haar2d_forward(cur)
        pyr.append(det)

    for idx in range(len(pyr) - 1, -1, -1):
        lh, hl, hh, orig_hw = pyr[idx]
        lh_f = _damp_subband_fft(lh, ratio_thresh=ratio_thresh, sigma_notch=sigma_notch)
        hl_f = _damp_subband_fft(hl, ratio_thresh=ratio_thresh, sigma_notch=sigma_notch)
        hh_f = _damp_subband_fft(hh, ratio_thresh=ratio_thresh, sigma_notch=sigma_notch)
        cur = _haar2d_inverse(cur, (lh_f, hl_f, hh_f, orig_hw))

    return np.clip(cur, 0.0, 1.0).astype(np.float32)


# =============================================================================
# 2. VSNR — Variational Stationary Noise Remover (Fehrenbach et al., SIIMS 2012)
# =============================================================================
def vsnr_destripe_gpu(
    rgb: np.ndarray,
    *,
    max_filters: int = 5,
    peak_thresh: float = 5.6,
    bandwidth_cycles: float = 3.2,
    alpha_reg: float = 0.08,
    n_iters: int = 50,
    device: str | torch.device = "cuda",
) -> np.ndarray:
    """Chambolle-Pock Primal-Dual VSNR solver on GPU (Fehrenbach et al., SIAM J. Imaging Sci. 2012).

    Minimizes:  || grad(Y - sum_m Psi_m * u_m) ||_{2,1}  +  alpha * sum_m || u_m ||_2^2
    where Psi_m are conjugate-symmetric 2D Fourier Gabor atoms centered at detected spectral peaks.
    """
    arr = np.asarray(rgb, dtype=np.float32)
    h, w, _ = arr.shape
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")

    # Detect spectral interference peaks for Gabor atom placement
    win = np.outer(np.hanning(h), np.hanning(w))
    det = arr - gaussian_filter(arr, sigma=(max(1.5, h / 28.0), max(1.5, w / 28.0), 0.0))
    spec_m = np.abs(np.fft.fft2(det * win[:, :, None], axes=(0, 1))).mean(axis=2)
    med = median_filter(spec_m, size=9, mode="wrap") + 1e-9
    ratio = spec_m / med

    fy = np.fft.fftfreq(h) * h
    fx = np.fft.fftfreq(w) * w
    ky_g, kx_g = np.meshgrid(fy, fx, indexing="ij")
    mask = (ratio > peak_thresh) & (spec_m == maximum_filter(spec_m, size=5, mode="wrap"))
    mask &= (np.hypot(ky_g, kx_g) > 6.0) & ((ky_g > 0) | ((ky_g == 0) & (kx_g > 0)))
    coords = sorted(np.argwhere(mask), key=lambda z: spec_m[z[0], z[1]], reverse=True)[:max_filters]
    if not coords:
        return arr.copy()

    y_t = torch.from_numpy(arr).permute(2, 0, 1).to(dev, dtype=torch.float32)  # (3, H, W)
    ky_t = torch.from_numpy(ky_g).to(dev, dtype=torch.float32)
    kx_t = torch.from_numpy(kx_g).to(dev, dtype=torch.float32)

    # Build real-valued symmetric Fourier transfer functions Psi_hat: (M, H, W)
    psi_hats = []
    for iy, ix in coords:
        cy, cx = float(fy[iy]), float(fx[ix])
        d_pos = ((ky_t - cy) ** 2 + (kx_t - cx) ** 2) / (2.0 * (bandwidth_cycles ** 2))
        d_neg = ((ky_t + cy) ** 2 + (kx_t + cx) ** 2) / (2.0 * (bandwidth_cycles ** 2))
        g_hat = torch.exp(-d_pos) + torch.exp(-d_neg)
        g_hat[0, 0] = 0.0
        g_hat = g_hat / g_hat.max().clamp_min(1e-6)
        psi_hats.append(g_hat)
    psi_stack = torch.stack(psi_hats, dim=0).unsqueeze(1)  # (M, 1, H, W)
    m_cnt = len(psi_hats)

    # Operator norm bound: ||grad||^2 <= 8, ||sum_m Psi_m||^2 <= M -> L^2 <= 8 * M
    op_norm_sq = 8.0 * m_cnt
    tau = 1.0 / math.sqrt(op_norm_sq) * 0.95
    sigma = 1.0 / math.sqrt(op_norm_sq) * 0.95

    u = torch.zeros((m_cnt, 3, h, w), device=dev, dtype=torch.float32)
    u_bar = u.clone()
    px = torch.zeros((3, h, w), device=dev, dtype=torch.float32)
    py = torch.zeros((3, h, w), device=dev, dtype=torch.float32)

    def conv_psi_sum(z_mchw: torch.Tensor) -> torch.Tensor:
        zf = torch.fft.fft2(z_mchw)
        sf = (zf * psi_stack).sum(dim=0)
        return torch.fft.ifft2(sf).real

    def conv_psi_adj(r_chw: torch.Tensor) -> torch.Tensor:
        rf = torch.fft.fft2(r_chw).unsqueeze(0)
        return torch.fft.ifft2(rf * psi_stack).real

    for _ in range(n_iters):
        # Dual update on p = (px, py) approximating TV of restored image X = Y - sum Psi_m * u_bar
        s_bar = conv_psi_sum(u_bar)
        x_bar = y_t - s_bar
        gx = torch.roll(x_bar, -1, dims=2) - x_bar
        gy = torch.roll(x_bar, -1, dims=1) - x_bar
        gx[:, :, -1] = 0.0
        gy[:, -1, :] = 0.0

        px = px + sigma * gx
        py = py + sigma * gy
        norm_p = torch.sqrt(px * px + py * py).clamp_min(1.0)
        px = px / norm_p
        py = py / norm_p

        # Adjoint of (-grad o Psi): div(p) then Psi^*
        div_x = px - torch.roll(px, 1, dims=2)
        div_x[:, :, 0] = px[:, :, 0]
        div_x[:, :, -1] = -px[:, :, -2]
        div_y = py - torch.roll(py, 1, dims=1)
        div_y[:, 0, :] = py[:, 0, :]
        div_y[:, -1, :] = -py[:, -2, :]
        div_p = div_x + div_y  # = -grad^*(p)
        # Since X = Y - Psi(u), K(u) = -grad(Psi(u)), so K^*(p) = -Psi^*(-div(p)) = Psi^*(div_p)
        k_star_p = conv_psi_adj(div_p)

        u_old = u
        # Proximal of (alpha/2)||u||_2^2: u <- (u - tau * K^* p) / (1 + tau * alpha)
        u = (u - tau * k_star_p) / (1.0 + tau * alpha_reg)
        u_bar = 2.0 * u - u_old

    s_est = conv_psi_sum(u)
    restored = torch.clamp(y_t - s_est, 0.0, 1.0).permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
    return restored


# =============================================================================
# 3. Windowed 2D Local-STFT Adaptive Median-Ratio Notch Filter
# =============================================================================
def local_stft_notch_destripe(
    rgb: np.ndarray,
    *,
    win_size: int = 96,
    stride: int = 48,
    ratio_thresh: float = 5.4,
    min_cycles: float = 3.5,
) -> np.ndarray:
    """Overlapping raised-cosine 2D Short-Time Fourier Transform adaptive notch filter."""
    arr = np.asarray(rgb, dtype=np.float64)
    h, w, _ = arr.shape
    t = min(win_size, min(h, w))
    st = min(stride, max(16, t // 2))

    ys = list(range(0, max(1, h - t + 1), st))
    if ys[-1] + t < h:
        ys.append(h - t)
    xs = list(range(0, max(1, w - t + 1), st))
    if xs[-1] + t < w:
        xs.append(w - t)

    wy = np.hanning(t) + 1e-3
    wx = np.hanning(t) + 1e-3
    win2d = wy[:, None] * wx[None, :]
    win3 = win2d[:, :, None]

    fy = np.fft.fftfreq(t) * t
    fx = np.fft.fftfreq(t) * t
    ky, kx = np.meshgrid(fy, fx, indexing="ij")
    rad_ok = np.hypot(ky, kx) >= min_cycles

    acc_img = np.zeros((h, w, 3), dtype=np.float64)
    acc_w = np.zeros((h, w, 1), dtype=np.float64)

    for y0 in ys:
        for x0 in xs:
            patch = arr[y0 : y0 + t, x0 : x0 + t]
            mean_rgb = np.mean(patch, axis=(0, 1), keepdims=True)
            centered = (patch - mean_rgb) * win3
            spec = np.fft.fft2(centered, axes=(0, 1))
            mag = np.abs(spec).mean(axis=2)
            bg = median_filter(mag, size=7, mode="wrap") + 1e-9
            ratio = mag / bg
            outliers = rad_ok & (ratio > ratio_thresh)
            if np.any(outliers):
                atten = np.where(outliers, bg / (mag + 1e-9), 1.0)
                atten = gaussian_filter(atten, sigma=0.65, mode="wrap")
                atten[~rad_ok] = 1.0
                rec = np.real(np.fft.ifft2(spec * atten[:, :, None], axes=(0, 1))) / np.maximum(win3, 1e-3) + mean_rgb
            else:
                rec = patch
            # Synthesis window weights
            acc_img[y0 : y0 + t, x0 : x0 + t] += rec * win3
            acc_w[y0 : y0 + t, x0 : x0 + t] += win3

    out = acc_img / np.maximum(acc_w, 1e-8)
    return np.clip(out, 0.0, 1.0).astype(np.float32)
