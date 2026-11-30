"""Observed-image-only Fourier interference suppression + pretrained DRUNet CNN."""
from pathlib import Path
import os
# Avoid loading Anaconda's second Intel OpenMP runtime alongside PyTorch on Windows.
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import median_filter, maximum_filter
from third_party.dpir.network_unet import UNetRes

ROOT = Path(__file__).resolve().parent


def suppress_periodic(image, threshold=18.0, max_pairs=6):
    """Detect isolated conjugate FFT peaks; replace only those bins.

    Frequencies are estimated from the observation, never from the clean image.
    Conservative threshold avoids treating ordinary broadband texture as noise.
    Assumes stationary, narrowband interference; off-bin/broad stripes are harder.
    """
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 2 or not np.isfinite(image).all():
        raise ValueError('Expected finite RGB HWC data with height and width >=2')
    if threshold <= 1 or not 0 <= max_pairs <= 20:
        raise ValueError('threshold must exceed 1 and max_pairs must be in [0,20]')
    if max_pairs == 0:
        return image.copy(), []
    h, w, _ = image.shape
    spectrum = np.fft.fft2(image, axes=(0, 1))
    amplitude = np.abs(spectrum).mean(axis=2)
    floor = median_filter(amplitude, size=9, mode='wrap') + 1e-8
    score = amplitude / floor
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    allowed = np.sqrt(fy**2 + fx**2) > 0.035
    candidates = np.argwhere((score > threshold) & allowed &
                             (amplitude == maximum_filter(amplitude, 5, mode='wrap')))
    candidates = sorted(candidates, key=lambda p: score[tuple(p)], reverse=True)
    removed, seen = [], set()
    for y, x in candidates:
        y, x = int(y), int(x)
        if (y, x) in seen:
            continue
        for yy, xx in [(y, x), ((-y) % h, (-x) % w)]:
            # Retain estimated natural-image energy, attenuate the outlier.
            spectrum[yy, xx] *= min(1.0, floor[yy, xx] / amplitude[yy, xx])
            seen.add((yy, xx))
        removed.append({'fy': float(fy[y, 0]), 'fx': float(fx[0, x]),
                        'peak_ratio': float(score[y, x])})
        if len(removed) >= max_pairs:
            break
    return np.fft.ifft2(spectrum, axes=(0, 1)).real.astype(np.float32), removed


def estimate_sigma(image):
    """Robust diagonal Haar high-pass MAD; sigma is normalized to [0,1]."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 2 or not np.isfinite(image).all():
        raise ValueError('Haar MAD needs finite RGB data with height and width >=2')
    h, w = image.shape[:2]
    a = image[:h//2*2, :w//2*2]
    hh = (a[0::2, 0::2] - a[0::2, 1::2] - a[1::2, 0::2] + a[1::2, 1::2]) / 2
    return float(np.median(np.abs(hh - np.median(hh, axis=(0, 1)))) / 0.67448975)


class Restorer:
    def __init__(self, weights=None, device=None, threads=4):
        torch.set_num_threads(threads)
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        path = Path(weights) if weights else ROOT / 'results/checkpoints/drunet_color.pth'
        if not path.exists():
            raise FileNotFoundError(f'{path}: run python download_drunet.py first')
        self.model = UNetRes(in_nc=4, out_nc=3, nc=[64, 128, 256, 512], nb=4,
                             act_mode='R', downsample_mode='strideconv',
                             upsample_mode='convtranspose').to(self.device)
        self.model.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
        self.model.eval().requires_grad_(False)

    @torch.inference_mode()
    def denoise(self, image, sigma=None):
        image = np.asarray(image, dtype=np.float32)
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1 or not np.isfinite(image).all():
            raise ValueError('Expected a finite HWC RGB image')
        sigma = estimate_sigma(image) if sigma is None else float(sigma)
        if not 0 <= sigma <= 1:
            raise ValueError('sigma must be in [0,1] (e.g. 50/255)')
        t = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))[None].to(self.device)
        h, w = t.shape[-2:]
        t = F.pad(t, (0, (-w) % 8, 0, (-h) % 8), mode='replicate')
        t = torch.cat([t, torch.full_like(t[:, :1], sigma)], dim=1)
        out = self.model(t)[0, :, :h, :w].permute(1, 2, 0).cpu().numpy()
        return out.clip(0, 1)

    def restore(self, image, sigma=None, periodic=True, method='bins'):
        if method not in ('bins', 'continuous', 'quadratic', 'robust'):
            raise ValueError('method must be bins, continuous, quadratic, or robust')
        if periodic and method == 'robust':
            from robust_spectral import estimate_interference_robust
            filtered, peaks = estimate_interference_robust(image)
        elif periodic and method in ('continuous', 'quadratic'):
            from spectral_estimation import estimate_interference
            filtered, peaks = estimate_interference(image, phase_order=2 if method=='quadratic' else 1)
        else:
            filtered, peaks = suppress_periodic(image) if periodic else (image, [])
        level = estimate_sigma(filtered) if sigma is None else sigma
        return self.denoise(filtered, level), {'sigma': float(level), 'peaks': peaks,
                                              'method': method if periodic else 'cnn_only'}
