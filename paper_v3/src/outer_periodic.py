"""Experimental native 512px context filter for a central 256px output region."""
import cv2
import numpy as np

from paper_v3.src.structured_rank2 import estimate_structured_rank2
from pnp_varpro import _phases_from_peaks


def robust_fit(x, y):
    weights = np.ones((len(x), 1))
    for _ in range(4):
        coef = np.linalg.lstsq(weights*x, weights*y, rcond=None)[0]
        error = np.linalg.norm(y-x@coef, axis=1, keepdims=True)
        weights = np.sqrt(np.minimum(1, max(1/255, 2*np.median(error))/np.maximum(error, 1e-8)))
    return coef


def predict(tile, device):
    """Return float RGB in [0,1] and the number of supported carriers."""
    if tile.shape != (512, 512, 3) or not np.isfinite(tile).all() or tile.min() < 0 or tile.max() > 1:
        raise ValueError("Expected finite 512x512 RGB values in [0,1]")
    _, peaks, _ = estimate_structured_rank2(tile, device=device)
    if len(peaks) != 1:
        return tile.copy(), 0
    phase, = _phases_from_peaks(tile.shape, peaks)
    wave = np.stack([np.cos(phase), np.sin(phase)], axis=-1)
    basis = wave - cv2.GaussianBlur(wave, (0, 0), 6)
    band = tile - cv2.GaussianBlur(tile, (0, 0), 6)
    yy, xx = np.indices(tile.shape[:2])
    radius = np.maximum(abs(xx-255.5), abs(yy-255.5))
    valid = (radius >= 192) & (radius < 235) & np.all((tile > 12/255) & (tile < 243/255), axis=2)
    coefficients = []
    for sector in ((xx<256)&(yy<256), (xx>=256)&(yy<256), (xx<256)&(yy>=256), (xx>=256)&(yy>=256)):
        mask = valid & sector
        if mask.sum() < 256:
            return tile.copy(), 0
        coefficients.append(robust_fit(basis[mask], band[mask]))
    center = np.median(coefficients, axis=0)
    norm = np.linalg.norm(center)
    if norm < 3/255 or max(np.linalg.norm(c-center) for c in coefficients) > 0.65*norm:
        return tile.copy(), 0
    fitted = robust_fit(basis[valid], band[valid])
    return np.clip(tile-wave@fitted, 0, 1).astype(np.float32), 1
