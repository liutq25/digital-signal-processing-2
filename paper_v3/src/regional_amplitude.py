"""Attenuate fixed RGB carriers using local least-squares amplitudes."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates


# Use the same positive-amplitude criterion as the quadrant check in GPU VarPro.
GRID = 4
MIN_RELATIVE_GAIN = 0.30
MIN_SUPPORTED_TILES = 12
AMPLITUDE_MODES = ("global", "regional", "supported_global", "supported_regional")


def fit_tile_gains(image: np.ndarray, waves: list[np.ndarray]) -> np.ndarray:
    """Fit one signed scalar per carrier and tile, projecting out an RGB plane.

    Carriers are the actual fitted RGB waves before clipping. A joint fit avoids
    crediting one carrier for another when their frequencies are close locally.
    """
    h, w = image.shape[:2]
    ys = np.linspace(0, h, GRID + 1, dtype=int)
    xs = np.linspace(0, w, GRID + 1, dtype=int)
    gains = np.zeros((GRID, GRID, len(waves)), dtype=np.float64)
    if not waves:
        return gains
    for iy, (y0, y1) in enumerate(zip(ys, ys[1:])):
        for ix, (x0, x1) in enumerate(zip(xs, xs[1:])):
            region = np.s_[y0:y1, x0:x1]
            samples = np.stack([image[region], *(wave[region] for wave in waves)], axis=-1)
            ny, nx = samples.shape[:2]
            y, x = np.mgrid[:ny, :nx]
            plane = np.column_stack((np.ones(ny * nx), y.ravel() / ny, x.ravel() / nx))
            values = samples.reshape(ny * nx, -1).astype(np.float64)
            residual = values - plane @ np.linalg.lstsq(plane, values, rcond=None)[0]
            columns = residual.reshape(-1, 1 + len(waves))
            gains[iy, ix] = np.linalg.lstsq(columns[:, 1:], columns[:, 0], rcond=1e-5)[0]
    return gains


def subtract_components(
    image: np.ndarray, waves: list[np.ndarray], gains: np.ndarray, mode: str
) -> tuple[np.ndarray, list[bool]]:
    """Apply a fixed set of carriers, optionally attenuating them or requiring spatial support."""
    if mode not in AMPLITUDE_MODES:
        raise ValueError(f"Unknown amplitude mode: {mode}")
    if not waves:
        return image.copy(), []
    h, w = image.shape[:2]
    regional = mode in ("regional", "supported_regional")
    if regional:
        # Interpolate between the actual tile centers, including odd image sizes.
        def grid_coordinates(size: int) -> np.ndarray:
            edges = np.linspace(0, size, GRID + 1, dtype=int)
            centers = (edges[:-1] + edges[1:] - 1) / 2
            return np.interp(np.arange(size), centers, np.arange(GRID))

        coords = np.meshgrid(grid_coordinates(h), grid_coordinates(w), indexing="ij")
    supported = (gains >= MIN_RELATIVE_GAIN).sum(axis=(0, 1))
    removed = np.zeros_like(image, dtype=np.float32)
    applied = []
    for j, wave in enumerate(waves):
        keep = mode not in ("supported_global", "supported_regional") or supported[j] >= MIN_SUPPORTED_TILES
        weights = np.clip(gains[:, :, j], 0.0, 1.0)
        keep = bool(keep and (not regional or weights.max() > 0))
        applied.append(keep)
        if keep:
            if regional:
                envelope = map_coordinates(weights, coords, order=1, mode="nearest")
                removed += wave * envelope[:, :, None].astype(np.float32)
            else:
                removed += wave
    if not any(applied):
        return image.copy(), applied
    return np.clip(image - removed, 0.0, 1.0), applied
