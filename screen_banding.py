"""Estimate weak repeating bands on a user-selected, nominally uniform screen page."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import minimize


LUMA = np.array([.2126, .7152, .0722], np.float32)
HARMONICS = np.arange(1, 5)


@dataclass
class BackgroundGrid:
    step: int
    xy: np.ndarray
    rgb: np.ndarray
    flat: np.ndarray
    fold: np.ndarray


def background_grid(page):
    """Use bright or dark page colors alike. Fit the dominant flat background from training cells."""
    h, w = page.shape[:2]
    step = max(4, int(np.ceil(max(w, h)/150)))
    ny, nx = h//step, w//step
    samples = (page[:ny*step, :nx*step].reshape(ny, step, nx, step, 3)
               .transpose(0, 2, 1, 3, 4).reshape(ny, nx, step*step, 3) * 255)
    y, x = np.mgrid[:ny, :nx]
    x, y = (step*x + (step-1)/2)/w, (step*y + (step-1)/2)/h
    # Whole spatial blocks, not interleaved pixels. Fold 3 gates the estimate;
    # fold 4 supplies an untouched measurement region in the case study.
    fold = (np.floor(8*x).astype(int) + 2*np.floor(6*y).astype(int)) % 5
    low, high = np.percentile(samples @ LUMA, [10, 90], axis=2)
    flat = high-low <= 6.
    rgb = samples.mean(axis=2)
    training = flat & (fold < 3)
    if np.any(training):
        dominant = np.median(rgb[training], axis=0)
        flat &= np.max(np.abs(rgb-dominant), axis=2) <= 48.
    return BackgroundGrid(step, np.stack((x-.5, y-.5), axis=2), rgb, flat, fold)


def trend(xy):
    x, y = xy.T
    return np.column_stack((np.ones_like(x), x, y, x*x, x*y, y*y))


def waves(xy, frequency):
    angles = 2*np.pi*(xy @ frequency)[:, None]*HARMONICS
    return np.column_stack((np.cos(angles), np.sin(angles)))


def fit_frequency(frequency, xy, background, values):
    periodic = waves(xy, frequency)
    design = np.column_stack((background, periodic))
    coefficient = np.linalg.lstsq(design, values, rcond=None)[0]
    error = design @ coefficient - values
    cosine, sine = np.split(periodic, 2, axis=1)
    a, b = np.split(coefficient[background.shape[1]:], 2, axis=0)
    slope = 2*np.pi*((cosine*HARMONICS) @ b - (sine*HARMONICS) @ a)
    gradient = (2/error.size) * (xy.T @ np.sum(error*slope, axis=1))
    return float(np.mean(error**2)), gradient


def frequency_candidates(grid, train, trend_coefficient, width, height):
    ny, nx = grid.flat.shape
    residual = np.zeros_like(grid.rgb, dtype=float)
    residual[train] = grid.rgb[train] - trend(grid.xy[train]) @ trend_coefficient
    window = np.outer(np.hanning(ny), np.hanning(nx))
    shape = (4*ny, 4*nx)
    spectrum = np.fft.rfft2(residual*window[:, :, None], s=shape, axes=(0, 1))
    power = np.mean(np.abs(spectrum)**2, axis=2)
    fx = np.fft.rfftfreq(shape[1], d=grid.step/width)
    fy = np.fft.fftfreq(shape[0], d=grid.step/height)
    radius = np.hypot(fx[None, :], fy[:, None])
    mask = (radius >= 2.75) & (radius <= min(24., .35*min(ny, nx)))
    mask &= (fx[None, :] > 0) | (fy[:, None] > 0)
    local_max = mask & (power == maximum_filter(power, size=7, mode="nearest"))
    peaks = sorted(np.argwhere(local_max), key=lambda ij: power[tuple(ij)], reverse=True)
    return [np.array([fx[j], fy[i]]) for i, j in peaks[:3]]


def fit_background(grid, width, height):
    train, valid = grid.flat & (grid.fold < 3), grid.flat & (grid.fold == 3)
    info = dict(accepted=False, fit_cells=int(train.sum()), validation_cells=int(valid.sum()),
                step=grid.step)
    if (min(grid.flat.shape) < 16 or train.sum() < 160 or valid.sum() < 60
            or train.sum() < .35*(grid.fold < 3).sum()):
        return None, dict(info, reason="insufficient flat background")
    xy, values = grid.xy[train], grid.rgb[train]
    linear = trend(xy)
    polynomial = np.linalg.lstsq(linear, values, rcond=None)[0]
    seeds = frequency_candidates(grid, train, polynomial, width, height)
    if not seeds:
        return None, dict(info, reason="no spectral candidate")
    sample = np.linspace(0, len(xy)-1, min(2400, len(xy)), dtype=int)
    best_loss, frequency = np.inf, None
    for seed in seeds:
        result = minimize(fit_frequency, seed, args=(xy[sample], linear[sample], values[sample]),
                          method="L-BFGS-B", jac=True, bounds=[(v-.7, v+.7) for v in seed],
                          options={"maxiter": 25, "ftol": 1e-10})
        if 2.65 <= np.linalg.norm(result.x) <= 25 and result.fun < best_loss:
            best_loss, frequency = result.fun, result.x
    if frequency is None:
        return None, dict(info, reason="no repeating candidate in range")
    coeff = np.linalg.lstsq(np.column_stack((linear, waves(xy, frequency))), values, rcond=None)[0]
    vxy, target = grid.xy[valid], grid.rgb[valid]
    vtrend = trend(vxy)
    simple_error = (target - vtrend @ polynomial)**2
    band_error = (target - vtrend @ coeff[:6] - waves(vxy, frequency) @ coeff[6:])**2
    gains = np.mean(simple_error-band_error, axis=1)
    block = (vxy[:, 0] >= 0).astype(int) + 2*(vxy[:, 1] >= 0)
    quadrants = [float(gains[block == i].mean()) if (block == i).sum() >= 8 else None for i in range(4)]
    fundamental = float(np.sqrt(np.mean(coeff[6]**2+coeff[6+len(HARMONICS)]**2)/2))
    gain = float(gains.mean())
    cycles_per_pixel = np.linalg.norm(frequency/[width, height])
    info.update(frequency_xy=frequency.tolist(), period_pixels=float(1/cycles_per_pixel),
                fundamental_rms_8bit=fundamental, validation_gain_8bit_squared=gain,
                validation_baseline_mse=float(simple_error.mean()), quadrant_gains=quadrants)
    if (fundamental < .65 or gain < max(.45, .16*simple_error.mean())
            or any(v is None for v in quadrants) or sum(v > .12 for v in quadrants) < 3
            or min(quadrants) < -.35):
        return None, dict(info, reason="periodic estimate did not predict validation blocks")
    return (frequency, coeff), dict(info, accepted=True, reason="validated repeating background",
                                    trend_rgb=coeff[:6].tolist(), harmonic_rgb=coeff[6:].tolist())


def remove_page_bands(page):
    """Return corrected RGB, the soft background mask and the blind fit record."""
    h, w = page.shape[:2]
    if min(h, w) < 96 or min(h, w)//max(4, int(np.ceil(max(w, h)/150))) < 16:
        return page, None, dict(accepted=False, reason="page too small for repeated spatial blocks")
    fitted, info = fit_background(background_grid(page), w, h)
    if fitted is None:
        return page, None, info
    frequency, coeff = fitted
    x = (np.arange(w, dtype=np.float32)/w-.5)[None, :]
    y = (np.arange(h, dtype=np.float32)/h-.5)[:, None]
    p = coeff[:6].astype(np.float32)
    xx, yy = x[:, :, None], y[:, :, None]
    background = p[0]+xx*p[1]+yy*p[2]+xx*xx*p[3]+xx*yy*p[4]+yy*yy*p[5]
    distance = np.max(np.abs(255*page-background), axis=2)
    foreground = cv2.dilate((distance > 30).astype(np.uint8),
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    weight = np.clip(cv2.distanceTransform(1-foreground, cv2.DIST_L2, 3)/4, 0, 1)
    weight *= np.clip((30-distance)/18, 0, 1)
    # Feather all four sides so a manually chosen rectangle cannot leave a hard seam.
    rim_x = np.minimum(np.arange(w), np.arange(w)[::-1])
    rim_y = np.minimum(np.arange(h), np.arange(h)[::-1])
    weight *= np.minimum(1, np.minimum(rim_y[:, None], rim_x[None, :])/12)
    phase = (2*np.pi*(frequency[0]*x+frequency[1]*y)).astype(np.float32)
    signal = np.zeros_like(page)
    for j, harmonic in enumerate(HARMONICS):
        signal += np.cos(harmonic*phase)[:, :, None]*coeff[6+j].astype(np.float32)
        signal += np.sin(harmonic*phase)[:, :, None]*coeff[6+len(HARMONICS)+j].astype(np.float32)
    filtered = (page - weight[:, :, None]*np.clip(signal, -12, 12)/255).clip(0, 1)
    info.update(harmonics=len(HARMONICS), background_weight_mean=float(weight.mean()))
    return filtered, weight, info
