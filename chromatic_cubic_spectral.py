"""Rank-2 Chromatic-Gated Unified Quadratic + Cubic Blind Color-Stripe Estimator.

Physical principle:
  For any fitted spatial frequency component k with 2x3 cos/sin RGB coefficient
  matrix C_k = [c_cos; c_sin]:
  1. Achromatic repeating textures (brick, printed page, monochrome grids) have
     nearly zero chromatic energy ratio: MSE(chroma) / MSE(total) << 0.10.
  2. Colored Lambertian periodic surfaces (albedo * shading(x, y), e.g., colored
     building facades/blinds) have nonzero chromaticity but collinear RGB cos/sin
     vectors: rank(C_k) = 1, so sigma_2(C_k) / sigma_1(C_k) ~ 0.
  3. Chromatic periodic interference with inter-channel phase shift (Bayer/RGB
     subpixel moire, phase-shifted color stripes) spans a 2D subspace in RGB:
     rank(C_k) = 2, giving sigma_2(C_k) / sigma_1(C_k) >> 0.

Applying both gates per component across BOTH quadratic and cubic branches
eliminates false positives on achromatic AND colored repeating architectural
surfaces while preserving blind recovery of 2nd- and 3rd-order color stripes.
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
from scipy.ndimage import gaussian_filter

from cubic_spectral import (
    KEYS as CUBIC_KEYS,
    basis as cubic_basis,
    canonical as cubic_canonical,
    candidates as cubic_candidates,
    coordinates as cubic_coordinates,
    fit_components as cubic_fit_components,
    project as cubic_project,
)
from joint_spectral import _basis as quad_basis, estimate_interference_joint


def component_spectral_gates(wave_rgb: np.ndarray, c_pair: np.ndarray):
    """Return (total_mse, chroma_mse, chroma_ratio, rank2_ratio) for one component."""
    total_mse = float(np.mean(wave_rgb ** 2))
    if total_mse <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    chroma = wave_rgb - wave_rgb.mean(axis=1, keepdims=True)
    chroma_mse = float(np.mean(chroma ** 2))
    chroma_ratio = chroma_mse / total_mse
    sv = np.linalg.svd(c_pair, compute_uv=False)
    rank2_ratio = float(sv[1] / (sv[0] + 1e-12)) if len(sv) >= 2 else 0.0
    return total_mse, chroma_mse, chroma_ratio, rank2_ratio


def _passes_color_physics(
    wave_rgb: np.ndarray,
    c_pair: np.ndarray,
    protect_achromatic: bool,
    min_chroma_mse: float,
    min_chroma_ratio: float,
    min_rank2_ratio: float,
) -> tuple[bool, str]:
    tot_e, ch_e, ch_r, r2_r = component_spectral_gates(wave_rgb, c_pair)
    if protect_achromatic and ch_e < max(min_chroma_mse, min_chroma_ratio * tot_e):
        return False, "achromatic"
    if min_rank2_ratio > 0.0 and r2_r < min_rank2_ratio:
        return False, "rank1_surface"
    return True, "accepted"


def filter_quadratic_components(
    image: np.ndarray,
    old_output: np.ndarray,
    old_peaks: list,
    protect_achromatic: bool = True,
    min_chroma_mse: float = 0.00025,
    min_chroma_ratio: float = 0.10,
    min_rank2_ratio: float = 0.12,
):
    """Gate each quadratic component individually using chromaticity + Rank-2 phase disparity."""
    if not old_peaks:
        return image.astype(np.float32), [], dict(kept=0, rejected_achromatic=0, rejected_rank1=0)

    rgb = np.asarray(image, dtype=np.float64)
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    y, x = yy.ravel() / h - 0.5, xx.ravel() / w - 0.5
    features = np.column_stack([y, x, y * y, x * x, x * y])
    plane = np.column_stack([np.ones(h * w), x, y])
    params = np.array(
        [[p[k] for k in ("ky", "kx", "qyy", "qxx", "qxy")] for p in old_peaks],
        dtype=np.float64,
    ).reshape(-1, 5)
    basis = quad_basis(features, plane, params)
    weights = (np.hanning(h)[:, None] * np.hanning(w)[None, :]).ravel()
    gram = basis.T @ (weights[:, None] * basis) + 1e-10 * np.eye(basis.shape[1])
    removed = (rgb - np.asarray(old_output, dtype=np.float64)).reshape(-1, 3)
    coeff = np.linalg.solve(gram, basis.T @ (weights[:, None] * removed))

    kept_indices = []
    rej_achrom = 0
    rej_rank1 = 0
    for j in range(len(old_peaks)):
        pair = slice(3 + 2 * j, 3 + 2 * j + 2)
        c_pair = coeff[pair]
        wave = basis[:, pair] @ c_pair
        ok, reason = _passes_color_physics(
            wave, c_pair, protect_achromatic, min_chroma_mse, min_chroma_ratio, min_rank2_ratio
        )
        if ok:
            kept_indices.append(j)
        elif reason == "achromatic":
            rej_achrom += 1
        else:
            rej_rank1 += 1

    gate_info = dict(kept=len(kept_indices), rejected_achromatic=rej_achrom, rejected_rank1=rej_rank1)
    if len(kept_indices) == len(old_peaks):
        return old_output.astype(np.float32), old_peaks, gate_info
    if not kept_indices:
        return image.astype(np.float32), [], gate_info

    kept_params = params[kept_indices]
    kept_basis = quad_basis(features, plane, kept_params)
    kept_gram = kept_basis.T @ (weights[:, None] * kept_basis) + 1e-10 * np.eye(kept_basis.shape[1])
    flat_rgb = rgb.reshape(-1, 3)
    kept_coeff = np.linalg.solve(kept_gram, kept_basis.T @ (weights[:, None] * flat_rgb))
    interference = (kept_basis[:, 3:] @ kept_coeff[3:]).reshape(h, w, 3)
    filtered = (rgb - interference).astype(np.float32)
    kept_peaks = [old_peaks[j] for j in kept_indices]
    return filtered, kept_peaks, gate_info


def _cubic_quality_gated(
    features,
    detail,
    blocks,
    parameters,
    coeff,
    baseline_error,
    protect_achromatic: bool,
    min_chroma_mse: float,
    min_chroma_ratio: float,
    min_rank2_ratio: float,
):
    waves = cubic_basis(features, parameters)
    pred = waves @ coeff
    improvement = baseline_error - np.mean((detail - pred) ** 2, axis=1)
    gain = float(improvement.mean())
    regions = [float(improvement[blocks == i].mean()) for i in range(4)]
    if gain < max(0.00055, 0.035 * baseline_error.mean()) or sum(v > 0.0001 for v in regions) < 3:
        return None
    if min(regions) < -0.0007 or np.max(np.abs(cubic_canonical(parameters)[:, 5:])) < 2.5:
        return None

    for j in range(len(parameters)):
        pair = slice(2 * j, 2 * j + 2)
        c_pair = coeff[pair]
        comp_wave = waves[:, pair] @ c_pair
        ok, _ = _passes_color_physics(
            comp_wave, c_pair, protect_achromatic, min_chroma_mse, min_chroma_ratio, min_rank2_ratio
        )
        if not ok:
            return None
        isolated = detail - pred + comp_wave
        reference = c_pair.ravel()
        norm = np.linalg.norm(reference)
        if norm < 0.052:
            return None
        agrees = 0
        for i in range(4):
            region = blocks == i
            local = np.linalg.lstsq(waves[region, pair], isolated[region], rcond=None)[0].ravel()
            direction = local @ reference / (np.linalg.norm(local) * norm + 1e-12)
            strength = local @ reference / (norm ** 2 + 1e-12)
            agrees += int(direction > 0.72 and strength > 0.32)
        if agrees < 3:
            return None
    return dict(validation_mse_gain=gain, quadrant_gains=regions)


def extend_cubic_gated(
    image: np.ndarray,
    quad_output: np.ndarray,
    quad_peaks: list,
    protect_achromatic: bool = True,
    min_chroma_mse: float = 0.00025,
    min_chroma_ratio: float = 0.10,
    min_rank2_ratio: float = 0.12,
):
    """Cubic variable-projection extension with per-component chromaticity + Rank-2 gating."""
    rgb = np.asarray(image, dtype=np.float64)
    h, w = rgb.shape[:2]
    fallback = (
        quad_output,
        quad_peaks,
        dict(selected="quadratic" if quad_peaks else "bypass", validation_mse_gain=0.0),
    )
    if min(h, w) < 32:
        return fallback

    yy, xx = np.mgrid[:h, :w]
    y, x = yy.ravel() / h - 0.5, xx.ravel() / w - 0.5
    features = cubic_coordinates(y, x)
    window = np.outer(np.hanning(h), np.hanning(w))
    detail = (rgb - gaussian_filter(rgb, sigma=(max(1, h / 30), max(1, w / 30), 0))).reshape(-1, 3)
    ids = np.random.default_rng(2361).permutation(h * w)
    n = min(5000, len(ids) // 2)
    train, valid = ids[:n], ids[n : n + min(8000, len(ids) - n)]
    fit_x, fit_y = features[train], detail[train]
    central = np.exp(-0.5 * ((x[train] / 0.21) ** 2 + (y[train] / 0.21) ** 2))
    weight = 0.40 + 0.60 * window.ravel()[train]
    quad_removed = (rgb - np.asarray(quad_output, dtype=np.float64)).reshape(-1, 3)[valid]
    baseline_error = np.mean((detail[valid] - quad_removed) ** 2, axis=1)
    blocks = 2 * (y[valid] >= 0).astype(int) + (x[valid] >= 0)

    params = np.empty((0, len(CUBIC_KEYS)))
    residual = detail
    loss = float(np.average(np.mean(fit_y ** 2, axis=1), weights=weight))
    best_gain = 0.0
    best = None

    for _ in range(4):
        accepted = False
        for center in cubic_candidates(residual.reshape(h, w, 3), window):
            initial = np.vstack((params, np.r_[center, np.zeros(7)]))
            proposed = cubic_fit_components(fit_x, fit_y, (central, weight), initial)
            p = cubic_canonical(proposed)
            if len(p) > 1:
                a, b = np.triu_indices(len(p), 1)
                distance = np.minimum(
                    np.linalg.norm(p[a, :2] - p[b, :2], axis=1),
                    np.linalg.norm(p[a, :2] + p[b, :2], axis=1),
                )
                if distance.min() < 0.45:
                    continue
            design, coeff = cubic_project(fit_x, fit_y, weight, proposed)
            new_loss = float(np.average(np.mean((fit_y - design @ coeff) ** 2, axis=1), weights=weight))
            if loss - new_loss < 0.00056 or np.linalg.cond(design) > 160:
                continue
            # Reject individual Rank-1/achromatic components immediately so they do not pollute the model
            last_pair = slice(2 * (len(proposed) - 1), 2 * len(proposed))
            last_wave = design[:, last_pair] @ coeff[last_pair]
            ok_last, _ = _passes_color_physics(
                last_wave,
                coeff[last_pair],
                protect_achromatic,
                min_chroma_mse,
                min_chroma_ratio,
                min_rank2_ratio,
            )
            if not ok_last:
                continue

            params, loss = proposed, new_loss
            residual = detail - cubic_basis(features, params) @ coeff
            accepted = True
            info = _cubic_quality_gated(
                features[valid],
                detail[valid],
                blocks,
                params,
                coeff,
                baseline_error,
                protect_achromatic,
                min_chroma_mse,
                min_chroma_ratio,
                min_rank2_ratio,
            )
            if info and info["validation_mse_gain"] > best_gain:
                best_gain = info["validation_mse_gain"]
                best = params.copy(), coeff.copy(), info
            break
        if not accepted:
            break

    if best is None:
        return fallback
    params, coeff, info = best
    final = rgb.reshape(-1, 3) - cubic_basis(features, params) @ coeff
    peaks = []
    for j, p in enumerate(cubic_canonical(params)):
        c_pair = coeff[2 * j : 2 * j + 2]
        sv = np.linalg.svd(c_pair, compute_uv=False)
        peaks.append(
            dict(
                **dict(zip(CUBIC_KEYS, p.tolist())),
                fy=float(p[0] / h),
                fx=float(p[1] / w),
                amplitude_rgb=np.hypot(c_pair[0], c_pair[1]).tolist(),
                rank2_ratio=float(sv[1] / (sv[0] + 1e-12)),
            )
        )
    return final.reshape(h, w, 3).astype("float32"), peaks, dict(selected="cubic", **info)


def estimate_chromatic_cubic(
    image: np.ndarray,
    protect_achromatic: bool = True,
    min_chroma_mse: float = 0.00025,
    min_chroma_ratio: float = 0.10,
    min_rank2_ratio: float = 0.12,
):
    """Unified Rank-2 + chromaticity-gated blind 2nd/3rd-order color-stripe estimator."""
    raw_quad, raw_peaks = estimate_interference_joint(image)
    quad_out, quad_peaks, gate_info = filter_quadratic_components(
        image,
        raw_quad,
        raw_peaks,
        protect_achromatic=protect_achromatic,
        min_chroma_mse=min_chroma_mse,
        min_chroma_ratio=min_chroma_ratio,
        min_rank2_ratio=min_rank2_ratio,
    )
    final_out, final_peaks, decision = extend_cubic_gated(
        image,
        quad_out,
        quad_peaks,
        protect_achromatic=protect_achromatic,
        min_chroma_mse=min_chroma_mse,
        min_chroma_ratio=min_chroma_ratio,
        min_rank2_ratio=min_rank2_ratio,
    )
    decision = dict(decision, quadratic_gate=gate_info)
    return final_out, final_peaks, decision
