"""Coherent Lock-in Envelope Demodulation + Rank-2 Chromatic-Gated Cubic Blind Stripe Estimator.

Combines three orthogonal DSP principles:
  1. Variable-projection 2nd/3rd-order polynomial phase estimation in centered
     normalized coordinates (y/H - 0.5, x/W - 0.5), providing scale invariance.
  2. Dual physical color-rank gating (chromatic energy + Rank-2 singular value ratio)
     separating Lambertian periodic surfaces (rank 1) from phase-shifted color
     interference (rank 2).
  3. Checkerboard cross-validated coherent lock-in demodulation: estimates a smooth
     scalar spatial envelope delta E_k(y, x) per component on even pixels and accepts
     it strictly when held-out odd-pixel residual energy decreases, recovering
     variable-amplitude stripes (QV/CV) without overfitting noise or constant stripes.
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
from scipy.ndimage import gaussian_filter

from chromatic_cubic_spectral import estimate_chromatic_cubic


def _component_waveforms(image_shape, peaks, removed_total):
    """Reconstruct per-component constant-amplitude RGB waveforms u_k(y, x)."""
    h, w = image_shape[:2]
    yy, xx = np.mgrid[:h, :w]
    y, x = yy.ravel() / h - 0.5, xx.ravel() / w - 0.5
    cols = []
    for p in peaks:
        ph = 2.0 * np.pi * (
            p["ky"] * y
            + p["kx"] * x
            + p.get("qyy", 0.0) * y * y
            + p.get("qxx", 0.0) * x * x
            + p.get("qxy", 0.0) * x * y
            + p.get("cyyy", 0.0) * (y ** 3)
            + p.get("cxxx", 0.0) * (x ** 3)
            + p.get("cyyx", 0.0) * (y * y * x)
            + p.get("cyxx", 0.0) * (y * x * x)
        )
        cols.append(np.cos(ph))
        cols.append(np.sin(ph))
    waves = np.column_stack(cols)
    weights = (np.hanning(h)[:, None] * np.hanning(w)[None, :]).ravel()
    gram = waves.T @ (weights[:, None] * waves) + 1e-8 * np.eye(waves.shape[1])
    coeff = np.linalg.solve(gram, waves.T @ (weights[:, None] * removed_total.reshape(-1, 3)))
    unit_waves = []
    for j in range(len(peaks)):
        pair = slice(2 * j, 2 * j + 2)
        u_k = (waves[:, pair] @ coeff[pair]).reshape(h, w, 3)
        unit_waves.append(u_k)
    return unit_waves


def coherent_envelope_demodulate(
    image: np.ndarray,
    const_filtered: np.ndarray,
    peaks: list,
    sigma_frac: float = 0.09,
    min_rel_gain: float = 0.008,
    min_abs_gain: float = 1.5e-4,
    passes: int = 2,
):
    """Refine variable-amplitude stripes via checkerboard-validated coherent lock-in demodulation.

    For each fitted component u_k(y, x), solves local scalar modulation delta_k(y, x)
    on even pixels via normalized Gaussian baseband filtering and validates MSE reduction
    on strictly disjoint odd pixels before applying the full-grid baseband envelope.
    """
    if not peaks:
        return const_filtered.astype(np.float32), dict(applied=False, components_refined=0, odd_mse_gain=0.0)

    rgb = np.asarray(image, dtype=np.float64)
    current = np.asarray(const_filtered, dtype=np.float64).copy()
    h, w = rgb.shape[:2]
    removed_const = rgb - current
    unit_waves = _component_waveforms((h, w), peaks, removed_const)

    # Checkerboard disjoint masks (even pixels fit, odd pixels validate)
    yy, xx = np.mgrid[:h, :w]
    even = ((yy + xx) & 1) == 0
    odd = ~even
    even_f = even.astype(np.float64)

    sigma_env = max(4.0, sigma_frac * min(h, w))
    # Detail filter removes slow image illumination so low-frequency image shading doesn't alias into baseband
    sigma_hp = max(1.5, min(h, w) / 28.0)

    total_odd_gain = 0.0
    refined_mask = [False] * len(peaks)
    envelopes_accum = [np.zeros((h, w), dtype=np.float64) for _ in peaks]

    for _ in range(passes):
        any_update = False
        detail = current - gaussian_filter(current, sigma=(sigma_hp, sigma_hp, 0.0))
        base_odd_mse = float(np.mean(detail[odd] ** 2))
        if base_odd_mse <= 1e-10:
            break
        for j, u_k in enumerate(unit_waves):
            u_sq = np.sum(u_k * u_k, axis=2)  # (h, w)
            if float(np.mean(u_sq)) < 1e-6:
                continue
            inner = np.sum(detail * u_k, axis=2)  # matched-filter demodulation

            # Fit baseband envelope strictly on EVEN pixels
            num_even = gaussian_filter(inner * even_f, sigma=sigma_env)
            den_even = gaussian_filter(u_sq * even_f, sigma=sigma_env) + 1e-6
            delta_even = num_even / den_even
            # Clamp total multiplier (1 + accum + delta) into physical range [0.0, 2.5]
            delta_even = np.clip(envelopes_accum[j] + delta_even, -1.0, 1.5) - envelopes_accum[j]

            # Validate strictly on DISJOINT ODD pixels
            pred_odd = delta_even[odd, None] * u_k[odd]
            new_odd_mse = float(np.mean((detail[odd] - pred_odd) ** 2))
            odd_gain = base_odd_mse - new_odd_mse
            if odd_gain >= max(min_abs_gain, min_rel_gain * base_odd_mse):
                # Re-estimate on full grid for minimum variance now that envelope modulation is confirmed
                num_full = gaussian_filter(inner, sigma=sigma_env)
                den_full = gaussian_filter(u_sq, sigma=sigma_env) + 1e-6
                delta_full = np.clip(envelopes_accum[j] + num_full / den_full, -1.0, 1.5) - envelopes_accum[j]
                current -= delta_full[:, :, None] * u_k
                detail -= delta_full[:, :, None] * u_k
                envelopes_accum[j] += delta_full
                base_odd_mse = float(np.mean(detail[odd] ** 2))
                total_odd_gain += odd_gain
                refined_mask[j] = True
                any_update = True
        if not any_update:
            break

    info = dict(
        applied=any(refined_mask),
        components_refined=int(sum(refined_mask)),
        odd_mse_gain=float(total_odd_gain),
        sigma_env=float(sigma_env),
    )
    return current.astype(np.float32), info


def estimate_demod_chromatic_cubic(
    image: np.ndarray,
    protect_achromatic: bool = True,
    min_chroma_mse: float = 0.00025,
    min_chroma_ratio: float = 0.10,
    min_rank2_ratio: float = 0.06,
    enable_demod: bool = True,
    sigma_frac: float = 0.09,
):
    """Unified Rank-2 Chromatic-Gated Cubic DSP + Checkerboard-Validated Lock-in Demodulation."""
    const_out, peaks, decision = estimate_chromatic_cubic(
        image,
        protect_achromatic=protect_achromatic,
        min_chroma_mse=min_chroma_mse,
        min_chroma_ratio=min_chroma_ratio,
        min_rank2_ratio=min_rank2_ratio,
    )
    if enable_demod and peaks:
        final_out, demod_info = coherent_envelope_demodulate(
            image, const_out, peaks, sigma_frac=sigma_frac
        )
    else:
        final_out = const_out
        demod_info = dict(applied=False, components_refined=0, odd_mse_gain=0.0)
    decision = dict(decision, envelope_demod=demod_info)
    return final_out, peaks, decision
