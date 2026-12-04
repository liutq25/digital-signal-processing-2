"""Direction 2: Tiled Local-Polynomial Chromatic Rank-2 VarPro + Complex I/Q Demodulation.

Extends global 2nd/3rd-order polynomial phase Variable Projection to strongly curved,
non-polynomial chromatic moire (e.g., 4th-order quartic + sinusoidal phase warps where
global cubic VarPro fails to lock) via overlapping local-polynomial tiles blended by a
2D raised-cosine Hann partition of unity.

Each tile independently enforces:
  1. Chromatic-energy and Lambertian Rank-2 singular-value-ratio gating (preventing
     false subtraction on bricks, printed pages, and architectural facades);
  2. Checkerboard cross-validated Complex (In-Phase + Quadrature) Lock-in Demodulation
     (tracking residual local amplitude and phase curvature inside each tile).
  3. Optional strict luminance preservation (projecting removed interference onto the
     orthonormal opponent-chroma subspace O1, O2 so luminance Y is 100% untouched).
"""
from __future__ import annotations

import numpy as np

from chromatic_cubic_spectral import estimate_chromatic_cubic
from pnp_varpro import complex_iq_demodulate


_OPP_M = np.array(
    [
        [1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)],
        [1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0), 0.0],
        [1.0 / np.sqrt(6.0), 1.0 / np.sqrt(6.0), -2.0 / np.sqrt(6.0)],
    ],
    dtype=np.float64,
)
_OPP_INV = _OPP_M.T


def rgb_to_opp(rgb: np.ndarray) -> np.ndarray:
    return np.tensordot(rgb.astype(np.float64), _OPP_M.T, axes=1)


def opp_to_rgb(opp: np.ndarray) -> np.ndarray:
    return np.tensordot(opp, _OPP_INV.T, axes=1)


def estimate_tiled_curved_chromatic(
    rgb: np.ndarray,
    *,
    tile: int = 128,
    stride: int = 64,
    min_rank2_ratio: float = 0.10,
    min_chroma_mse: float = 0.00025,
    min_chroma_ratio: float = 0.12,
    enable_iq: bool = True,
    sigma_frac: float = 0.14,
    preserve_luma: bool = False,
) -> tuple[np.ndarray, dict]:
    """Suppress strongly curved non-polynomial chromatic moire via local-polynomial tiles.

    Args:
        rgb: Float32/float64 HWC RGB image in [0, 1].
        tile: Square local-polynomial tile size in pixels (default 128).
        stride: Overlap stride in pixels (default 64, 50% overlap).
        min_rank2_ratio: Per-tile Lambertian Rank-2 singular value ratio threshold.
        min_chroma_mse: Per-tile minimum chromatic MSE threshold.
        min_chroma_ratio: Per-tile minimum chroma-to-total energy ratio.
        enable_iq: Refine each active tile with 2-DOF Complex I/Q Lock-in demodulation.
        sigma_frac: Baseband smoothing fraction inside each tile.
        preserve_luma: If True, project removed interference strictly onto opponent
            chroma (O1, O2) so luminance channel Y remains identically unchanged.

    Returns:
        (filtered_rgb_float32, info_dict)
    """
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3 or not np.isfinite(arr).all():
        raise ValueError("Input must be a finite HWC RGB array")
    h, w, _ = arr.shape
    if min(h, w) < 48:
        return arr.copy(), dict(accepted=False, reason="image_too_small", active_tiles=0, total_tiles=0)

    t = min(tile, min(h, w))
    st = min(stride, max(32, t // 2))
    ys = list(range(0, max(1, h - t + 1), st))
    if ys[-1] + t < h:
        ys.append(h - t)
    xs = list(range(0, max(1, w - t + 1), st))
    if xs[-1] + t < w:
        xs.append(w - t)

    # Raised-cosine Hann blending window (smooth partition of unity across overlaps)
    wy = np.hanning(t) + 1e-3
    wx = np.hanning(t) + 1e-3
    win2d = (wy[:, None] * wx[None, :])[:, :, None].astype(np.float64)

    accum_s = np.zeros((h, w, 3), dtype=np.float64)
    accum_w = np.zeros((h, w, 1), dtype=np.float64)
    active_tiles = 0
    total_peaks = 0
    iq_refined_tiles = 0

    for y0 in ys:
        for x0 in xs:
            patch = arr[y0 : y0 + t, x0 : x0 + t]
            const_p, pks, _ = estimate_chromatic_cubic(
                patch,
                protect_achromatic=True,
                min_chroma_mse=min_chroma_mse,
                min_chroma_ratio=min_chroma_ratio,
                min_rank2_ratio=min_rank2_ratio,
            )
            s_p = (patch - const_p).astype(np.float64)
            if pks:
                active_tiles += 1
                total_peaks += len(pks)
                if enable_iq:
                    s_iq, iq_inf = complex_iq_demodulate(
                        patch,
                        s_p.astype(np.float32),
                        pks,
                        sigma_frac=sigma_frac,
                        passes=2,
                        use_hp=True,
                    )
                    s_p = s_iq.astype(np.float64)
                    if iq_inf.get("applied"):
                        iq_refined_tiles += 1
            accum_s[y0 : y0 + t, x0 : x0 + t] += s_p * win2d
            accum_w[y0 : y0 + t, x0 : x0 + t] += win2d

    total_tiles = len(ys) * len(xs)
    if active_tiles == 0:
        return arr.copy(), dict(
            accepted=False,
            reason="no_active_tiles",
            active_tiles=0,
            total_tiles=total_tiles,
            total_peaks=0,
            iq_refined_tiles=0,
        )

    s_full = accum_s / np.maximum(accum_w, 1e-8)
    if preserve_luma:
        opp_s = rgb_to_opp(s_full)
        opp_s[:, :, 0] = 0.0
        s_full = opp_to_rgb(opp_s)

    out = np.clip(arr.astype(np.float64) - s_full, 0.0, 1.0).astype(np.float32)
    rem_rms = float(np.sqrt(np.mean(s_full ** 2)) * 255.0)
    return out, dict(
        accepted=True,
        reason="accepted",
        tile=t,
        stride=st,
        active_tiles=active_tiles,
        total_tiles=total_tiles,
        total_peaks=total_peaks,
        iq_refined_tiles=iq_refined_tiles,
        preserve_luma=preserve_luma,
        removed_rms_8bit=round(rem_rms, 3),
    )
