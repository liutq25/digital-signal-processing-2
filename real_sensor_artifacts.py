"""Physically grounded DSP estimators for real-world camera sensor stripe artifacts.

Covers two real photographic stripe/streak mechanisms outside the 2D additive
high-frequency periodic model (`hypot(ky, kx) > 7`):

1. CMOS Rolling-Shutter AC Flicker Banding (`remove_rolling_shutter_banding`):
   - Multiplicative row-dependent exposure gain `g_c(y)` in linear light with a
     shared quartz-locked fundamental frequency `f0` (typically 2.5..28 cycles
     per frame height) and harmonics `m = 1..K`.
   - Gated by strict 3-strip horizontal phase-lock (pairwise complex phasor
     cosine similarity >= 0.70) and held-out strip variance reduction (>= 0.25)
     so natural horizontal scene structures (shelves, blinds, facades) bypass.

2. Interline CCD Vertical Smear (`remove_ccd_vertical_smear`):
   - Column-localized, vertically persistent additive charge leakage `S_c(y, x)`
     confined to columns containing saturated light sources (e.g., nighttime
     headlights/foglights).
   - Gated by top-vs-bottom non-saturated horizontal-excess profile correlation
     (>= 0.40) and dual-end amplitude (>= 0.06), then estimated via Huber-IRLS
     vertically Tikhonov-smoothed profiles in midtone-linearized space with
     saturated lamp core protection.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter1d
from scipy.optimize import minimize_scalar


def _to_linear(arr: np.ndarray, gamma: float) -> np.ndarray:
    return np.power(np.clip(arr, 0.0, 1.0), gamma, dtype=np.float64)


def _from_linear(arr: np.ndarray, gamma: float) -> np.ndarray:
    return np.power(np.clip(arr, 0.0, 1.0), 1.0 / gamma, dtype=np.float64)


def _detect_uniform_borders(rgb: np.ndarray) -> tuple[int, int, int, int]:
    """Detect uniform white/black framing borders (e.g. screenshot margins)."""
    h, w, _ = rgb.shape
    gray = rgb.mean(axis=2)

    col_mean = gray.mean(axis=0)
    col_iqr = np.percentile(gray, 90, axis=0) - np.percentile(gray, 10, axis=0)
    is_col_border = (col_iqr < 0.06) & ((col_mean > 0.90) | (col_mean < 0.05))
    xl = 0
    while xl < w // 4 and is_col_border[xl]:
        xl += 1
    xr = w
    while xr > 3 * w // 4 and is_col_border[xr - 1]:
        xr -= 1

    row_mean = gray[:, xl:xr].mean(axis=1) if xr > xl else gray.mean(axis=1)
    row_iqr = (
        np.percentile(gray[:, xl:xr], 90, axis=1) - np.percentile(gray[:, xl:xr], 10, axis=1)
        if xr > xl
        else np.percentile(gray, 90, axis=1) - np.percentile(gray, 10, axis=1)
    )
    is_row_border = (row_iqr < 0.06) & ((row_mean > 0.90) | (row_mean < 0.05))
    yt = 0
    while yt < h // 4 and is_row_border[yt]:
        yt += 1
    yb = h
    while yb > 3 * h // 4 and is_row_border[yb - 1]:
        yb -= 1

    return xl, xr, yt, yb


def _col_hp_row_profile(lin_rgb: np.ndarray, sig_y: float) -> np.ndarray:
    """Per-column vertical high-pass of log-intensity BEFORE horizontal median.

    Removing each column's slow vertical illumination baseline eliminates cross-column
    albedo variance while preserving 1D row-only flicker gain identically across all
    columns, yielding substantially higher SNR for cross-strip phase-lock detection.
    """
    log_l = np.log(np.clip(lin_rgb, 0.002, 1.0))
    smooth = gaussian_filter1d(log_l, sigma=sig_y, axis=0, mode="nearest")
    hp = log_l - smooth
    valid = (lin_rgb > 0.004) & (lin_rgb < 0.90)
    hp_masked = np.where(valid, hp, np.nan)
    with np.errstate(all="ignore"):
        prof = np.nanmedian(hp_masked, axis=1)
    fallback = np.median(hp, axis=1)
    return np.where(np.isfinite(prof), prof, fallback)


def _robust_row_log_profile(lin_rgb: np.ndarray, eps: float = 0.001) -> np.ndarray:
    """Compute per-row median log-intensity per RGB channel excluding clipped pixels."""
    h, _, c_num = lin_rgb.shape
    prof = np.empty((h, c_num), dtype=np.float64)
    for c in range(c_num):
        ch = lin_rgb[:, :, c]
        valid = (ch > 0.002) & (ch < 0.90)
        for r in range(h):
            vals = ch[r, valid[r]]
            med = float(np.median(vals)) if vals.size >= 12 else float(np.median(ch[r]))
            prof[r, c] = np.log(max(eps, med))
    return prof


def _harmonic_basis(
    y: np.ndarray,
    yn: np.ndarray,
    h: int,
    f0: float,
    harmonics: int,
    env_deg: int,
) -> tuple[np.ndarray, int]:
    """Build [trend_cols | periodic_cols] design matrix; returns (B, n_trend)."""
    cols = [np.ones(h, dtype=np.float64), yn, yn ** 2, yn ** 3]
    n_trend = len(cols)
    for m in range(1, harmonics + 1):
        ang = 2.0 * np.pi * m * f0 * y / h
        cols.extend([np.cos(ang), np.sin(ang)])
        if m == 1:
            for p in range(1, env_deg + 1):
                cols.extend([(yn ** p) * np.cos(ang), (yn ** p) * np.sin(ang)])
        elif m == 2 and env_deg >= 1:
            cols.extend([yn * np.cos(ang), yn * np.sin(ang)])
    return np.column_stack(cols), n_trend


def _fit_huber_ridge(
    design: np.ndarray,
    target: np.ndarray,
    n_trend: int,
    ridge_env: float = 0.0,
    iters: int = 10,
) -> np.ndarray:
    """Huber-IRLS regression with optional gentle ridge on higher-order terms."""
    p = design.shape[1]
    reg = np.zeros((p, p), dtype=np.float64)
    if ridge_env > 0.0 and p > n_trend + 2:
        # Leave trend and fundamental cosine/sine unpenalized; lightly damp sidebands/harmonics
        for idx in range(n_trend + 2, p):
            reg[idx, idx] = ridge_env
    w = np.ones(len(target), dtype=np.float64)
    coef = np.zeros(p, dtype=np.float64)
    for _ in range(iters):
        dw = design * w[:, None]
        lhs = dw.T @ design + reg
        rhs = dw.T @ target
        coef = np.linalg.solve(lhs + 1e-10 * np.eye(p), rhs)
        res = target - design @ coef
        mad = max(1e-4, 1.4826 * float(np.median(np.abs(res))))
        delta = 1.345 * mad
        abs_r = np.abs(res)
        w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12))
    return coef


def _remove_rolling_shutter_horizontal(
    rgb: np.ndarray,
    *,
    gamma: float = 2.2,
    harmonics: int = 4,
    env_deg: int = 2,
    f_min: float = 2.5,
    f_max: float = 28.0,
    min_phasor_cos: float = 0.90,
    min_cv_r2: float = 0.30,
    min_log_amp: float = 0.06,
    max_log_gain: float = 1.25,
) -> tuple[np.ndarray, dict]:
    """Detect and remove 1D horizontal multiplicative rolling-shutter flicker banding."""
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3 or not np.isfinite(arr).all():
        raise ValueError("Input must be a finite HWC RGB array")
    h, w, _ = arr.shape
    if h < 48 or w < 48:
        return arr.copy(), dict(accepted=False, reason="image_too_small")

    xl, xr, yt, yb = _detect_uniform_borders(arr)
    pad_x = 3 if (xl > 0 or xr < w) else 0
    pad_y = 3 if (yt > 0 or yb < h) else 0
    fit_xl, fit_xr = min(xl + pad_x, w // 3), max(xr - pad_x, 2 * w // 3)
    fit_yt, fit_yb = min(yt + pad_y, h // 3), max(yb - pad_y, 2 * h // 3)
    ih, iw = fit_yb - fit_yt, fit_xr - fit_xl
    if ih < 48 or iw < 48:
        return arr.copy(), dict(accepted=False, reason="interior_too_small")

    inner_lin = _to_linear(arr[fit_yt:fit_yb, fit_xl:fit_xr, :], gamma=gamma)
    log_prof = _robust_row_log_profile(inner_lin, eps=0.001)
    y = np.arange(ih, dtype=np.float64)
    yn = (y / ih) - 0.5
    lum_prof = 0.299 * log_prof[:, 0] + 0.587 * log_prof[:, 1] + 0.114 * log_prof[:, 2]

    eff_f_max = min(f_max, ih / 12.0)
    if eff_f_max <= f_min:
        return arr.copy(), dict(accepted=False, reason="frequency_band_empty")

    # Step 1: Coherent 3-strip cross-spectral peak search on per-column HP profiles
    # P_coh(f) = Re[F1*conj(F2) + F2*conj(F3) + F1*conj(F3)] rejects incoherent scene steps
    s1, s2 = iw // 3, (2 * iw) // 3
    strip_slices = (slice(0, s1), slice(s1, s2), slice(s2, iw))
    sig_init = max(4.0, ih / 8.0)
    n_fft = ih * 16
    win = np.hanning(ih)
    freqs = np.fft.rfftfreq(n_fft, d=1.0) * ih
    band = (freqs >= f_min) & (freqs <= eff_f_max)
    if not np.any(band):
        return arr.copy(), dict(accepted=False, reason="no_spectral_candidate")

    strip_ffts = []
    for sl in strip_slices:
        sp0 = _col_hp_row_profile(inner_lin[:, sl, :], sig_y=sig_init)
        slum0 = 0.299 * sp0[:, 0] + 0.587 * sp0[:, 1] + 0.114 * sp0[:, 2]
        slum0 = slum0 - slum0.mean()
        strip_ffts.append(np.fft.rfft(slum0 * win, n=n_fft))
    p_coh = np.maximum(
        0.0,
        np.real(
            strip_ffts[0] * np.conj(strip_ffts[1])
            + strip_ffts[1] * np.conj(strip_ffts[2])
            + strip_ffts[0] * np.conj(strip_ffts[2])
        ),
    )
    if float((p_coh * band).max()) <= 1e-12:
        return arr.copy(), dict(accepted=False, reason="no_coherent_spectral_peak")
    f_init = float(freqs[int(np.argmax(p_coh * band))])

    # Refine f0 continuously on full-width per-column HP RGB profile
    hp_full_init = _col_hp_row_profile(inner_lin, sig_y=max(3.5, 0.70 * (ih / f_init)))
    hp_full_init = hp_full_init - hp_full_init.mean(axis=0, keepdims=True)

    def obj_f0(f_val: float) -> float:
        b_mat, nt = _harmonic_basis(y, yn, ih, f_val, harmonics=min(2, harmonics), env_deg=0)
        b_p = b_mat[:, nt:]
        coef, *_ = np.linalg.lstsq(b_p, hp_full_init, rcond=None)
        return float(np.mean((hp_full_init - b_p @ coef) ** 2))

    opt = minimize_scalar(
        obj_f0,
        bounds=(max(f_min * 0.85, f_init - 0.5), min(eff_f_max * 1.05, f_init + 0.5)),
        method="bounded",
    )
    f0 = float(opt.x)
    if not (f_min <= f0 <= eff_f_max):
        return arr.copy(), dict(accepted=False, reason="f0_out_of_band", f0=f0)

    # Step 2: Strict 3-strip horizontal phase-lock & cross-strip CV gate on HP profiles
    sig_hp = max(3.5, 0.65 * (ih / f0))
    b_gate, n_trend_g = _harmonic_basis(y, yn, ih, f0, harmonics=min(2, harmonics), env_deg=0)
    b_per = b_gate[:, n_trend_g:]

    strip_detrended = []
    phasors = []
    for sl in strip_slices:
        sp = _col_hp_row_profile(inner_lin[:, sl, :], sig_y=sig_hp)
        slum = 0.299 * sp[:, 0] + 0.587 * sp[:, 1] + 0.114 * sp[:, 2]
        slum = slum - slum.mean()
        coef = np.linalg.lstsq(b_per, slum, rcond=None)[0]
        phasors.append(complex(coef[0], coef[1]))
        strip_detrended.append(slum)

    amps = [abs(z) for z in phasors]
    if min(amps) < 1e-6:
        return arr.copy(), dict(accepted=False, reason="degenerate_strip_phasor", f0=f0)
    cos_sims = []
    for i in range(3):
        for j in range(i + 1, 3):
            z_i, z_j = phasors[i], phasors[j]
            cos_sims.append(float((z_i.real * z_j.real + z_i.imag * z_j.imag) / (abs(z_i) * abs(z_j))))
    min_cos = float(min(cos_sims))

    # Leave-one-strip-out variance reduction on HP luminance profile
    cv_r2_list = []
    for hold in range(3):
        train_sig = 0.5 * sum(strip_detrended[k] for k in range(3) if k != hold)
        val_sig = strip_detrended[hold]
        p_coef = np.linalg.lstsq(b_per, train_sig, rcond=None)[0]
        pred = b_per @ p_coef
        denom = float(np.mean(val_sig ** 2))
        if denom < 1e-10:
            cv_r2_list.append(0.0)
        else:
            cv_r2_list.append(float(1.0 - np.mean((val_sig - pred) ** 2) / denom))
    mean_cv_r2 = float(np.mean(cv_r2_list))
    fund_amp = float(np.mean(amps))

    # Keep reference raw detrended FFT for peak-reduction reporting
    trend_lum = np.polyval(np.polyfit(yn, lum_prof, 2), yn)
    res_lum = lum_prof - trend_lum
    zfft = np.abs(np.fft.rfft(res_lum * win, n=n_fft))

    gate_info = dict(
        f0_cycles=round(f0, 4),
        period_pixels=round(ih / f0, 2),
        min_strip_phasor_cos=round(min_cos, 4),
        strip_cv_r2=round(mean_cv_r2, 4),
        fundamental_log_amp=round(fund_amp, 4),
        borders=dict(left=xl, right=w - xr, top=yt, bottom=h - yb),
    )

    if min_cos < min_phasor_cos or mean_cv_r2 < min_cv_r2 or fund_amp < min_log_amp:
        return arr.copy(), dict(accepted=False, reason="failed_phase_lock_gate", **gate_info)

    # Step 3: Fit per-channel Huber-IRLS periodic log-gain at locked f0
    # Use per-column HP profile for accurate amplitude unbiased by vertical scene jumps,
    # compensating Gaussian HP attenuation factor (1 - exp(-2*(pi*m*f0*sig/ih)^2))!
    sig_fit = max(4.0, 0.85 * (ih / f0))
    hp_fit = _col_hp_row_profile(inner_lin, sig_y=sig_fit)
    b_full, n_trend_f = _harmonic_basis(y, yn, ih, f0, harmonics=harmonics, env_deg=env_deg)
    # Build per-column attenuation compensation for each harmonic column in b_full[:, n_trend_f:]
    att_factors = []
    for m in range(1, harmonics + 1):
        # Gaussian lowpass transfer function at frequency m*f0/ih
        att = 1.0 - np.exp(-2.0 * (np.pi * m * f0 * sig_fit / ih) ** 2)
        att = max(0.35, float(att))
        att_factors.extend([att, att])
        if m == 1:
            for _ in range(env_deg):
                att_factors.extend([att, att])
        elif m == 2 and env_deg >= 1:
            att_factors.extend([att, att])
    att_vec = np.asarray(att_factors, dtype=np.float64)

    log_gain_inner = np.zeros((ih, 3), dtype=np.float64)
    for c in range(3):
        coef = _fit_huber_ridge(b_full, hp_fit[:, c], n_trend_f, ridge_env=1.5, iters=10)
        p_coef = coef[n_trend_f:] / att_vec
        g = b_full[:, n_trend_f:] @ p_coef
        g = g - g.mean()
        log_gain_inner[:, c] = np.clip(g, -max_log_gain, max_log_gain)

    # Extend smoothly to full height if top/bottom borders exist
    log_gain = np.zeros((h, 3), dtype=np.float64)
    log_gain[fit_yt:fit_yb, :] = log_gain_inner
    if fit_yt > yt:
        log_gain[yt:fit_yt, :] = log_gain_inner[0:1, :]
    if yb > fit_yb:
        log_gain[fit_yb:yb, :] = log_gain_inner[-1:, :]

    # Feathered interior mask so uniform borders stay 100% untouched
    mask_x = np.ones(w, dtype=np.float64)
    if xl > 0:
        mask_x[:xl] = 0.0
        f_end = min(w, xl + 3)
        mask_x[xl:f_end] = np.linspace(0.0, 1.0, f_end - xl)
    if xr < w:
        mask_x[xr:] = 0.0
        f_beg = max(0, xr - 3)
        mask_x[f_beg:xr] = np.linspace(1.0, 0.0, xr - f_beg)
    mask_y = np.ones(h, dtype=np.float64)
    if yt > 0:
        mask_y[:yt] = 0.0
        f_end = min(h, yt + 3)
        mask_y[yt:f_end] = np.linspace(0.0, 1.0, f_end - yt)
    if yb < h:
        mask_y[yb:] = 0.0
        f_beg = max(0, yb - 3)
        mask_y[f_beg:yb] = np.linspace(1.0, 0.0, yb - f_beg)
    mask_2d = (mask_y[:, None] * mask_x[None, :])[:, :, None]

    inv_gain = np.exp(-log_gain)[:, None, :]
    full_lin = _to_linear(arr, gamma=gamma)
    corr_raw = full_lin * (1.0 + (inv_gain - 1.0) * mask_2d)
    # Soft tanh highlight knee above 0.92 prevents clipping specular highlights
    knee = 0.92
    corr_lin = np.where(
        corr_raw <= knee,
        corr_raw,
        knee + (1.0 - knee) * np.tanh((corr_raw - knee) / (1.0 - knee)),
    )
    out = _from_linear(corr_lin, gamma=gamma).astype(np.float32)

    # Measure residual peak at f0 for self-verification
    after_lin = _to_linear(out[fit_yt:fit_yb, fit_xl:fit_xr, :], gamma=gamma)
    after_prof = _robust_row_log_profile(after_lin, eps=0.001)
    after_lum = 0.299 * after_prof[:, 0] + 0.587 * after_prof[:, 1] + 0.114 * after_prof[:, 2]
    after_res = after_lum - np.polyval(np.polyfit(yn, after_lum, 2), yn)
    zfft_after = np.abs(np.fft.rfft(after_res * np.hanning(ih), n=n_fft))
    near_f0 = (freqs >= f0 - 0.45) & (freqs <= f0 + 0.45)
    pk_before = float(zfft[near_f0].max())
    pk_after = float(zfft_after[near_f0].max())
    reduction_pct = round(100.0 * (1.0 - pk_after / max(pk_before, 1e-9)), 2)

    info = dict(
        accepted=True,
        reason="accepted",
        axis="horizontal",
        gamma=gamma,
        harmonics=harmonics,
        env_deg=env_deg,
        fft_peak_before=round(pk_before, 3),
        fft_peak_after=round(pk_after, 3),
        fft_peak_reduction_pct=reduction_pct,
        **gate_info,
    )
    return out, info


def remove_rolling_shutter_banding(
    rgb: np.ndarray,
    *,
    axis: str = "auto",
    gamma: float = 2.2,
    harmonics: int = 4,
    env_deg: int = 2,
    f_min: float = 2.5,
    f_max: float = 28.0,
    min_phasor_cos: float = 0.90,
    min_cv_r2: float = 0.30,
    min_log_amp: float = 0.06,
    max_log_gain: float = 1.25,
) -> tuple[np.ndarray, dict]:
    """Detect and remove 1D multiplicative rolling-shutter AC flicker banding.

    Supports horizontal bands (landscape row readout), vertical bands (portrait /
    unrotated 90-degree readout), or automatic dual-axis selection (`axis="auto"`).
    When `axis="auto"`, both orientations are evaluated under the same strict
    3-strip phase-lock and held-out CV R^2 gate; if both pass, the orientation
    with higher out-of-sample `strip_cv_r2` is selected.
    """
    if axis not in ("auto", "horizontal", "vertical"):
        raise ValueError(f"Unsupported axis: {axis}")
    kwargs = dict(
        gamma=gamma,
        harmonics=harmonics,
        env_deg=env_deg,
        f_min=f_min,
        f_max=f_max,
        min_phasor_cos=min_phasor_cos,
        min_cv_r2=min_cv_r2,
        min_log_amp=min_log_amp,
        max_log_gain=max_log_gain,
    )
    if axis == "horizontal":
        return _remove_rolling_shutter_horizontal(rgb, **kwargs)
    if axis == "vertical":
        arr = np.asarray(rgb, dtype=np.float32)
        out_t, info_t = _remove_rolling_shutter_horizontal(np.transpose(arr, (1, 0, 2)), **kwargs)
        info_t = dict(info_t, axis="vertical")
        return np.transpose(out_t, (1, 0, 2)).copy(), info_t

    arr = np.asarray(rgb, dtype=np.float32)
    out_h, info_h = _remove_rolling_shutter_horizontal(arr, **kwargs)
    out_vt, info_v = _remove_rolling_shutter_horizontal(np.transpose(arr, (1, 0, 2)), **kwargs)
    info_h = dict(info_h, axis="horizontal")
    info_v = dict(info_v, axis="vertical")

    h_ok = bool(info_h.get("accepted"))
    v_ok = bool(info_v.get("accepted"))
    if h_ok and not v_ok:
        return out_h, info_h
    if v_ok and not h_ok:
        return np.transpose(out_vt, (1, 0, 2)).copy(), info_v
    if h_ok and v_ok:
        if float(info_v.get("strip_cv_r2", -1.0)) > float(info_h.get("strip_cv_r2", -1.0)):
            return np.transpose(out_vt, (1, 0, 2)).copy(), info_v
        return out_h, info_h
    # Neither accepted: return the orientation closer to triggering for diagnostics
    if float(info_v.get("strip_cv_r2", -9.0)) > float(info_h.get("strip_cv_r2", -9.0)):
        return arr.copy(), info_v
    return arr.copy(), info_h


def remove_ccd_vertical_smear(
    rgb: np.ndarray,
    *,
    sat_threshold: float = 0.92,
    gamma: float = 1.5,
    min_top_bot_corr: float = 0.40,
    min_end_excess: float = 0.06,
    max_zone_width_frac: float = 0.25,
    max_end_median: float = 0.30,
) -> tuple[np.ndarray, dict]:
    """Detect and suppress localized vertical CCD headlight/highlight smear streaks.

    Args:
        rgb: Float32/float64 HWC RGB image in [0, 1].
        sat_threshold: Per-pixel max-RGB threshold identifying saturated sources.
        gamma: Midtone-linearization exponent for physical charge subtraction
            (default 1.5 balances shadow accuracy with highlight protection).
        min_top_bot_corr: Minimum correlation between top-band and bottom-band
            horizontal-excess profiles across a candidate saturated interval.
        min_end_excess: Minimum positive sRGB excess on BOTH top and bottom ends.
        max_zone_width_frac: Maximum allowed fraction of image width per smear
            zone (prevents bright sky/wall regions from triggering).

    Returns:
        (restored_rgb_float32, info_dict)
    """
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3 or not np.isfinite(arr).all():
        raise ValueError("Input must be a finite HWC RGB array")
    h, w, _ = arr.shape
    if h < 48 or w < 48:
        return arr.copy(), dict(accepted=False, reason="image_too_small", zones=[])

    sat = arr.max(axis=2) >= sat_threshold
    sat_cols = np.where(sat.any(axis=0))[0]
    if sat_cols.size < 3:
        return arr.copy(), dict(accepted=False, reason="no_saturated_columns", zones=[])

    gap = max(3, int(round(0.015 * w)))
    splits = np.where(np.diff(sat_cols) > gap)[0] + 1
    groups = np.split(sat_cols, splits)

    # Precompute vertical Tikhonov regularization matrix (smooth in y, preserves edges)
    d2 = np.zeros((h - 2, h), dtype=np.float64)
    idx2 = np.arange(h - 2)
    d2[idx2, idx2] = 1.0
    d2[idx2, idx2 + 1] = -2.0
    d2[idx2, idx2 + 2] = 1.0
    d1 = np.zeros((h - 1, h), dtype=np.float64)
    idx1 = np.arange(h - 1)
    d1[idx1, idx1] = -1.0
    d1[idx1, idx1 + 1] = 1.0
    scale_y = (h / 210.0) ** 2
    reg = (3500.0 * scale_y) * (d2.T @ d2) + (100.0 * scale_y) * (d1.T @ d1)

    arr_lin = _to_linear(arr, gamma=gamma)
    smear_lin = np.zeros_like(arr_lin)
    zones = []
    pad = max(5, int(round(0.02 * w)))
    flank = max(6, int(round(0.03 * w)))
    lamp_dil = max(8, int(round(0.04 * h)))

    for g in groups:
        if g.size < 3:
            continue
        x0 = max(0, int(g[0]) - pad)
        x1 = min(w - 1, int(g[-1]) + pad)
        zone_w = x1 - x0 + 1
        if zone_w > max_zone_width_frac * w or x0 < 3 or x1 > w - 4:
            continue

        # Build clean flanking baselines in both sRGB (gating) and linearized space (subtraction)
        lf_s = np.median(arr[:, max(0, x0 - flank):x0 + 1, :], axis=1, keepdims=True)
        rf_s = np.median(arr[:, x1:min(w, x1 + flank + 1), :], axis=1, keepdims=True)
        t = np.linspace(0.0, 1.0, zone_w, dtype=np.float64)[None, :, None]
        ex_s = arr[:, x0:x1 + 1, :] - ((1.0 - t) * lf_s + t * rf_s)

        lamp_rows = binary_dilation(arr[:, x0:x1 + 1, :].max(axis=(1, 2)) >= 0.85, iterations=lamp_dil)
        ys_valid = np.where(~lamp_rows)[0]
        top_rows = ys_valid[ys_valid < int(0.25 * h)]
        bot_rows = ys_valid[ys_valid > int(0.75 * h)]
        if top_rows.size < 10 or bot_rows.size < 10:
            continue

        top_es = np.median(ex_s[top_rows], axis=0)
        bot_es = np.median(ex_s[bot_rows], axis=0)
        top_med = float(np.median(arr[top_rows, x0:x1 + 1, :]))
        bot_med = float(np.median(arr[bot_rows, x0:x1 + 1, :]))
        if top_med > max_end_median or bot_med > max_end_median:
            continue
        if top_es.std() < 1e-4 or bot_es.std() < 1e-4:
            continue
        corr = float(np.corrcoef(top_es.ravel(), bot_es.ravel())[0, 1])
        top_max = float(top_es.max())
        bot_max = float(bot_es.max())
        if corr < min_top_bot_corr or top_max < min_end_excess or bot_max < min_end_excess:
            continue

        # Linear-domain flanking baseline & Huber-IRLS Tikhonov vertical profile estimation
        lf_l = np.median(arr_lin[:, max(0, x0 - flank):x0 + 1, :], axis=1, keepdims=True)
        rf_l = np.median(arr_lin[:, x1:min(w, x1 + flank + 1), :], axis=1, keepdims=True)
        ex_l = arr_lin[:, x0:x1 + 1, :] - ((1.0 - t) * lf_l + t * rf_l)

        for dx in range(zone_w):
            edge_w = min(1.0, min(dx, (zone_w - 1) - dx) / 3.0)
            if edge_w <= 0.0:
                continue
            col_mid_dark = (arr[:, x0 + dx, :].max(axis=1) < 0.72) & (~lamp_rows)
            bw = np.zeros(h, dtype=np.float64)
            bw[col_mid_dark] = 1.0
            bw[top_rows] = 3.0
            bw[bot_rows] = 3.0
            if bw.sum() < 20.0:
                continue
            end_rows = np.concatenate([top_rows, bot_rows])
            for c in range(3):
                e_col = ex_l[:, dx, c]
                s = np.full(h, max(0.0, float(np.median(e_col[end_rows]))), dtype=np.float64)
                active = bw > 0
                for _ in range(6):
                    r = e_col - s
                    mad = max(1e-4, 1.4826 * float(np.median(np.abs(r[active]))))
                    delta = 1.5 * mad
                    hw = np.where(np.abs(r) <= delta, 1.0, delta / np.maximum(np.abs(r), 1e-12))
                    w_diag = bw * hw
                    s = np.linalg.solve(np.diag(w_diag) + reg, w_diag * e_col)
                    s = np.maximum(0.0, s)
                smear_lin[:, x0 + dx, c] = np.maximum(smear_lin[:, x0 + dx, c], s * edge_w)

        zones.append(
            dict(
                x0=x0,
                x1=x1,
                top_bot_corr=round(corr, 4),
                top_excess_before=round(top_max, 4),
                bot_excess_before=round(bot_max, 4),
            )
        )

    if not zones:
        return arr.copy(), dict(accepted=False, reason="no_persistent_smear_zone", zones=[])

    # Taper subtraction smoothly to 0 on saturated lamp cores themselves
    lum_max = arr.max(axis=2, keepdims=True)
    lamp_protect = np.clip((0.92 - lum_max) / 0.16, 0.0, 1.0)
    cleaned_lin = np.clip(arr_lin - smear_lin * lamp_protect, 0.0, 1.0)
    out = _from_linear(cleaned_lin, gamma=gamma).astype(np.float32)

    # Self-verify residual smear in each accepted zone
    for z in zones:
        x0, x1 = z["x0"], z["x1"]
        zone_w = x1 - x0 + 1
        lf_a = np.median(out[:, max(0, x0 - flank):x0 + 1, :], axis=1, keepdims=True)
        rf_a = np.median(out[:, x1:min(w, x1 + flank + 1), :], axis=1, keepdims=True)
        t = np.linspace(0.0, 1.0, zone_w, dtype=np.float32)[None, :, None]
        ex_a = out[:, x0:x1 + 1, :] - ((1.0 - t) * lf_a + t * rf_a)
        lamp_rows = binary_dilation(arr[:, x0:x1 + 1, :].max(axis=(1, 2)) >= 0.85, iterations=lamp_dil)
        ys_v = np.where(~lamp_rows)[0]
        top_r = ys_v[ys_v < int(0.25 * h)]
        bot_r = ys_v[ys_v > int(0.75 * h)]
        z["top_excess_after"] = round(float(np.median(ex_a[top_r], axis=0).max()), 4)
        z["bot_excess_after"] = round(float(np.median(ex_a[bot_r], axis=0).max()), 4)

    return out, dict(accepted=True, reason="accepted", gamma=gamma, zones=zones)


def suppress_real_sensor_artifacts(
    rgb: np.ndarray,
    *,
    enable_rolling_shutter: bool = True,
    enable_ccd_smear: bool = True,
) -> tuple[np.ndarray, dict]:
    """Run both gated real-sensor DSP stages sequentially; untouched if gates reject."""
    out = np.asarray(rgb, dtype=np.float32).copy()
    rs_info = dict(accepted=False, reason="disabled")
    smear_info = dict(accepted=False, reason="disabled", zones=[])
    if enable_rolling_shutter:
        out, rs_info = remove_rolling_shutter_banding(out)
    if enable_ccd_smear:
        out, smear_info = remove_ccd_vertical_smear(out)
    return out, dict(
        rolling_shutter=rs_info,
        ccd_smear=smear_info,
        any_applied=bool(rs_info.get("accepted") or smear_info.get("accepted")),
    )
