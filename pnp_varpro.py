"""Direction 3: Closed-Loop Iterative Phase-Locked Complex I/Q Plug-and-Play VarPro (PnP-IQ).

Upgrades V2's open-loop scalar real lock-in demodulation (demod_cubic_spectral.py)
along two orthogonal signal-processing axes:

  1. 2-DOF Complex (In-Phase + Quadrature) Lock-in Demodulation:
     For each VarPro carrier u_k = a_k cos(phi_k) + b_k sin(phi_k), constructs its exact
     90-degree quadrature twin v_k = -a_k sin(phi_k) + b_k cos(phi_k) and solves the
     local 2x2 baseband normal equations [I_k(y,x), Q_k(y,x)] on even checkerboard pixels,
     gated strictly on disjoint odd pixels. Simultaneously captures variable spatial
     amplitude E_k = sqrt((1+I_k)^2 + Q_k^2) AND residual / non-polynomial phase warps
     delta_phi_k = atan2(-Q_k, 1+I_k) / (2*pi).

  2. Closed-Loop Alternating Plug-and-Play Refinement (PnP-IQ <-> Lightweight CNN):
     Alternates fast Complex I/Q phase re-locking (phi_k <- phi_k + G * delta_phi_k)
     with a lightweight denoiser X^(t) = D_CNN(Y - S^(t)). For t >= 1, baseband demodulation
     runs on the clutter-free PnP residual (Y - X^(t)) - S^(t) while strictly gating every
     update on disjoint odd pixels of ORIGINAL Y, requiring ZERO extra L-BFGS-B VarPro calls
     (~50-60 ms total overhead on 256x256 CPU).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from chromatic_cubic_spectral import estimate_chromatic_cubic
from factorial_train import infer, input_array
from jpeg_restoration import tensor_features


def _phases_from_peaks(image_shape: tuple[int, ...], peaks: list[dict]) -> list[np.ndarray]:
    h, w = image_shape[:2]
    yy, xx = np.mgrid[:h, :w]
    y, x = yy / h - 0.5, xx / w - 0.5
    phases = []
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
        phases.append(ph)
    return phases


def _build_iq_carriers(phases: list[np.ndarray], reference_stripe: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Construct per-component in-phase u_k and exact 90-degree quadrature v_k waveforms."""
    h, w = reference_stripe.shape[:2]
    cols = []
    for ph in phases:
        flat = ph.ravel()
        cols.append(np.cos(flat))
        cols.append(np.sin(flat))
    waves = np.column_stack(cols)
    weights = (np.hanning(h)[:, None] * np.hanning(w)[None, :]).ravel()
    gram = waves.T @ (weights[:, None] * waves) + 1e-8 * np.eye(waves.shape[1])
    coeff = np.linalg.solve(gram, waves.T @ (weights[:, None] * reference_stripe.reshape(-1, 3)))
    pairs = []
    for j in range(len(phases)):
        c_col = waves[:, 2 * j : 2 * j + 1]
        s_col = waves[:, 2 * j + 1 : 2 * j + 2]
        a_k = coeff[2 * j : 2 * j + 1]
        b_k = coeff[2 * j + 1 : 2 * j + 2]
        u_k = (c_col @ a_k + s_col @ b_k).reshape(h, w, 3)
        v_k = (-s_col @ a_k + c_col @ b_k).reshape(h, w, 3)
        pairs.append((u_k, v_k))
    return pairs


def complex_iq_demodulate(
    target_signal: np.ndarray,
    const_stripe: np.ndarray,
    peaks: list[dict],
    *,
    val_reference: np.ndarray | None = None,
    sigma_frac: float = 0.08,
    min_rel_gain: float = 0.006,
    min_abs_gain: float = 1.2e-4,
    passes: int = 2,
    use_hp: bool = True,
) -> tuple[np.ndarray, dict]:
    """2-DOF Complex (I/Q) checkerboard cross-validated lock-in demodulation."""
    h, w = target_signal.shape[:2]
    if not peaks:
        return const_stripe.astype(np.float32), dict(applied=False, components_refined=0, odd_mse_gain=0.0)

    phases = _phases_from_peaks((h, w), peaks)
    pairs = _build_iq_carriers(phases, const_stripe.astype(np.float64))

    yy, xx = np.mgrid[:h, :w]
    even = ((yy + xx) & 1) == 0
    odd = ~even
    even_f = even.astype(np.float64)

    sigma_env = max(3.5, sigma_frac * min(h, w))
    sigma_hp = max(1.5, min(h, w) / 28.0)

    stripe_cur = const_stripe.astype(np.float64).copy()
    cur_res = target_signal.astype(np.float64) - stripe_cur
    val_res = (val_reference.astype(np.float64) - stripe_cur) if val_reference is not None else cur_res.copy()

    acc_i = [np.zeros((h, w), dtype=np.float64) for _ in peaks]
    acc_q = [np.zeros((h, w), dtype=np.float64) for _ in peaks]
    refined = [False] * len(peaks)
    tot_gain = 0.0

    for _ in range(passes):
        any_upd = False
        detail = (cur_res - gaussian_filter(cur_res, sigma=(sigma_hp, sigma_hp, 0.0))) if use_hp else cur_res.copy()
        val_det = (val_res - gaussian_filter(val_res, sigma=(sigma_hp, sigma_hp, 0.0))) if use_hp else val_res.copy()
        base_odd = float(np.mean(val_det[odd] ** 2))
        if base_odd <= 1e-10:
            break

        for j, (u_k, v_k) in enumerate(pairs):
            uu = np.sum(u_k * u_k, axis=2)
            vv = np.sum(v_k * v_k, axis=2)
            uv = np.sum(u_k * v_k, axis=2)
            if float(np.mean(uu)) < 1e-6:
                continue
            ru = np.sum(detail * u_k, axis=2)
            rv = np.sum(detail * v_k, axis=2)

            a11 = gaussian_filter(uu * even_f, sigma=sigma_env) + 1e-5
            a22 = gaussian_filter(vv * even_f, sigma=sigma_env) + 1e-5
            a12 = gaussian_filter(uv * even_f, sigma=sigma_env)
            b1 = gaussian_filter(ru * even_f, sigma=sigma_env)
            b2 = gaussian_filter(rv * even_f, sigma=sigma_env)
            det = np.maximum(a11 * a22 - a12 * a12, 1e-10)
            di_e = (a22 * b1 - a12 * b2) / det
            dq_e = (-a12 * b1 + a11 * b2) / det

            tot_i = 1.0 + acc_i[j] + di_e
            tot_q = acc_q[j] + dq_e
            mag = np.hypot(tot_i, tot_q)
            sc = np.minimum(1.0, 2.5 / np.maximum(mag, 1e-8))
            di_e = (tot_i * sc - 1.0) - acc_i[j]
            dq_e = (tot_q * sc) - acc_q[j]

            pred_odd = di_e[odd, None] * u_k[odd] + dq_e[odd, None] * v_k[odd]
            new_odd = float(np.mean((val_det[odd] - pred_odd) ** 2))
            gain = base_odd - new_odd
            if gain >= max(min_abs_gain, min_rel_gain * base_odd):
                a11_f = gaussian_filter(uu, sigma=sigma_env) + 1e-5
                a22_f = gaussian_filter(vv, sigma=sigma_env) + 1e-5
                a12_f = gaussian_filter(uv, sigma=sigma_env)
                b1_f = gaussian_filter(ru, sigma=sigma_env)
                b2_f = gaussian_filter(rv, sigma=sigma_env)
                det_f = np.maximum(a11_f * a22_f - a12_f * a12_f, 1e-10)
                di_f = (a22_f * b1_f - a12_f * b2_f) / det_f
                dq_f = (-a12_f * b1_f + a11_f * b2_f) / det_f

                ti_f = 1.0 + acc_i[j] + di_f
                tq_f = acc_q[j] + dq_f
                mg_f = np.hypot(ti_f, tq_f)
                sc_f = np.minimum(1.0, 2.5 / np.maximum(mg_f, 1e-8))
                di_f = (ti_f * sc_f - 1.0) - acc_i[j]
                dq_f = (tq_f * sc_f) - acc_q[j]

                upd = di_f[:, :, None] * u_k + dq_f[:, :, None] * v_k
                stripe_cur += upd
                cur_res -= upd
                val_res -= upd
                detail -= upd
                val_det -= upd
                acc_i[j] += di_f
                acc_q[j] += dq_f
                base_odd = float(np.mean(val_det[odd] ** 2))
                tot_gain += gain
                refined[j] = True
                any_upd = True
        if not any_upd:
            break

    return stripe_cur.astype(np.float32), dict(
        applied=any(refined),
        components_refined=int(sum(refined)),
        odd_mse_gain=round(tot_gain, 6),
    )


def restore_pnp_varpro(
    obs: np.ndarray,
    model,
    *,
    protect_achromatic: bool = True,
    min_rank2_ratio: float = 0.06,
    n_iters: int = 3,
    enable_tiled_fallback: bool = False,
    tile: int = 128,
    stride: int = 64,
    tile_min_rank2: float = 0.10,
) -> tuple[np.ndarray, dict]:
    """Closed-loop iterative phase-locked Complex I/Q PnP-VarPro + optional Direction-2 tiled fallback.

    Args:
        obs: Float32 HWC RGB observation in [0, 1].
        model: Pretrained denoiser callable via `infer(model, tensor_features(input_array(...)))`.
        protect_achromatic: Enable Lambertian Rank-2 chromatic texture gate.
        min_rank2_ratio: Global VarPro Rank-2 threshold (default 0.06).
        n_iters: Number of progressive-bandwidth alternating PnP-IQ iterations (1..3).
            `n_iters=1` performs 1-pass open-loop Complex I/Q (ablation baseline);
            `n_iters=3` runs full closed-loop alternating PnP with phase re-locking.
        enable_tiled_fallback: If True and global VarPro bypasses (e.g., extreme non-polynomial
            curved chromatic moire), invoke Direction-2 tiled local-polynomial Rank-2 VarPro.
        tile, stride, tile_min_rank2: Parameters for Direction-2 tiled fallback.

    Returns:
        (restored_rgb_float32, info_dict)
    """
    arr = np.asarray(obs, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3 or not np.isfinite(arr).all():
        raise ValueError("Input must be a finite HWC RGB array")
    if n_iters < 1:
        raise ValueError("n_iters must be >= 1")

    h, w = arr.shape[:2]
    const_out, peaks, dec = estimate_chromatic_cubic(
        arr,
        protect_achromatic=protect_achromatic,
        min_rank2_ratio=min_rank2_ratio,
    )

    if not peaks:
        if enable_tiled_fallback:
            from curved_local_varpro import estimate_tiled_curved_chromatic
            tiled_out, tiled_info = estimate_tiled_curved_chromatic(
                arr,
                tile=tile,
                stride=stride,
                min_rank2_ratio=tile_min_rank2,
                enable_iq=True,
                preserve_luma=False,
            )
            x_out = infer(model, tensor_features(input_array(tiled_out)))
            return x_out, dict(
                mode="tiled_fallback" if tiled_info.get("accepted") else "bypass",
                peaks=0,
                iters_applied=0,
                odd_mse_gain=0.0,
                tiled_info=tiled_info,
                decision=dec,
            )
        x_out = infer(model, tensor_features(input_array(arr)))
        return x_out, dict(
            mode="bypass",
            peaks=0,
            iters_applied=0,
            odd_mse_gain=0.0,
            decision=dec,
        )

    yy, xx = np.mgrid[:h, :w]
    even = ((yy + xx) & 1) == 0
    odd = ~even
    even_f = even.astype(np.float64)

    phases = _phases_from_peaks((h, w), peaks)
    obs64 = arr.astype(np.float64)
    s_cur = (arr - const_out).astype(np.float64)
    sigma_hp = max(1.5, min(h, w) / 28.0)

    x_cur = infer(model, tensor_features(input_array(np.clip(obs64 - s_cur, 0.0, 1.0).astype(np.float32))))
    iters_applied = 0
    tot_odd_gain = 0.0
    sig_schedule = (0.095, 0.070, 0.055)[:n_iters]

    for it, sf in enumerate(sig_schedule):
        sigma_env = max(3.5, sf * min(h, w))
        if it == 0:
            src_res = obs64 - s_cur
            src_det = src_res - gaussian_filter(src_res, sigma=(sigma_hp, sigma_hp, 0.0))
        else:
            # Closed-loop PnP residual: scene edges removed by denoiser X^(t-1)
            src_det = (obs64 - x_cur.astype(np.float64)) - s_cur

        val_res = obs64 - s_cur
        val_det = val_res - gaussian_filter(val_res, sigma=(sigma_hp, sigma_hp, 0.0))
        base_odd = float(np.mean(val_det[odd] ** 2))
        if base_odd <= 1e-10:
            break

        pairs = _build_iq_carriers(phases, s_cur)
        any_upd = False
        for j, (u_k, v_k) in enumerate(pairs):
            uu = np.sum(u_k * u_k, axis=2)
            vv = np.sum(v_k * v_k, axis=2)
            uv = np.sum(u_k * v_k, axis=2)
            if float(np.mean(uu)) < 1e-6:
                continue
            ru = np.sum(src_det * u_k, axis=2)
            rv = np.sum(src_det * v_k, axis=2)

            a11 = gaussian_filter(uu * even_f, sigma=sigma_env) + 1e-5
            a22 = gaussian_filter(vv * even_f, sigma=sigma_env) + 1e-5
            a12 = gaussian_filter(uv * even_f, sigma=sigma_env)
            b1 = gaussian_filter(ru * even_f, sigma=sigma_env)
            b2 = gaussian_filter(rv * even_f, sigma=sigma_env)
            det = np.maximum(a11 * a22 - a12 * a12, 1e-10)
            di_e = np.clip((a22 * b1 - a12 * b2) / det, -1.2, 1.5)
            dq_e = np.clip((-a12 * b1 + a11 * b2) / det, -1.2, 1.2)

            pred_odd = di_e[odd, None] * u_k[odd] + dq_e[odd, None] * v_k[odd]
            new_odd = float(np.mean((val_det[odd] - pred_odd) ** 2))
            gain = base_odd - new_odd
            if gain >= max(1.0e-4, 0.004 * base_odd):
                a11_f = gaussian_filter(uu, sigma=sigma_env) + 1e-5
                a22_f = gaussian_filter(vv, sigma=sigma_env) + 1e-5
                a12_f = gaussian_filter(uv, sigma=sigma_env)
                b1_f = gaussian_filter(ru, sigma=sigma_env)
                b2_f = gaussian_filter(rv, sigma=sigma_env)
                det_f = np.maximum(a11_f * a22_f - a12_f * a12_f, 1e-10)
                di_f = np.clip((a22_f * b1_f - a12_f * b2_f) / det_f, -1.2, 1.5)
                dq_f = np.clip((-a12_f * b1_f + a11_f * b2_f) / det_f, -1.2, 1.2)

                upd = di_f[:, :, None] * u_k + dq_f[:, :, None] * v_k
                s_cur += upd
                src_det -= upd
                val_det -= upd
                base_odd = float(np.mean(val_det[odd] ** 2))
                tot_odd_gain += gain
                # Smooth local phase re-locking for next PnP iteration
                dphi = np.arctan2(-dq_f, np.maximum(0.25, 1.0 + di_f))
                phases[j] = phases[j] + gaussian_filter(dphi, sigma=sigma_env * 0.8)
                any_upd = True

        if any_upd:
            iters_applied += 1
            x_cur = infer(model, tensor_features(input_array(np.clip(obs64 - s_cur, 0.0, 1.0).astype(np.float32))))
        else:
            break

    return x_cur, dict(
        mode="pnp_iq",
        peaks=len(peaks),
        iters_applied=iters_applied,
        odd_mse_gain=round(tot_odd_gain, 6),
        decision=dec,
    )
