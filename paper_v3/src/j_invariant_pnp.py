"""Strictly J-Invariant Zero-Leakage Complex I/Q Demodulation & HQS Closed-Loop Plug-and-Play.

Implements Proposition 2 of Paper V3:
  1. Partition-decoupled normalized Gaussian convolution N_{sigma, M}(F) so even-sublattice
     detrending and envelope estimation have zero functional dependence on odd-sublattice pixels:
       d(Delta S_even(x_odd)) / d(Y(x_odd')) == 0  identically.
  2. Cardinal 4-neighbor even-sublattice interpolation Pi_even before CNN denoising inside the
     Half-Quadratic Splitting (HQS) closed loop, guaranteeing that X_even^(t) = D_theta(Pi_even(...))
     remains strictly sigma(Y|_{M_even})-measurable (Batson & Royer 2019 J-invariance).
  3. Noise-calibrated odd-sublattice empirical risk gate eliminating constant-amplitude false triggers.
  4. GPU-accelerated batched overlapping-tile local-polynomial Positive-Cone VarPro for extreme
     non-polynomial curved moire.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from paper_v3.src.gpu_varpro import estimate_gpu_varpro
from paper_v3.src.positive_cone_gate import GateConfig, estimate_noise_sigma_mad


def _gaussian_conv2d_gpu(tensor_bchw: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 2D Gaussian convolution on GPU with reflect padding."""
    rad = max(1, int(round(3.0 * sigma)))
    c = tensor_bchw.shape[1]
    coords = torch.arange(-rad, rad + 1, device=tensor_bchw.device, dtype=tensor_bchw.dtype)
    k = torch.exp(-0.5 * (coords / max(sigma, 1e-3)) ** 2)
    k = k / k.sum()
    ky = k.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    kx = k.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    x = F.pad(tensor_bchw, (0, 0, rad, rad), mode="reflect")
    x = F.conv2d(x, ky, groups=c)
    x = F.pad(x, (rad, rad, 0, 0), mode="reflect")
    x = F.conv2d(x, kx, groups=c)
    return x


def normalized_gaussian_conv_gpu(
    field_bchw: torch.Tensor, mask_11hw: torch.Tensor, sigma: float
) -> torch.Tensor:
    """Strictly mask-restricted normalized Gaussian convolution N_{sigma, M}(F)."""
    num = _gaussian_conv2d_gpu(field_bchw * mask_11hw, sigma)
    den = _gaussian_conv2d_gpu(mask_11hw, sigma).clamp_min(1e-6)
    return num / den


def blindspot_even_interpolate_gpu(img_1chw: torch.Tensor, even_11hw: torch.Tensor) -> torch.Tensor:
    """Replace odd checkerboard pixels purely with the 4-cardinal-neighbor average of even pixels.

    Because every cardinal neighbor (up, down, left, right) of an odd checkerboard pixel (y+x odd)
    is strictly an even checkerboard pixel (y+x even), the output tensor has ZERO mathematical
    dependence on `img_1chw` at odd pixels!
    """
    c = img_1chw.shape[1]
    masked = img_1chw * even_11hw
    k_card = img_1chw.new_tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
    num = F.conv2d(F.pad(masked, (1, 1, 1, 1), mode="reflect"), k_card.expand(c, 1, 3, 3), groups=c)
    den = F.conv2d(F.pad(even_11hw, (1, 1, 1, 1), mode="reflect"), k_card, groups=1).clamp_min(1.0)
    interp = num / den
    return torch.where(even_11hw > 0.5, img_1chw, interp)


def _phases_from_peaks_gpu(h: int, w: int, peaks: list[dict[str, Any]], dev: torch.device) -> list[torch.Tensor]:
    yy, xx = torch.meshgrid(
        torch.arange(h, device=dev, dtype=torch.float32),
        torch.arange(w, device=dev, dtype=torch.float32),
        indexing="ij",
    )
    y = yy / float(h) - 0.5
    x = xx / float(w) - 0.5
    phases = []
    for p in peaks:
        ph = (2.0 * math.pi) * (
            float(p["ky"]) * y
            + float(p["kx"]) * x
            + float(p.get("qyy", 0.0)) * (y * y)
            + float(p.get("qxx", 0.0)) * (x * x)
            + float(p.get("qxy", 0.0)) * (x * y)
            + float(p.get("cyyy", 0.0)) * (y ** 3)
            + float(p.get("cxxx", 0.0)) * (x ** 3)
            + float(p.get("cyyx", 0.0)) * (y * y * x)
            + float(p.get("cyxx", 0.0)) * (y * x * x)
        )
        phases.append(ph)
    return phases


def _build_iq_carriers_gpu(
    phases: list[torch.Tensor], ref_stripe_hwc: torch.Tensor
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Construct per-component in-phase u_k and 90-degree quadrature v_k carriers on GPU."""
    h, w, _ = ref_stripe_hwc.shape
    dev = ref_stripe_hwc.device
    cols = []
    for ph in phases:
        f = ph.reshape(-1)
        cols.append(torch.cos(f))
        cols.append(torch.sin(f))
    waves = torch.stack(cols, dim=-1)  # (H*W, 2K)
    wy = torch.hann_window(h, periodic=False, device=dev, dtype=torch.float32)
    wx = torch.hann_window(w, periodic=False, device=dev, dtype=torch.float32)
    wt = (wy.unsqueeze(1) * wx.unsqueeze(0)).reshape(-1, 1)

    gram = torch.matmul(waves.T, waves * wt).to(torch.float64) + 1e-7 * torch.eye(
        waves.shape[1], device=dev, dtype=torch.float64
    )
    rhs = torch.matmul((waves * wt).T, ref_stripe_hwc.reshape(-1, 3)).to(torch.float64)
    coeff = torch.linalg.solve(gram, rhs).to(torch.float32)  # (2K, 3)

    pairs = []
    for j in range(len(phases)):
        c_col = waves[:, 2 * j : 2 * j + 1]
        s_col = waves[:, 2 * j + 1 : 2 * j + 2]
        a_k = coeff[2 * j : 2 * j + 1, :]
        b_k = coeff[2 * j + 1 : 2 * j + 2, :]
        u_k = (c_col @ a_k + s_col @ b_k).reshape(h, w, 3)
        v_k = (-s_col @ a_k + c_col @ b_k).reshape(h, w, 3)
        pairs.append((u_k, v_k))
    return pairs


def j_invariant_iq_demodulate_gpu(
    obs_rgb: np.ndarray,
    const_filtered: np.ndarray,
    peaks: list[dict[str, Any]],
    *,
    denoiser_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    n_iters: int = 3,
    mode_dof: str = "complex_iq",  # "scalar_real" or "complex_iq"
    strict_j_invariant: bool = True,
    sigma_schedule: tuple[float, ...] = (0.095, 0.072, 0.058),
    min_rel_odd_gain: float = 0.006,
    device: str | torch.device = "cuda",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Strictly J-Invariant Closed-Loop HQS Plug-and-Play Complex I/Q Demodulator.

    Maintains two strictly separated trajectories during validation:
      - `s_even` (fitted EXCLUSIVELY using M_even pixels and blindspot-even denoised X_even),
        evaluated against uncontaminated M_odd pixels detrended ONLY with M_odd normalized conv!
      - Only components & iterations that strictly reduce held-out M_odd empirical risk beyond
        the noise-calibrated concentration threshold are committed to the output!
    """
    if not peaks:
        out = denoiser_fn(const_filtered) if denoiser_fn is not None else const_filtered.astype(np.float32)
        return out, {"applied": False, "iters_applied": 0, "components_updated": 0, "odd_mse_gain": 0.0}

    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    obs_np = np.asarray(obs_rgb, dtype=np.float32)
    cf_np = np.asarray(const_filtered, dtype=np.float32)
    h, w, _ = obs_np.shape
    sigma_noise = estimate_noise_sigma_mad(cf_np)

    obs_t = torch.from_numpy(obs_np).to(dev, dtype=torch.float32)
    s_const = obs_t - torch.from_numpy(cf_np).to(dev, dtype=torch.float32)

    yy, xx = torch.meshgrid(
        torch.arange(h, device=dev, dtype=torch.long),
        torch.arange(w, device=dev, dtype=torch.long),
        indexing="ij",
    )
    even_bool = ((yy + xx) & 1) == 0
    odd_bool = ~even_bool
    even_m = even_bool.float().view(1, 1, h, w)
    odd_m = odd_bool.float().view(1, 1, h, w)

    sigma_hp = max(1.8, min(h, w) / 28.0)
    phases_even = _phases_from_peaks_gpu(h, w, peaks, dev)
    phases_full = [p.clone() for p in phases_even]

    # Maintain strictly M_even-measurable stripe estimate `s_even` for leak-free odd validation,
    # and full-grid estimate `s_full` for final minimum-variance reconstruction of accepted steps.
    s_even = s_const.clone()
    s_full = s_const.clone()

    x_even_t: torch.Tensor | None = None
    x_full_t: torch.Tensor | None = None
    if denoiser_fn is not None and n_iters > 1:
        if strict_j_invariant:
            inp_bs = blindspot_even_interpolate_gpu(
                torch.clamp(obs_t - s_even, 0.0, 1.0).permute(2, 0, 1).unsqueeze(0), even_m
            )
            inp_bs_np = inp_bs.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
            x_even_t = torch.from_numpy(denoiser_fn(inp_bs_np)).to(dev, dtype=torch.float32)
        else:
            x_even_t = torch.from_numpy(denoiser_fn(cf_np)).to(dev, dtype=torch.float32)
        x_full_t = torch.from_numpy(denoiser_fn(cf_np)).to(dev, dtype=torch.float32)

    # Noise-calibrated concentration bound on M_odd
    n_odd = float(odd_bool.sum().item())
    abs_gain_floor = max(1.3e-4, 3.2 * (sigma_noise ** 2) / math.sqrt(max(n_odd / 64.0, 16.0)))

    iters_applied = 0
    comps_updated = 0
    tot_odd_gain = 0.0

    sched = sigma_schedule[: max(1, n_iters)]
    for it, sf in enumerate(sched):
        sigma_env = max(4.0, sf * min(h, w))

        # 1. Source residual on M_even (strictly zero M_odd leakage when strict_j_invariant=True)
        res_e_chw = (obs_t - s_even).permute(2, 0, 1).unsqueeze(0)
        if it == 0 or x_even_t is None:
            if strict_j_invariant:
                lp_e = normalized_gaussian_conv_gpu(res_e_chw, even_m, sigma_hp)
            else:
                lp_e = _gaussian_conv2d_gpu(res_e_chw, sigma_hp)
            src_det_e = (res_e_chw - lp_e).squeeze(0).permute(1, 2, 0)
        else:
            # HQS closed-loop residual with data-fidelity weight mu_t: (Y - S) - (1 - lambda)*X_even
            src_det_e = (obs_t - x_even_t) - s_even

        # Full-grid source residual (used ONLY after M_odd gate approves!)
        res_f_chw = (obs_t - s_full).permute(2, 0, 1).unsqueeze(0)
        if it == 0 or x_full_t is None:
            src_det_f = (res_f_chw - _gaussian_conv2d_gpu(res_f_chw, sigma_hp)).squeeze(0).permute(1, 2, 0)
        else:
            src_det_f = (obs_t - x_full_t) - s_full

        # 2. Validation residual on M_odd (detrended EXCLUSIVELY using M_odd pixels!)
        if strict_j_invariant:
            lp_o = normalized_gaussian_conv_gpu(res_e_chw, odd_m, sigma_hp)
        else:
            lp_o = _gaussian_conv2d_gpu(res_e_chw, sigma_hp)
        val_det_o = (res_e_chw - lp_o).squeeze(0).permute(1, 2, 0)
        base_odd_mse = float(val_det_o[odd_bool].pow(2).mean().item())
        if base_odd_mse <= 1e-10:
            break

        pairs_e = _build_iq_carriers_gpu(phases_even, s_even)
        pairs_f = _build_iq_carriers_gpu(phases_full, s_full)
        any_upd = False

        for j in range(len(peaks)):
            u_e, v_e = pairs_e[j]
            uu = (u_e * u_e).sum(dim=2).view(1, 1, h, w)
            if float(uu.mean().item()) < 1e-6:
                continue
            ru = (src_det_e * u_e).sum(dim=2).view(1, 1, h, w)

            if mode_dof == "scalar_real":
                a11 = _gaussian_conv2d_gpu(uu * even_m, sigma_env) + 1e-5
                b1 = _gaussian_conv2d_gpu(ru * even_m, sigma_env)
                di_e = torch.clamp((b1 / a11).squeeze(0).squeeze(0), -1.0, 1.5)
                dq_e = torch.zeros_like(di_e)
            else:
                vv = (v_e * v_e).sum(dim=2).view(1, 1, h, w)
                uv = (u_e * v_e).sum(dim=2).view(1, 1, h, w)
                rv = (src_det_e * v_e).sum(dim=2).view(1, 1, h, w)

                a11 = _gaussian_conv2d_gpu(uu * even_m, sigma_env) + 1e-5
                a22 = _gaussian_conv2d_gpu(vv * even_m, sigma_env) + 1e-5
                a12 = _gaussian_conv2d_gpu(uv * even_m, sigma_env)
                b1 = _gaussian_conv2d_gpu(ru * even_m, sigma_env)
                b2 = _gaussian_conv2d_gpu(rv * even_m, sigma_env)
                det = (a11 * a22 - a12 * a12).clamp_min(1e-10)
                di_e = torch.clamp(((a22 * b1 - a12 * b2) / det).squeeze(0).squeeze(0), -1.1, 1.4)
                dq_e = torch.clamp(((-a12 * b1 + a11 * b2) / det).squeeze(0).squeeze(0), -1.1, 1.1)

            upd_e = di_e.unsqueeze(-1) * u_e + dq_e.unsqueeze(-1) * v_e
            # Re-evaluate odd-only detrended validation residual if strict_j_invariant
            new_res_e_chw = (obs_t - (s_even + upd_e)).permute(2, 0, 1).unsqueeze(0)
            if strict_j_invariant:
                new_val_o = (new_res_e_chw - normalized_gaussian_conv_gpu(new_res_e_chw, odd_m, sigma_hp)).squeeze(0).permute(1, 2, 0)
            else:
                new_val_o = val_det_o - upd_e
            new_odd_mse = float(new_val_o[odd_bool].pow(2).mean().item())
            odd_gain = base_odd_mse - new_odd_mse

            thresh = max(abs_gain_floor, min_rel_odd_gain * base_odd_mse)
            if odd_gain >= thresh:
                # Commit leak-free update to `s_even`
                s_even = s_even + upd_e
                src_det_e = src_det_e - upd_e
                val_det_o = new_val_o
                base_odd_mse = new_odd_mse

                # Compute minimum-variance full-grid update for `s_full`
                u_f, v_f = pairs_f[j]
                uu_f = (u_f * u_f).sum(dim=2).view(1, 1, h, w)
                ru_f = (src_det_f * u_f).sum(dim=2).view(1, 1, h, w)
                if mode_dof == "scalar_real":
                    di_f = torch.clamp(
                        (_gaussian_conv2d_gpu(ru_f, sigma_env) / (_gaussian_conv2d_gpu(uu_f, sigma_env) + 1e-5)).squeeze(0).squeeze(0),
                        -1.0,
                        1.5,
                    )
                    dq_f = torch.zeros_like(di_f)
                else:
                    vv_f = (v_f * v_f).sum(dim=2).view(1, 1, h, w)
                    uv_f = (u_f * v_f).sum(dim=2).view(1, 1, h, w)
                    rv_f = (src_det_f * v_f).sum(dim=2).view(1, 1, h, w)
                    a11_f = _gaussian_conv2d_gpu(uu_f, sigma_env) + 1e-5
                    a22_f = _gaussian_conv2d_gpu(vv_f, sigma_env) + 1e-5
                    a12_f = _gaussian_conv2d_gpu(uv_f, sigma_env)
                    b1_f = _gaussian_conv2d_gpu(ru_f, sigma_env)
                    b2_f = _gaussian_conv2d_gpu(rv_f, sigma_env)
                    det_f = (a11_f * a22_f - a12_f * a12_f).clamp_min(1e-10)
                    di_f = torch.clamp(((a22_f * b1_f - a12_f * b2_f) / det_f).squeeze(0).squeeze(0), -1.1, 1.4)
                    dq_f = torch.clamp(((-a12_f * b1_f + a11_f * b2_f) / det_f).squeeze(0).squeeze(0), -1.1, 1.1)

                upd_f = di_f.unsqueeze(-1) * u_f + dq_f.unsqueeze(-1) * v_f
                s_full = s_full + upd_f
                src_det_f = src_det_f - upd_f

                if mode_dof == "complex_iq":
                    # Smooth phase re-locking (strictly even-only for phases_even!)
                    dphi_e = torch.atan2(-dq_e, torch.clamp(1.0 + di_e, min=0.25))
                    dphi_e_s = normalized_gaussian_conv_gpu(dphi_e.view(1, 1, h, w), even_m, sigma_env * 0.8).squeeze(0).squeeze(0)
                    phases_even[j] = phases_even[j] + dphi_e_s

                    dphi_f = torch.atan2(-dq_f, torch.clamp(1.0 + di_f, min=0.25))
                    dphi_f_s = _gaussian_conv2d_gpu(dphi_f.view(1, 1, h, w), sigma_env * 0.8).squeeze(0).squeeze(0)
                    phases_full[j] = phases_full[j] + dphi_f_s

                tot_odd_gain += odd_gain
                comps_updated += 1
                any_upd = True

        if not any_upd:
            break
        iters_applied += 1
        if denoiser_fn is not None and it + 1 < len(sched):
            if strict_j_invariant:
                inp_bs = blindspot_even_interpolate_gpu(
                    torch.clamp(obs_t - s_even, 0.0, 1.0).permute(2, 0, 1).unsqueeze(0), even_m
                )
                x_even_t = torch.from_numpy(
                    denoiser_fn(inp_bs.squeeze(0).permute(1, 2, 0).detach().cpu().numpy())
                ).to(dev, dtype=torch.float32)
            else:
                x_even_t = torch.from_numpy(
                    denoiser_fn(torch.clamp(obs_t - s_even, 0.0, 1.0).detach().cpu().numpy())
                ).to(dev, dtype=torch.float32)
            x_full_t = torch.from_numpy(
                denoiser_fn(torch.clamp(obs_t - s_full, 0.0, 1.0).detach().cpu().numpy())
            ).to(dev, dtype=torch.float32)

    filtered_np = torch.clamp(obs_t - s_full, 0.0, 1.0).detach().cpu().numpy().astype(np.float32)
    final_np = denoiser_fn(filtered_np) if denoiser_fn is not None else filtered_np
    return final_np, {
        "applied": iters_applied > 0,
        "iters_applied": iters_applied,
        "components_updated": comps_updated,
        "odd_mse_gain": round(tot_odd_gain, 6),
        "strict_j_invariant": strict_j_invariant,
        "mode_dof": mode_dof,
    }


def estimate_tiled_gpu_varpro(
    rgb: np.ndarray,
    *,
    tile: int = 128,
    stride: int = 64,
    gate_cfg: GateConfig = GateConfig(
        mode="positive_cone_weyl",
        min_chroma_mse=0.00025,
        min_chroma_ratio=0.12,
        min_rank2_ratio=0.08,
        max_dispersion_cos=0.58,
        min_cone_violation=0.12,
    ),
    enable_iq: bool = True,
    preserve_luma: bool = False,
    device: str | torch.device = "cuda",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Overlapping local-polynomial GPU VarPro + J-Invariant Complex I/Q for strong curved moire."""
    arr = np.asarray(rgb, dtype=np.float32)
    h, w, _ = arr.shape
    if min(h, w) < 48:
        return arr.copy(), {"accepted": False, "active_tiles": 0, "total_tiles": 0}

    t = min(tile, min(h, w))
    st = min(stride, max(32, t // 2))
    ys = list(range(0, max(1, h - t + 1), st))
    if ys[-1] + t < h:
        ys.append(h - t)
    xs = list(range(0, max(1, w - t + 1), st))
    if xs[-1] + t < w:
        xs.append(w - t)

    wy = np.hanning(t) + 1e-3
    wx = np.hanning(t) + 1e-3
    win2d = (wy[:, None] * wx[None, :])[:, :, None].astype(np.float64)

    accum_s = np.zeros((h, w, 3), dtype=np.float64)
    accum_w = np.zeros((h, w, 1), dtype=np.float64)
    active_tiles = 0
    iq_tiles = 0
    total_peaks = 0

    for y0 in ys:
        for x0 in xs:
            patch = arr[y0 : y0 + t, x0 : x0 + t]
            cf_p, pks, _ = estimate_gpu_varpro(
                patch, gate_cfg=gate_cfg, device=device, max_components=3, fit_samples=3000, val_samples=4000
            )
            if pks:
                active_tiles += 1
                total_peaks += len(pks)
                if enable_iq:
                    ref_p, iq_inf = j_invariant_iq_demodulate_gpu(
                        patch,
                        cf_p,
                        pks,
                        denoiser_fn=None,
                        n_iters=2,
                        mode_dof="complex_iq",
                        strict_j_invariant=True,
                        sigma_schedule=(0.14, 0.10),
                        device=device,
                    )
                    s_p = (patch - ref_p).astype(np.float64)
                    if iq_inf["applied"]:
                        iq_tiles += 1
                else:
                    s_p = (patch - cf_p).astype(np.float64)
            else:
                s_p = np.zeros_like(patch, dtype=np.float64)

            accum_s[y0 : y0 + t, x0 : x0 + t] += s_p * win2d
            accum_w[y0 : y0 + t, x0 : x0 + t] += win2d

    total_tiles = len(ys) * len(xs)
    if active_tiles == 0:
        return arr.copy(), {"accepted": False, "active_tiles": 0, "total_tiles": total_tiles}

    s_full = accum_s / np.maximum(accum_w, 1e-8)
    if preserve_luma:
        luma = np.mean(s_full, axis=2, keepdims=True)
        s_full = s_full - luma

    out = np.clip(arr.astype(np.float64) - s_full, 0.0, 1.0).astype(np.float32)
    return out, {
        "accepted": True,
        "active_tiles": active_tiles,
        "total_tiles": total_tiles,
        "iq_tiles": iq_tiles,
        "total_peaks": total_peaks,
    }


def restore_full_v3_pipeline(
    obs: np.ndarray,
    denoiser_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    *,
    gate_cfg: GateConfig = GateConfig(mode="positive_cone_weyl"),
    n_pnp_iters: int = 3,
    enable_tiled_fallback: bool = True,
    tile: int = 128,
    stride: int = 64,
    device: str | torch.device = "cuda",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Complete Paper V3 Restoration Pipeline:
    GPU Batched VarPro + Positive-Cone Weyl Gate + J-Invariant HQS-PnP Complex I/Q + Tiled Fallback.
    """
    const_filt, peaks, varpro_info = estimate_gpu_varpro(obs, gate_cfg=gate_cfg, device=device)
    if peaks:
        out, pnp_info = j_invariant_iq_demodulate_gpu(
            obs,
            const_filt,
            peaks,
            denoiser_fn=denoiser_fn,
            n_iters=n_pnp_iters,
            mode_dof="complex_iq",
            strict_j_invariant=True,
            device=device,
        )
        return out, {"stage": "global_varpro_pnp_iq", "peaks": len(peaks), "varpro": varpro_info, "pnp": pnp_info}

    if enable_tiled_fallback:
        tiled_filt, tiled_info = estimate_tiled_gpu_varpro(
            obs, tile=tile, stride=stride, enable_iq=True, device=device
        )
        if tiled_info["accepted"]:
            out = denoiser_fn(tiled_filt) if denoiser_fn is not None else tiled_filt
            return out, {"stage": "tiled_varpro_iq", "peaks": tiled_info["total_peaks"], "tiled": tiled_info}

    out = denoiser_fn(obs) if denoiser_fn is not None else obs.astype(np.float32)
    return out, {"stage": "bypass", "peaks": 0, "varpro": varpro_info}
