"""Lambertian Positive-Orthant Cone & Weyl Finite-Sample Perturbation Subspace Gate.

Implements Theorem 1 of Paper V3:
  Under a colored Lambertian periodic surface with reflectance alpha in R_+^3 and
  bounded inter-channel optical/subsampling phase dispersion |eps_c - eps_c'| <= eps_max < pi/2:
    1. Pairwise active channel phasor cosine satisfies Gamma_{cc'}(C_k) >= cos(eps_max) > 0.
    2. By Perron-Frobenius on G = C_k^T C_k >= 0, the dominant right singular vector v_1
       lies strictly in +-R_+^3, giving zero positive-orthant cone distance delta_cone(v_1) = 0.
    3. Finite-sample WLS noise perturbation is bounded via 2D Haar HH1 MAD noise estimation
       and Weyl / Davis-Kahan singular subspace bounds.

Provides both NumPy reference functions and batched PyTorch (CPU/CUDA) implementations.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch


@dataclass(frozen=True)
class GateConfig:
    mode: str = "positive_cone_weyl"  # "none", "chroma_only", "fixed_rank2", "positive_cone_weyl"
    min_chroma_mse: float = 0.00025
    min_chroma_ratio: float = 0.10
    min_rank2_ratio: float = 0.06
    max_dispersion_cos: float = 0.60   # cos(53.1 deg): protects optical dispersion & 4:2:0 subsampling
    min_cone_violation: float = 0.12   # captures Rank-1 & Rank-2 opponent-phase chromatic aliasing
    weyl_kappa: float = 3.5            # finite-sample Weyl singular value noise multiplier
    active_channel_rel: float = 0.18   # channel activity threshold relative to strongest channel
    max_harmonic2_ratio: float = 0.32  # square-wave step-edge guard for Rank-1 opponent branch
    two_color_fraction: float = 0.37  # development wallpaper envelope rounded up with margin


def estimate_noise_sigma_mad(rgb: np.ndarray) -> float:
    """Estimate per-pixel high-frequency noise std via 2D Haar HH1 wavelet MAD."""
    arr = np.asarray(rgb, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB array, got {arr.shape}")
    h = (arr.shape[0] // 2) * 2
    w = (arr.shape[1] // 2) * 2
    if h < 4 or w < 4:
        return 1.0 / 255.0
    a = arr[:h, :w, :]
    hh = 0.5 * (a[0::2, 0::2] - a[0::2, 1::2] - a[1::2, 0::2] + a[1::2, 1::2])
    sigma = float(np.median(np.abs(hh))) / 0.67448975
    return max(sigma, 1.0 / 255.0)


def estimate_noise_sigma_mad_torch(rgb_chw: torch.Tensor) -> torch.Tensor:
    """Batched or single CHW/BCHW 2D Haar HH1 MAD noise std estimator on GPU/CPU."""
    x = rgb_chw.float()
    squeeze = False
    if x.ndim == 3:
        x = x.unsqueeze(0)
        squeeze = True
    b, c, h, w = x.shape
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    a = x[:, :, :h2, :w2]
    hh = 0.5 * (a[:, :, 0::2, 0::2] - a[:, :, 0::2, 1::2] - a[:, :, 1::2, 0::2] + a[:, :, 1::2, 1::2])
    med = hh.abs().reshape(b, -1).median(dim=1).values
    sigma = torch.clamp(med / 0.67448975, min=1.0 / 255.0)
    return sigma[0] if squeeze else sigma


def compute_subspace_invariants(
    wave_rgb: np.ndarray,
    c_pair: np.ndarray,
    *,
    sigma_noise: float = 0.01,
    n_eff: float = 16384.0,
    weyl_kappa: float = 3.5,
    active_channel_rel: float = 0.18,
    harmonic2_energy_ratio: float = 0.0,
) -> dict[str, float]:
    """Compute exact 2x3 phasor subspace invariants for component k."""
    if c_pair.shape != (2, 3):
        raise ValueError(f"c_pair must have shape (2, 3), got {c_pair.shape}")

    total_mse = float(np.mean(wave_rgb ** 2))
    if total_mse <= 1e-12:
        return {
            "total_mse": 0.0,
            "chroma_mse": 0.0,
            "chroma_ratio": 0.0,
            "sigma1": 0.0,
            "sigma2": 0.0,
            "rank2_ratio": 0.0,
            "cone_violation": 0.0,
            "min_phasor_cos": 1.0,
            "tau_weyl": 0.0,
            "harmonic2_ratio": 0.0,
        }

    chroma = wave_rgb - wave_rgb.mean(axis=1, keepdims=True)
    chroma_mse = float(np.mean(chroma ** 2))
    chroma_ratio = chroma_mse / total_mse

    _, sv, vt = np.linalg.svd(c_pair.astype(np.float64), full_matrices=False)
    sigma1 = float(sv[0])
    sigma2 = float(sv[1]) if len(sv) > 1 else 0.0
    rank2_ratio = sigma2 / (sigma1 + 1e-12)

    v1 = vt[0]
    cone_pos = float(np.linalg.norm(np.maximum(0.0, -v1)))
    cone_neg = float(np.linalg.norm(np.maximum(0.0, v1)))
    cone_viol = min(cone_pos, cone_neg)

    tau_weyl = float(weyl_kappa * sigma_noise * np.sqrt(2.0 / max(n_eff, 16.0)))

    ch_norms = np.linalg.norm(c_pair, axis=0)
    max_norm = float(ch_norms.max())
    act_thresh = max(2.0 * tau_weyl, active_channel_rel * max_norm)
    active_idx = np.where(ch_norms >= act_thresh)[0]

    min_cos = 1.0
    if len(active_idx) >= 2:
        for i in range(len(active_idx)):
            for j in range(i + 1, len(active_idx)):
                ca, cb = int(active_idx[i]), int(active_idx[j])
                cs = float(np.dot(c_pair[:, ca], c_pair[:, cb]) / (ch_norms[ca] * ch_norms[cb] + 1e-12))
                min_cos = min(min_cos, cs)
    elif len(active_idx) == 1:
        # Single-channel periodic modulation (e.g., pure R or pure B): compare against weakest other channel if above noise
        rem = [c for c in range(3) if c != int(active_idx[0])]
        ca = int(active_idx[0])
        for cb in rem:
            if ch_norms[cb] > 1.5 * tau_weyl:
                cs = float(np.dot(c_pair[:, ca], c_pair[:, cb]) / (ch_norms[ca] * ch_norms[cb] + 1e-12))
                min_cos = min(min_cos, cs)

    return {
        "total_mse": total_mse,
        "chroma_mse": chroma_mse,
        "chroma_ratio": chroma_ratio,
        "sigma1": sigma1,
        "sigma2": sigma2,
        "rank2_ratio": rank2_ratio,
        "cone_violation": cone_viol,
        "min_phasor_cos": min_cos,
        "tau_weyl": tau_weyl,
        "harmonic2_ratio": float(harmonic2_energy_ratio),
    }


def evaluate_subspace_gate(
    wave_rgb: np.ndarray,
    c_pair: np.ndarray,
    cfg: GateConfig,
    *,
    sigma_noise: float = 0.01,
    n_eff: float = 16384.0,
    harmonic2_energy_ratio: float = 0.0,
) -> tuple[bool, str, dict[str, float]]:
    """Evaluate component k under the configured physical subspace gate."""
    inv = compute_subspace_invariants(
        wave_rgb,
        c_pair,
        sigma_noise=sigma_noise,
        n_eff=n_eff,
        weyl_kappa=cfg.weyl_kappa,
        active_channel_rel=cfg.active_channel_rel,
        harmonic2_energy_ratio=harmonic2_energy_ratio,
    )
    if inv["total_mse"] <= 1e-12:
        return False, "zero_energy", inv

    if cfg.mode == "none":
        return True, "accepted_ungated", inv

    # Stage 1: Achromatic repeating structure protection
    if inv["chroma_mse"] < max(cfg.min_chroma_mse, cfg.min_chroma_ratio * inv["total_mse"]):
        return False, "rejected_achromatic", inv

    if cfg.mode == "chroma_only":
        return True, "accepted_chroma_only", inv

    if cfg.mode == "fixed_rank2":
        if inv["rank2_ratio"] < cfg.min_rank2_ratio:
            return False, "rejected_rank1", inv
        return True, "accepted_fixed_rank2", inv

    if cfg.mode == "rank2_or_opponent" and inv["rank2_ratio"] >= cfg.min_rank2_ratio:
        return True, "accepted_fixed_rank2", inv

    if cfg.mode in ("positive_cone_weyl", "rank2_or_opponent"):
        sigma1 = inv["sigma1"]
        sigma2 = inv["sigma2"]
        tau_w = inv["tau_weyl"]
        cone_floor = max(cfg.min_cone_violation, np.sqrt(2.0) * tau_w / (sigma1 + 1e-12))

        # Branch A: Perron-Frobenius Positive-Orthant Cone Violation (captures 120-deg & 180-deg opponent moire)
        if inv["cone_violation"] > cone_floor:
            # If nearly Rank-1 (r2 < 0.08), ensure it is bandlimited aliasing rather than a sharp two-color step edge
            if inv["rank2_ratio"] < 0.08 and inv["harmonic2_ratio"] > cfg.max_harmonic2_ratio:
                return False, "rejected_step_edge_harmonic", inv
            return True, "accepted_opponent_cone", inv

        # Branch B: Noise-Adaptive Rank-2 + Wide-Angle Phasor Dispersion (rejects optical dispersion <= eps_max)
        passes_weyl_rank2 = sigma2 > max(tau_w, cfg.min_rank2_ratio * sigma1)
        cos_bound = cfg.max_dispersion_cos - 2.0 * tau_w / (sigma1 + 1e-12)
        if passes_weyl_rank2 and inv["min_phasor_cos"] < cos_bound:
            return True, "accepted_wide_phasor_rank2", inv

        return False, "rejected_lambertian_dispersion_cone", inv

    raise ValueError(f"Unknown GateConfig.mode: {cfg.mode}")
