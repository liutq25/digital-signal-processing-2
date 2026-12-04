"""Estimate a periodic component only when its phase also appears over independent image structure."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from paper_v3.src.gpu_varpro import estimate_gpu_varpro
from paper_v3.src.positive_cone_gate import GateConfig, estimate_noise_sigma_mad


@dataclass(frozen=True)
class ContextConfig:
    min_context_fraction: float = 0.18
    min_context_gain: float = 0.30
    evidence_scale: str = "coarse"
    min_background_spread: float = 0.0


def blur(field, sigma):
    return cv2.GaussianBlur(field, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def background_spread(background, gain):
    """Color variation at strong matched-filter responses after removing planar shading."""
    sampled = gain[::4, ::4]
    y, x = np.nonzero(sampled >= max(0.30, float(np.quantile(sampled, 0.80))))
    if y.size < 12:
        return 0.0
    design = np.column_stack([np.ones_like(y), y / sampled.shape[0], x / sampled.shape[1]])
    colors = background[4*y, 4*x].astype(np.float64)
    keep = np.ones(len(y), dtype=bool)
    # Trim border mixtures so a single material under smooth shading has low spread.
    for _ in range(3):
        trend = np.linalg.lstsq(design[keep], colors[keep], rcond=None)[0]
        errors = np.sqrt(np.mean((colors - design @ trend) ** 2, axis=1))
        keep = errors <= np.quantile(errors, 0.70)
    return float(np.quantile(errors, 0.75))


def fit_context(image, waves):
    """Estimate local amplitudes jointly. Test each on pixels with orthogonal color detail."""
    if not waves:
        return [], []
    h, w = image.shape[:2]
    k = len(waves)
    sigma = max(4.0, min(h, w) / 25)
    # A local intercept keeps slow lighting changes out of the amplitude estimate.
    mean = blur(image, sigma)
    means = [blur(wave, sigma) for wave in waves]
    gram = np.empty((h, w, k, k), np.float32)
    rhs = np.empty((h, w, k), np.float32)
    for j, wave in enumerate(waves):
        rhs[:, :, j] = blur((image * wave).sum(2), sigma) - (mean * means[j]).sum(2)
        for i in range(j + 1):
            cov = blur((waves[i] * wave).sum(2), sigma) - (means[i] * means[j]).sum(2)
            gram[:, :, i, j] = gram[:, :, j, i] = cov
        gram[:, :, j, j] += 1e-5 + 0.015 * np.maximum(0.0, gram[:, :, j, j])
    gains = np.linalg.solve(gram, rhs[..., None])[..., 0].clip(0, 3.5)
    fields = [wave * gains[:, :, j:j+1] for j, wave in enumerate(waves)]
    residual = image - np.sum(fields, axis=0)
    bands = {"fine": blur(residual, 1.8) - blur(residual, 6.0),
             "coarse": blur(residual, 5.0) - blur(residual, 13.0)}
    noise = estimate_noise_sigma_mad(image)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    records = []
    for j, wave in enumerate(waves):
        sample = wave[::2, ::2].reshape(-1, 3).astype(np.float64)
        _, axes = np.linalg.eigh(sample.T @ sample)
        axis = axes[:, -1].astype(np.float32)
        raw_gain = rhs[:, :, j] / np.maximum(gram[:, :, j, j], 1e-7)
        record = {"background_spread": background_spread(mean, raw_gain)}
        field_power = (fields[j] ** 2).sum(2)
        carrier = wave - means[j]
        isolated = residual + fields[j]
        detail = isolated - blur(isolated, sigma)
        for scale, band in bands.items():
            orthogonal = band - (band @ axis)[..., None] * axis
            contrast = np.sqrt(blur((orthogonal ** 2).sum(2), 2.0).clip(0))
            # Erode so a high-contrast border cannot vouch for an adjacent smooth print.
            textured = cv2.erode(contrast, kernel) > max(0.012, 0.45 * noise)
            active = textured & (gains[:, :, j] >= 0.30)
            dot = float((detail[active] * carrier[active]).sum())
            energy = float((carrier[active] ** 2).sum())
            record[scale] = {
                "context_fraction": float(field_power[textured].sum() / max(float(field_power.sum()), 1e-10)),
                "context_gain": dot / max(energy, 1e-8), "context_pixel_fraction": float(active.mean()),
            }
        records.append(record)
    return fields, records


def subtract_context(image, fields, records, config=ContextConfig()):
    evidence = [r[config.evidence_scale] for r in records]
    keep = [r["context_fraction"] >= config.min_context_fraction and
            r["context_gain"] >= config.min_context_gain and
            rec["background_spread"] >= config.min_background_spread for r, rec in zip(evidence, records)]
    chosen = [field for field, flag in zip(fields, keep) if flag]
    output = np.clip(image - np.sum(chosen, axis=0), 0, 1) if chosen else image.copy()
    return output, keep


def candidate_fields(image, *, device="cuda"):
    gate = GateConfig(mode="rank2_or_opponent", min_chroma_mse=0.00010, two_color_fraction=-1)
    _, peaks, info = estimate_gpu_varpro(image, gate_cfg=gate, device=device, local_proposals=True,
                                         return_components=True)
    fields, records = fit_context(image, info["component_waves"])
    return fields, records, peaks


def estimate_contextual_varpro(image, *, config=ContextConfig(), device="cuda"):
    image = np.asarray(image, np.float32)
    fields, records, peaks = candidate_fields(image, device=device)
    output, keep = subtract_context(image, fields, records, config)
    return output, [p for p, k in zip(peaks, keep) if k], {"candidates": records, "applied": keep}
