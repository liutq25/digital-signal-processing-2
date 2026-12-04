"""Verify that a global carrier also predicts oscillations away from a single printed material."""
import cv2
import numpy as np

from pnp_varpro import _phases_from_peaks
from paper_v3.src.adaptive_varpro import FROZEN_CONTEXT
from paper_v3.src.component_varpro import reference_selection
from paper_v3.src.contextual_varpro import blur, fit_context, subtract_context
from paper_v3.src.cycle_validation import MIN_CYCLE_SCORE, cross_cycle_score
from paper_v3.src.gpu_varpro import estimate_gpu_varpro
from paper_v3.src.positive_cone_gate import GateConfig, estimate_noise_sigma_mad
from paper_v3.src.regional_amplitude import subtract_components


def structured_support(image, residual, wave, field, phase, noise):
    h, w = phase.shape
    sigma = max(4.0, min(h, w)/25)
    background = blur(residual, 1.25*sigma)
    yy, xx = np.mgrid[:h, :w]
    plane = np.stack((np.ones_like(phase), yy/h, xx/w), axis=-1)
    coarse = plane[::4, ::4]
    design = coarse.reshape(-1, 3)
    colors = background[::4, ::4].reshape(-1, 3)
    # The outer Gaussian boundary can retain an incomplete period even on a uniform print.
    interior = np.s_[3:-3, 3:-3]
    inner_x = coarse[interior].reshape(-1, 3)
    inner_rgb = background[::4, ::4][interior].reshape(-1, 3)
    if len(inner_x) < 12:
        return {"single_material": True, "predicts_elsewhere": False}
    global_fit = np.linalg.lstsq(inner_x, inner_rgb, rcond=None)[0]
    nonplanar = float(np.quantile(np.sqrt(np.mean((inner_rgb - inner_x @ global_fit)**2, axis=1)), 0.95))
    power = (field**2).sum(2)
    weights = blur(power, 2.0)[::4, ::4].ravel()
    if float(weights.sum()) < 1e-8:
        return {"single_material": True, "predicts_elsewhere": False}
    threshold = max(0.010, 0.25*noise)
    # A strong response can lie on the boundary of a print. Hypothesize its
    # color plane from several interiors and use carrier energy to choose it.
    ids = np.arange(len(design)).reshape(coarse.shape[:2])
    best = -1.0
    for band in np.array_split(ids, 4, axis=0):
        for patch in np.array_split(band, 4, axis=1):
            indices = patch.ravel()
            local = np.linalg.lstsq(design[indices], colors[indices], rcond=None)[0]
            inside = np.mean((colors - design @ local)**2, axis=1) <= threshold**2
            mass = float(weights[inside].sum())
            if mass > best:
                best, coeff = mass, local
    distance = np.sqrt(np.mean((background - plane @ coeff)**2, axis=2))
    # A blurred seam alone cannot establish support on a second background.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    active = cv2.erode((distance > 2.5*threshold).astype(np.uint8), kernel).astype(bool)
    cycles = np.floor(phase/(2*np.pi)).astype(np.int64)
    folds = cycles % 2
    carrier = wave - blur(wave, sigma)
    isolated = residual + field
    detail = isolated - blur(isolated, sigma)
    raw_detail = image - blur(image, sigma)
    local_energy = blur((carrier**2).sum(2), sigma)
    raw_gain = blur((raw_detail*carrier).sum(2), sigma) / np.maximum(local_energy, 1e-8)
    fitted_gain = blur((field*carrier).sum(2), sigma) / np.maximum(local_energy, 1e-8)
    counts, periods, gains, medians = [], [], [], []
    for parity in (0, 1):
        mask = active & (folds == parity)
        counts.append(int(mask.sum()))
        _, pixels = np.unique(cycles[mask], return_counts=True)
        periods.append(int((pixels >= 4).sum()))
        energy = float((carrier[mask]**2).sum())
        gains.append(float((detail[mask]*carrier[mask]).sum()) / max(energy, 1e-9))
        medians.append(float(np.median(raw_gain[mask])) if counts[-1] else 0.0)
    near_fraction = float(power[distance <= threshold].sum() / max(float(power.sum()), 1e-9))
    pervasive = (np.quantile(fitted_gain, 0.10) >= 0.30 and np.quantile(raw_gain, 0.10) >= 0.30
                 and nonplanar >= max(0.006, 0.18*noise))
    return {"fold_pixels": counts, "fold_periods": periods, "fold_gains": gains, "raw_medians": medians,
            "near_fraction": near_fraction, "nonplanar": nonplanar, "pervasive": bool(pervasive),
            "single_material": near_fraction >= 0.50,
            "predicts_elsewhere": bool(pervasive or (min(counts) >= 48 and min(periods) >= 3
                                                     and min(gains) >= 0.30 and min(medians) >= 0.30))}


def colliding_peaks(peaks, phases):
    """Flag near-coincident proposals when their phase tracks also agree over an image quadrant."""
    flags = [False] * len(peaks)
    for i, first in enumerate(peaks):
        a = np.array([first["ky"], first["kx"]])
        for j in range(i):
            b = np.array([peaks[j]["ky"], peaks[j]["kx"]])
            sign = 1 if a @ b >= 0 else -1
            if np.linalg.norm(a - sign*b) >= 1.0:
                continue
            delta = phases[i][::2, ::2] - sign*phases[j][::2, ::2]
            tracks = np.exp(1j*delta)
            aligned = any(abs(block.mean()) >= 0.70 for band in np.array_split(tracks, 2, axis=0)
                          for block in np.array_split(band, 2, axis=1))
            if aligned:
                flags[i] = flags[j] = True
    return flags


def estimate_structured_rank2(image, *, device="cuda", compare=False):
    image = np.asarray(image, np.float32)
    reference, peaks, details = estimate_gpu_varpro(
        image, gate_cfg=GateConfig(mode="local_rank2_or_opponent"), amplitude_mode="supported_regional",
        return_components=True, device=device)
    waves = details["component_waves"]
    info = {"reference_candidates": len(peaks)}
    if compare:
        info["previous_output"] = reference
    strong = [p["gate_reason"] == "accepted_fixed_rank2" and p["rank2_ratio"] >= 0.12 for p in peaks]
    if any(strong):
        fields, records = fit_context(image, waves)
        selected = reference_selection(peaks, records)
        # When the old rule has no anchor, re-evaluate the same candidate bank.
        # Only genuine rank-two candidates can establish a new anchor.
        if selected is None:
            selected = [False] * len(peaks)
        phases = _phases_from_peaks(image.shape, peaks)
        noise = estimate_noise_sigma_mad(image)
        residual = image - np.sum(fields, axis=0)
        checks = [None] * len(peaks)
        chroma = image - image.mean(axis=2, keepdims=True)
        for j, high in enumerate(strong):
            checks[j] = structured_support(image, residual, waves[j], fields[j], phases[j], noise)
            rec = checks[j]
            if rec["single_material"] and not rec["predicts_elsewhere"]:
                selected[j] = False
            elif high and not selected[j] and rec["predicts_elsewhere"]:
                selected[j] = cross_cycle_score(chroma[::2, ::2], phases[j][::2, ::2]) >= MIN_CYCLE_SCORE
        anchor = any(keep and high for keep, high in zip(selected, strong, strict=True))
        if anchor:
            for j, (peak, rec) in enumerate(zip(peaks, records, strict=True)):
                check = checks[j]
                if not strong[j] and not selected[j] and (not check["single_material"] or check["predicts_elsewhere"]):
                    ev = rec[FROZEN_CONTEXT.evidence_scale]
                    selected[j] = (rec["background_spread"] >= FROZEN_CONTEXT.min_background_spread and
                                   (peak["gate_reason"] == "accepted_fixed_rank2" or
                                    (ev["context_gain"] >= FROZEN_CONTEXT.min_context_gain and
                                     ev["context_fraction"] >= FROZEN_CONTEXT.min_context_fraction)))
            info.update(branch="reference_components", reference_kept=selected, structured_checks=checks)
            kept = [p for p, flag in zip(peaks, selected, strict=True) if flag]
            if all(selected):
                return reference, kept, info
            amp = details["regional_amplitude"]
            gains = np.asarray(amp["tile_gains"])[..., amp["applied"]]
            fields = [w for w, flag in zip(waves, selected, strict=True) if flag]
            filtered, _ = subtract_components(image, fields, gains[..., selected], "regional")
            return filtered, kept, info
    gate = GateConfig(mode="rank2_or_opponent", min_chroma_mse=0.00010, two_color_fraction=-1)
    _, candidates, bank = estimate_gpu_varpro(image, gate_cfg=gate, local_proposals=True,
                                              return_components=True, device=device)
    waves = bank["component_waves"]
    fields, records = fit_context(image, waves)
    filtered, flags = subtract_context(image, fields, records, FROZEN_CONTEXT)
    chroma = image - image.mean(axis=2, keepdims=True)
    input_flags = flags.copy()
    scores = []
    phases = _phases_from_peaks(image.shape, candidates)
    collisions = colliding_peaks(candidates, phases)
    residual = image - np.sum(fields, axis=0) if fields else image
    noise = estimate_noise_sigma_mad(image)
    for j, phase in enumerate(phases):
        if flags[j]:
            value = cross_cycle_score(chroma[::2, ::2], phase[::2, ::2])
            rec = structured_support(image, residual, waves[j], fields[j], phase, noise)
            flags[j] = (value >= MIN_CYCLE_SCORE and not collisions[j] and
                        (not rec["single_material"] or rec["predicts_elsewhere"]))
            scores.append(value)
    kept = [p for p, flag in zip(candidates, flags, strict=True) if flag]
    if flags != input_flags:
        chosen = [w for w, flag in zip(fields, flags, strict=True) if flag]
        filtered = np.clip(image - np.sum(chosen, axis=0), 0, 1) if chosen else image.copy()
    info.update(branch="context", cross_cycle_scores=scores, applied=flags, colliding=collisions)
    return filtered, kept, info
