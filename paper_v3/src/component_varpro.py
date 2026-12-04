"""Preserve reliable rank-two fits while judging ambiguous companion peaks individually."""
import numpy as np

from paper_v3.src.adaptive_varpro import FROZEN_CONTEXT, well_resolved_rank2
from paper_v3.src.contextual_varpro import estimate_contextual_varpro, fit_context
from paper_v3.src.gpu_varpro import estimate_gpu_varpro
from paper_v3.src.positive_cone_gate import GateConfig
from paper_v3.src.regional_amplitude import subtract_components


def reference_selection(peaks, evidence):
    keep = []
    resolved = False
    for peak, rec in zip(peaks, evidence, strict=True):
        spread = rec["background_spread"] >= FROZEN_CONTEXT.min_background_spread
        if peak["gate_reason"] == "accepted_fixed_rank2":
            accept = spread
            resolved |= accept and peak["rank2_ratio"] >= 0.12
        else:
            context = rec[FROZEN_CONTEXT.evidence_scale]
            accept = (spread and context["context_gain"] >= FROZEN_CONTEXT.min_context_gain
                      and context["context_fraction"] >= FROZEN_CONTEXT.min_context_fraction)
        keep.append(accept)
    return keep if resolved else None


def estimate_components(image, *, device="cuda", compare=False):
    """Return filtered RGB, applied components, and blind decisions. Labels are never required."""
    image = np.asarray(image, dtype=np.float32)
    previous, peaks, detail = estimate_gpu_varpro(
        image, gate_cfg=GateConfig(mode="local_rank2_or_opponent"), amplitude_mode="supported_regional",
        return_components=True, device=device,
    )
    selected = None
    info = {"reference_candidates":len(peaks)}
    if any(p["gate_reason"] == "accepted_fixed_rank2" and p["rank2_ratio"] >= 0.12 for p in peaks):
        waves = detail["component_waves"]
        _, evidence = fit_context(image, waves)
        selected = reference_selection(peaks, evidence)
        info.update(reference_evidence=evidence, reference_kept=selected)
    if selected is None:
        output, kept, context = estimate_contextual_varpro(image, config=FROZEN_CONTEXT, device=device)
        info.update(branch="context", context=context)
    else:
        kept = [p for p, use in zip(peaks, selected) if use]
        info["branch"] = "reference_components"
        output = previous
        if not all(selected):
            # Regional amplitudes refer to all pre-amplitude peaks. Match the
            # retained reference bank before applying its original gains.
            amp = detail["regional_amplitude"]
            gains = np.asarray(amp["tile_gains"])[:, :, amp["applied"]]
            fields = [wave for wave, use in zip(waves, selected) if use]
            output, _ = subtract_components(image, fields, gains[:, :, selected], "regional")
    if compare:
        info["previous_output"] = previous
        info["whole_image_rank_rule"] = well_resolved_rank2(peaks)
    return output, kept, info
