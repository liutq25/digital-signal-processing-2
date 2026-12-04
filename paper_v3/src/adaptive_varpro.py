"""Blind periodic restoration with separate decisions for rank-two and ambiguous RGB oscillations."""
from __future__ import annotations

from paper_v3.src.contextual_varpro import ContextConfig, estimate_contextual_varpro
from paper_v3.src.gpu_varpro import estimate_gpu_varpro
from paper_v3.src.positive_cone_gate import GateConfig


# Selected on Exp5 development and validation. See results/exp5/selection.json.
FROZEN_CONTEXT = ContextConfig(0.10, 0.30, "fine", 0.025)


def well_resolved_rank2(peaks):
    """Both ratios were used in Exp1. An ambiguous companion peak requires context checking."""
    return (bool(peaks) and all(p["gate_reason"] == "accepted_fixed_rank2" for p in peaks)
            and max(p["rank2_ratio"] for p in peaks) >= 0.12)


def estimate_rank_adaptive(image, *, device="cuda", compare=False):
    reference, reference_peaks, _ = estimate_gpu_varpro(
        image, gate_cfg=GateConfig(mode="local_rank2_or_opponent"),
        amplitude_mode="supported_regional", device=device,
    )
    resolved = well_resolved_rank2(reference_peaks)
    info = {"branch":"rank2" if resolved else "context", "reference_peaks":len(reference_peaks)}
    if compare or not resolved:
        contextual, context_peaks, decision = estimate_contextual_varpro(image, config=FROZEN_CONTEXT, device=device)
        info["context_decision"] = decision
    if compare:
        info["alternatives"] = {"previous":reference, "context":contextual}
    if resolved:
        return reference, reference_peaks, info
    return contextual, context_peaks, info
