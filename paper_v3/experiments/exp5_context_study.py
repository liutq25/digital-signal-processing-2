"""Scene-paired comparison of content-supported periodic restoration and its ablations."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

from paper_v3.experiments import exp1_positive_cone_ablation as exp
from paper_v3.experiments.exp4_regional_amplitude import phase_r2, roi_mask, score
from paper_v3.experiments.exp5_data import ROOT, matched_cases, source_paths
from paper_v3.src.contextual_varpro import ContextConfig, candidate_fields, subtract_context
from pnp_varpro import _phases_from_peaks
from fetch_paired_moire import digest, write_json

import numpy as np


OUT = exp.V3_ROOT / "results/exp5"
CRITERIA = {
    "mixed": "paired 95% lower bound for full PSNR over the frozen CNN > 0 dB",
    "local": "paired 95% lower bound for ROI PSNR over CNN > 0 dB and mean full PSNR gain > 0",
    "protection": "no full, embedded or plain matched negative loses more than 1 dB versus the same CNN",
    "real": "report paired real scores versus previous system, CNN and ESDNet separately",
}


def load_cnn():
    path = ROOT / "results/factorial/D_511.pt"
    if digest(path) != json.loads(path.with_name("frozen_weights.json").read_bytes())["weights"][path.name]:
        raise ValueError("Frozen CNN checksum mismatch")
    return exp.load_arm("D", 511)


def measure(case, model, configs, previous=True, component_diagnostics=True):
    obs, clean = case.observed, case.clean
    mask = roi_mask(obs.shape, case.roi) if case.roi is not None else None
    def predict(frame):
        return exp.infer(model, exp.tensor_features(exp.input_array(frame)))

    bypass = predict(obs)
    scores = {"input": score(obs, clean, mask), "cnn": score(bypass, clean, mask)}
    row = {"scene": case.scene, "box_y_x_size": case.roi, "scores": scores, "decisions": {}}
    if previous:
        filtered, peaks, _ = exp.estimate_gpu_varpro(obs, gate_cfg=exp.GateConfig(mode="local_rank2_or_opponent"),
                                                     amplitude_mode="supported_regional")
        scores["previous"] = score(predict(filtered), clean, mask) if peaks else scores["cnn"]
    start = perf_counter()
    fields, records, peaks = candidate_fields(obs)
    row["candidate_seconds"] = perf_counter() - start
    cache = {tuple(False for _ in fields): scores["cnn"]}
    for label, config in configs.items():
        filtered, keep = subtract_context(obs, fields, records, config)
        key = tuple(keep)
        if key not in cache:
            cache[key] = score(predict(filtered), clean, mask)
        row["decisions"][label] = keep
        scores[label] = cache[key]
    if component_diagnostics:
        for rec, phase in zip(records, _phases_from_peaks(obs.shape, peaks)):
            if case.injected is not None and np.any(case.injected):
                rec["injection_r2"] = phase_r2(phase, case.injected, mask if case.group == "local" else None)
            if case.contains_wall:
                rec["texture_r2"] = phase_r2(phase, clean, mask)
    row["candidates"] = records
    return row


def summarize(rows):
    summary = {}
    for label in rows[0]["scores"]:
        if label in ("input", "cnn"):
            continue
        item = {}
        for ref in ("cnn", "previous"):
            if ref not in rows[0]["scores"]:
                continue
            for region in rows[0]["scores"][label]:
                a = [r["scores"][label][region] for r in rows]
                b = [r["scores"][ref][region] for r in rows]
                delta = np.subtract(a, b)
                item[f"{region}_vs_{ref}"] = {**exp.paired_bootstrap_ci(a, b), "worst": float(delta.min()),
                                                "loss_gt_1db": int(np.sum(delta < -1))}
        summary[label] = item
    return summary


def run_cases(cases, model, configs, previous=True):
    groups = {}
    for n, case in enumerate(cases, 1):
        groups.setdefault(case.group, []).append(measure(case, model, configs, previous))
        if n % 36 == 0:
            print(f"{n} observations", flush=True)
    return {name: {"summary": summarize(rows), "rows": rows} for name, rows in groups.items()}


def dev(split, limit):
    configs = {f"spread_{value:.3f}": ContextConfig(0.10, evidence_scale="fine", min_background_spread=value)
               for value in (0.025, 0.040, 0.060, 0.080, 0.100)}
    configs["all_candidates"] = ContextConfig(-1, -1e20)
    configs["fine_0.60"] = ContextConfig(0.60, evidence_scale="fine")
    configs["coarse_0.30"] = ContextConfig(0.30)
    sources = source_paths(split)
    if limit:
        sources = sources[:limit]
    groups = run_cases(matched_cases(split, sources), load_cnn(), configs, previous=False)
    suffix = f"_first{limit}" if limit else ""
    write_json(OUT / f"{split}_spread{suffix}.json", {"criteria": CRITERIA, "configs": {k: asdict(v) for k,v in configs.items()},
                                                "groups": groups})
    for group, r in groups.items():
        print(group, {k: (v["full_vs_cnn"]["mean"], round(v["full_vs_cnn"]["worst"],2))
                      for k,v in r["summary"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("development", "validation"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    dev(args.split, args.limit)
