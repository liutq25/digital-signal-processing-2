"""Freeze validation choices, then score independent matched cases and real captures."""
import argparse
from dataclasses import asdict
import json

from paper_v3.experiments import exp1_positive_cone_ablation as exp
from paper_v3.experiments.exp4_regional_amplitude import Case
from paper_v3.experiments.exp5_context_study import OUT, CRITERIA, dev, load_cnn, run_cases
from paper_v3.experiments.exp5_data import ROOT, matched_cases, identities, source_paths
from paper_v3.experiments.exp5_real import scene_pairs, run_real
from paper_v3.src.contextual_varpro import ContextConfig
from paper_v3.src.setup_workspace import compute_dhash
from fetch_paired_moire import digest, pin, write_json
from PIL import Image
import numpy as np


NEGATIVES = ("plain", "full_texture", "embedded_texture")


def input_manifest():
    sources = {s: identities(s) for s in ("development", "validation", "confirmation")}
    prior = list(sources["development"]) + list(sources["validation"])
    prior += [f"data/test_clean/{i:04}.png" for i in range(40)]
    seen = {}
    for p in prior + list(sources["confirmation"]):
        with Image.open(ROOT / p) as im:
            fp = int(compute_dhash(im), 16)
        if p in sources["confirmation"] and any((other ^ fp).bit_count() <= 6 for other in seen.values()):
            raise ValueError(f"Duplicate base image in confirmation: {p}")
        seen[p] = fp
    return sources


def eligible(groups, label):
    def statistic(group, region="full"):
        return groups[group]["summary"][label][region + "_vs_cnn"]
    return (min(statistic(g)["worst"] for g in NEGATIVES) >= -1 and
            statistic("mixed")["ci95"][0] > 0 and statistic("local", "inside")["ci95"][0] > 0 and
            statistic("local")["mean"] > 0)


def validate():
    # The selection rule and split membership are written before scoring validation.
    protocol = {
        "criteria": CRITERIA, "sources": input_manifest(), "real_split": scene_pairs()[1],
        "selection": "Require all three synthetic criteria in both development and validation; "
                     "maximize the smaller of mean mixed full PSNR gain and local ROI gain across both splits.",
        "real_selection": "Pick one of ESD identity, 4 rotations, 8 symmetries, context + ESD identity or "
                          "context + ESD 8 by highest scene-mean validation PSNR. Use the cheaper method within "
                          "0.02 dB of the best. Report its paired confirmation CI versus ESD identity.",
        "real_crops": "Two disjoint 256x256 crops per capture: center and one predetermined offset. Average within scene.",
    }
    pin(OUT / "protocol.json", protocol)
    dev("validation", None)
    checks = [json.loads((OUT / f"{s}_spread.json").read_bytes()) for s in ("development","validation")]
    ranked = []
    for label, config in checks[0]["configs"].items():
        if label == "all_candidates" or not all(eligible(c["groups"], label) for c in checks):
            continue
        objective = min(c["groups"][group]["summary"][label][metric]["mean"] for c in checks
                        for group, metric in (("mixed","full_vs_cnn"), ("local","inside_vs_cnn")))
        ranked.append((objective, label))
    if not ranked:
        raise ValueError("No validation candidate met the frozen synthetic criteria")
    _, label = max(ranked)
    cfg = ContextConfig(**checks[0]["configs"][label])
    print("Selected blind context rule", label, asdict(cfg), flush=True)
    real = run_real("validation", cfg)
    order = ("esd1", "context_esd1", "esd4", "esd8", "context_esd8")
    best = max(real[name]["psnr"] for name in order)
    real_choice = next(name for name in order if real[name]["psnr"] >= best - 0.02)
    code = ["src/contextual_varpro.py", "src/gpu_varpro.py", "experiments/exp5_context_study.py",
            "experiments/exp5_data.py", "experiments/exp5_real.py", "experiments/exp5_confirm.py"]
    lock = {"protocol_sha":digest(OUT/"protocol.json"), "config":asdict(cfg), "synthetic_method":label,
            "eligible":ranked, "real_method":real_choice, "code":{p:digest(exp.V3_ROOT / p) for p in code},
            "validation_sha":digest(OUT/"validation_spread.json"), "real_validation_sha":digest(OUT/"real_validation.json")}
    pin(OUT / "selection.json", lock)
    print("Frozen real choice", real_choice, flush=True)


def extra_controls():
    for name, target, obs in exp.build_regime_d_cubic_chromatic(exp.load_v2_scenes()):
        yield Case("general_cubic", name, target, obs)
    ui = json.loads((ROOT / "data/paired_moire/enrico_patterns/manifest.json").read_bytes())["pairs"]
    for name, pair in ui.items():
        path = ROOT / pair["gt"]["path"]
        if digest(path) != pair["gt"]["sha256"]:
            raise ValueError(f"UI control checksum mismatch: {path}")
        clean = exp.center_crop_256(path, 256)
        yield Case("clean_ui", name, clean, clean)


def confirm():
    lock = json.loads((OUT / "selection.json").read_bytes())
    if (digest(OUT/"protocol.json") != lock["protocol_sha"] or
        any(digest(exp.V3_ROOT / p) != sha for p, sha in lock["code"].items())):
        raise ValueError("Frozen experiment implementation differs from calibration")
    protocol = json.loads((OUT / "protocol.json").read_bytes())
    if input_manifest() != protocol["sources"]:
        raise ValueError("Confirmation source identities changed")
    cfg = ContextConfig(**lock["config"])
    cnn = load_cnn()
    configs = {"context":cfg, "ungated":ContextConfig(-1,-1e20),
               "without_spread":ContextConfig(cfg.min_context_fraction, cfg.min_context_gain, cfg.evidence_scale, 0.0)}
    groups = run_cases(matched_cases("confirmation"), cnn, configs)
    passed = eligible(groups, "context")
    print("Frozen synthetic criteria passed:", passed, flush=True)
    write_json(OUT / "confirmation.json", {"selection_sha":digest(OUT/"selection.json"),
                                           "met_synthetic_criteria":passed, "groups":groups})
    controls = run_cases(extra_controls(), cnn, {"context":cfg})
    write_json(OUT / "controls.json", controls)
    real = run_real("confirmation", cfg)
    print("Frozen real", lock["real_method"], real[lock["real_method"]]["vs_esd1"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate","confirm"))
    if parser.parse_args().stage == "validate":
        validate()
    else:
        confirm()
