"""Retrospective single-pass weight ablation on the 48 previously exposed JPEG observations."""
import argparse
import json
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
from pathlib import Path
from statistics import mean

import torch
from benchmark_final import bootstrap
from benchmark_refined import metrics, resize, digest
from evaluate_jpeg_course import EVAL, SITE, SOURCES, freeze
from jpeg_restoration import ROOT, features, load_model, make_model, predict, tensor_features
from joint_spectral import estimate_interference_joint
from train_jpeg_course import encode, observe, write_json

OUT = ROOT / "results/rigor_review"


def measure(index):
    clean = resize(SITE / SOURCES[index])
    original = make_model("adapted_rgb").eval()
    adapted = load_model("adapted_rgb")
    rows = []
    for repeat in (0, 1):
        archive = json.loads((EVAL/f"scene_{index}_{repeat}.json").read_text())
        for prior in archive["jpeg"]:
            image, _ = observe(clean, prior["seed"], index, repeat, prior["stripes"])
            decoded, _ = encode(image, prior["quality"], prior["subsampling"])
            filtered, _ = estimate_interference_joint(decoded)
            tensor = tensor_features(features(decoded, filtered))
            scores = dict(prior["metrics"])
            for name, model in [("single_original_rgb", original), ("single_adapted_rgb", adapted)]:
                scores[name] = metrics(predict(model, tensor, "adapted_rgb"), clean)
            if scores["input"] != metrics(decoded, clean) or scores["single_adapted_rgb"] != scores["adapted_rgb"]:
                raise RuntimeError(f"Frozen input or adapted output differs: {prior['image']}, {prior['seed']}")
            scores["DSP_only"] = metrics(filtered, clean)
            rows.append({**prior, "metrics": scores})
    write_json(OUT/f"scene_{index}.json", rows)
    print(SOURCES[index], len(rows), "paired observations verified", flush=True)


def summarize():
    rows = [r for i in range(len(SOURCES)) for r in json.loads((OUT/f"scene_{i}.json").read_text())]
    cells = {(r["image"],r["repeat"],r["quality"],r["subsampling"],r["stripes"]) for r in rows}
    if len(rows) != len(cells) or len(rows) != 48:
        raise RuntimeError("Incomplete or duplicate retrospective observations")
    contrasts = {"iteration_to_single_with_original_weights": ("single_original_rgb", "V3_Course"),
                 "weight_update_same_single_pass": ("single_adapted_rgb", "single_original_rgb"),
                 "change_rgb_to_yc": ("adapted_yc", "single_adapted_rgb"),
                 "whole_pipeline": ("adapted_yc", "V3_Course")}
    summary = {}
    for label, subset in (("all", rows), ("stripes", [r for r in rows if r["stripes"]]),
                          ("control", [r for r in rows if not r["stripes"]])):
        means = {k:mean(r["metrics"][k]["psnr"] for r in subset) for k in subset[0]["metrics"]}
        impacts = {key:bootstrap(subset, a,b) for key,(a,b) in contrasts.items()}
        summary[label] = dict(n=len(subset), unique_images=len({r["image"] for r in subset}), psnr=means, paired=impacts)
    write_json(OUT/"matched_ablation.json", dict(scope="Retrospective, fixed weights and six exposed scenes",
               source=digest(Path(__file__)), groups=summary))
    print({k:round(v["mean"],4) for k,v in summary["all"]["paired"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", choices=range(len(SOURCES)), type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    freeze()
    OUT.mkdir(exist_ok=True)
    if args.scenes:
        for index in args.scenes:
            measure(index)
    else:
        summarize()
