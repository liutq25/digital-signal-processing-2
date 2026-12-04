"""Audit published Exp22 records against Exp15 without photos, weights or a GPU."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from statistics import fmean

from paper_v3.experiments.exp12_validate import check_finite, require


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper_v3/results/exp22"
PAIRS = (("filter", "input"), ("filtered_raw", "raw"), ("filtered_candidate", "candidate"))
CONTROLS = {"input": "input", "raw": "esd512", "candidate": "candidate512"}


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(path):
    result = json.loads(path.read_bytes())
    check_finite(result)
    protocol = OUT / "protocol.json"
    require(result["protocol_sha256"] == fingerprint(protocol), "Unexpected Exp22 protocol")
    hashes = json.loads(protocol.read_bytes())["files"]
    for rel in ("paper_v3/results/exp15/confirmation.json", "paper_v3/results/exp15/protocol.json"):
        require(fingerprint(ROOT / rel) == hashes[rel], "Exp15 archive changed: " + rel)
    old = ROOT / "paper_v3/results/exp15"
    spec = json.loads((old / "protocol.json").read_bytes())
    caps = {(c["dataset"], c["identity"]): c for c in spec["captures"]
            if c["dataset"] + "/" + c["identity"] not in spec["excluded"]}
    records = json.loads((old / "confirmation.json").read_bytes())["rows"]
    original = {(r["dataset"], r["identity"]): r for r in records}
    keys = [(r["dataset"], r["identity"]) for r in result["rows"]]
    require(len(keys) == len(set(keys)) == 76 and set(keys) == caps.keys() == original.keys(), "Sample differs")
    n_values = 0
    max_error = 0.0
    for key, row in zip(keys, result["rows"], strict=True):
        cap = caps[key]
        require(all(row[k] == cap[k] for k in ("group", "family")), "Grouping differs")
        require(sorted(v["label"] for v in row["views"]) == ["center", "offset"], "Missing view")
        controls = {v["label"]: v for v in original[key]["views"]}
        for v in row["views"]:
            before = controls[v["label"]]
            require(v["box_xyxy"] == cap["boxes"][v["label"]] and v["alignment"] == before["alignment"],
                    "Coordinates or alignment differ")
            scores = v["scores"]
            require(scores.keys() == {method for pair in PAIRS for method in pair}, "Missing method")
            require(all(set(s) == set(before["scores"]["input"]) for s in scores.values()), "Missing metric")
            if not v["context_changed"]:
                require(all(scores[a] == scores[b] for a, b in PAIRS), "Bypass scores differ")
            errors = []
            for method, source in CONTROLS.items():
                stored = before["scores"][source]
                require(scores[method].keys() == stored.keys(), "Metric set differs")
                for metric, value in stored.items():
                    current = scores[method][metric]
                    require((current is None) == (value is None), "Invalid metric mask")
                    if value is not None:
                        errors.append(abs(current - value))
            require(len(errors) == v["replay_values"] and max(errors) == v["replay_error"]
                    and max(errors) <= 1e-6, "Control replay differs")
            n_values += len(errors)
            max_error = max(max_error, max(errors))
    for domain, expected in (("dcid", 53), ("uhdm", 23)):
        rows = [r for r in result["rows"] if r["dataset"] == domain]
        summary = result["summary"][domain]
        views = [v for r in rows for v in r["views"]]
        require(len(rows) == summary["captures"] == expected and len(views) == summary["regions"] == 2 * expected,
                "Wrong domain size")
        require(sum(v["context_changed"] for v in views) == summary["changed_contexts"] and
                sum(any(v["context_changed"] for v in r["views"]) for r in rows) == summary["changed_captures"],
                "Wrong trigger counts")
        require(set(summary["statistics"]) == set(views[0]["scores"]["input"]) | {"aligned_psnr"},
                "Domain metric missing")
        for on, off in PAIRS:
            ranked = sorted((fmean(v["scores"][on]["psnr"] - v["scores"][off]["psnr"] for v in r["views"]),
                             r["identity"]) for r in rows)
            extremes = summary["contrasts"][on + "_vs_" + off]
            require(extremes["best"] == list(reversed(ranked[-1])) and
                    extremes["worst"] == list(reversed(ranked[0])) and
                    extremes["gains_gt_020"] == sum(x > 0.20 for x, _ in ranked) and
                    extremes["losses_gt_020"] == sum(x < -0.20 for x, _ in ranked), "Capture extremes differ")
        for label, stats in summary["statistics"].items():
            metric = "psnr" if label == "aligned_psnr" else label
            for on, off in PAIRS:
                groups = defaultdict(lambda: defaultdict(list))
                for row in rows:
                    valid = [v["scores"] for v in row["views"] if v["scores"]["input"][metric] is not None
                             and (label != "aligned_psnr" or v["alignment"]["usable"])]
                    if valid:
                        delta = fmean(s[on][metric] - s[off][metric] for s in valid)
                        groups[row["group"]][row["family"]].append(delta)
                require(bool(groups) == (stats is not None), "Missing domain statistic")
                if groups:
                    mean = fmean(fmean(fmean(values) for values in group.values()) for group in groups.values())
                    saved = stats["differences"][on + "_vs_" + off]
                    require(abs(mean - saved["mean"]) < 1e-10, "Contrast differs: " + domain + "/" + label)
    print(f"Verified {len(keys)} captures, {2 * len(keys)} views, {n_values} control values; "
          f"max replay error {max_error:g}. Result SHA-256 {fingerprint(path)}")


def verify_trace(parent_path, path):
    parent = json.loads(parent_path.read_bytes())
    result = json.loads(path.read_bytes())
    check_finite(result)
    plan = OUT / "trace_protocol.json"
    hashes = json.loads(plan.read_bytes())["files"]
    require(result["protocol_sha256"] == fingerprint(plan) and
            hashes["paper_v3/results/exp22/ablation.json"] == fingerprint(parent_path), "Trace parent differs")
    expected = {(r["dataset"], r["identity"], v["label"]) for r in parent["rows"]
                for v in r["views"] if v["context_changed"]}
    keys = [(r["dataset"], r["identity"], r["label"]) for r in result["rows"]]
    require(set(keys) == expected and len(keys) == len(expected), "Trace misses or duplicates active views")
    stages = ("network_rgb", "chroma", "highpass_chroma", "final")
    for row in result["rows"]:
        rms = row["rms_rgb8"]
        require(set(rms) == set(stages) and min(rms.values()) >= 0, "Invalid stage record")
        require(rms["chroma"] <= rms["network_rgb"] + 1e-5 and rms["final"] <= rms["highpass_chroma"] + 1e-5,
                "Color projection or clipping increased difference energy")
        require(0 <= row["replay_psnr_max_error"] <= 1e-6 and
                0 <= row["reconstruction_max_error"] < 1e-6, "Trace replay exceeded tolerance")
    for domain in ("dcid", "uhdm"):
        rows = [r for r in result["rows"] if r["dataset"] == domain]
        summary = result["summary"][domain]
        require(len(rows) == summary["regions"], "Trace region count differs")
        power = {s: fmean(r["rms_rgb8"][s] ** 2 for r in rows) for s in stages}
        for stage in stages:
            require(abs(sqrt(power[stage]) - summary["pooled_rms_rgb8"][stage]) < 1e-10 and
                    abs(power[stage] / power["network_rgb"] -
                        summary["fraction_of_network_difference_energy"][stage]) < 1e-10,
                    "Trace energy differs: " + domain + "/" + stage)
    print(f"Verified projection trace for all {len(keys)} active views. Trace SHA-256 {fingerprint(path)}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, default=OUT / "ablation.json")
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    verify(args.result)
    if args.trace is not None:
        verify_trace(args.result, args.trace)
