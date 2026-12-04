"""Swap the rectangle/ellipse and corruption draws within each two-domain pair of Exp8 photos."""
import argparse
from pathlib import Path

from paper_v3.experiments import exp8_cycle_confirmation as study
import numpy as np


GROUPS = ("embedded_texture", "mixed", "local")


def evaluate(group, target, observed, mask, model):
    out, peaks, _ = study.estimate_validated_components(observed)
    def denoise(frame):
        return study.exp.infer(model, study.exp.tensor_features(study.exp.input_array(frame)))
    baseline = study.score(denoise(observed), target, mask)
    result = study.score(denoise(out), target, mask) if peaks else baseline
    return {k: result[k] - baseline[k] for k in baseline}


def main(args):
    lock = study.OUT / "protocol.json"
    spec = study.load_json(lock)
    protocol = {"exp8_protocol": study.digest(lock), "code": study.digest(Path(__file__)), "groups": list(GROUPS),
                "design": "Exp8 alternates source domains, coupling them to the mask shape. Each photo now "
                          "also receives its neighbor's draw. Average both draws within photo, then both photos "
                          "within each of the 24 independent pairs. Bootstrap pairs. Report primary and crossover separately."}
    study.pin(study.OUT / "crossover_protocol.json", protocol)
    if args.action == "freeze":
        return
    primary = study.load_json(study.OUT / "confirmation.json")
    folders = {"bees": args.insects, "toolbox": args.toolbox}
    model = study.load_cnn()
    groups = {g: [] for g in GROUPS}
    for i, src in enumerate(spec["sources"]):
        other = i ^ 1
        if src["domain"] == spec["sources"][other]["domain"]:
            raise ValueError("A crossover pair must contain both domains")
        path = folders[src["domain"]] / src["path"]
        if study.digest(path) != src["sha256"]:
            raise ValueError(f"Changed source: {path}")
        clean = study.exp.center_crop_256(path, 256)
        for g, target, obs, mask in study.rank.cases(clean, study.SEED + other):
            if g not in groups:
                continue
            old = primary["groups"][g]["rows"][i]
            if old["scene"] != src["path"] or old["domain"] != src["domain"]:
                raise ValueError("Wrong primary row")
            swapped = evaluate(g, target, obs, mask, model)
            original = {k: old["scores"]["cycles"][k] - old["scores"]["cnn"][k] for k in swapped}
            groups[g].append({"scene": src["path"], "domain": src["domain"], "pair": i//2,
                              "original_gain": original, "swapped_gain": swapped})
    result = {}
    for g, rows in groups.items():
        summary = {}
        for region in rows[0]["original_gain"]:
            a = np.array([[r["original_gain"][region], r["swapped_gain"][region]] for r in rows])
            pair_means = a.reshape(-1, 2, 2).mean(axis=(1, 2))
            summary[region] = {**study.exp.paired_bootstrap_ci(pair_means),
                               "worst_single_observation": float(a.min()), "losses_gt_1db": int((a < -1).sum())}
        result[g] = {"summary": summary, "rows": rows}
    study.write_json(study.OUT / "mask_crossover.json", {"protocol_sha256": study.digest(study.OUT / "crossover_protocol.json"),
                                                          "pairs": len(spec["sources"])//2, "groups": result})
    print({g: round(r["summary"]["full"]["mean"], 3) for g,r in result.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--insects", type=Path, default=Path("D:/hymenoptera_data"))
    parser.add_argument("--toolbox", type=Path, default=Path("D:/MATLAB/toolbox"))
    main(parser.parse_args())
