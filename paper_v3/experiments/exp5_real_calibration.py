"""Calibrate low- and high-frequency residuals using only the 12 real validation captures."""
import argparse
import json
from pathlib import Path

from paper_v3.experiments import exp1_positive_cone_ablation as exp
from paper_v3.experiments.exp5_context_study import OUT
from paper_v3.experiments.exp5_real import esd_predictions, load_esdnet, real_cases, scene_pairs
from paper_v3.src.contextual_varpro import blur
from fetch_paired_moire import digest, pin, write_json
import numpy as np
from scipy.optimize import minimize
import torch


RECIPES = {"identity": (), "single": (0,1), "ensemble": (2,3), "combined": (0,1,2,3)}
BOUNDS = ((-0.20,0.35),(-0.25,0.55),(0.0,0.60),(0.0,1.0))


def residual_fields(observed, base, ensemble):
    cols = []
    for difference in (observed - base, ensemble - base):
        low = blur(difference, 4.0)
        cols.extend((low, difference - low))
    return np.stack(cols, axis=-1)


def calibrated_image(base, columns, weights):
    return np.clip(base + columns @ np.asarray(weights, dtype=np.float32), 0, 1)


def samples(split):
    model = load_esdnet("cuda" if torch.cuda.is_available() else "cpu")
    for case in real_cases(split):
        predictions, _ = esd_predictions(model, case.observed)
        base = predictions[1]
        cols = residual_fields(case.observed, base, predictions[8])
        yield case, base, cols


def equations(case, base, cols):
    error = (case.clean - base).astype(np.float64).ravel()
    design = cols.reshape(-1, 4).astype(np.float64)
    norm = max(float(error @ error), 1e-8)
    return design.T @ design / norm, design.T @ error / norm


def fit(stats, indices):
    weights = np.zeros(4)
    if not indices:
        return weights
    gram = np.mean([a for a,b in stats], axis=0)[np.ix_(indices, indices)]
    gram += 0.02 * np.diag(np.diag(gram) + 1e-8)
    rhs = np.mean([b for a,b in stats], axis=0)[list(indices)]
    opt = minimize(lambda x: (0.5*x @ gram @ x - x @ rhs, gram @ x - rhs),
                   np.zeros(len(indices)), bounds=[BOUNDS[i] for i in indices], jac=True, method="L-BFGS-B")
    if not opt.success:
        raise RuntimeError(opt.message)
    weights[list(indices)] = opt.x
    return weights


def psnr(image, clean):
    return float(-10*np.log10(max(float(np.mean((image.astype(np.float64)-clean)**2)), 1e-12)))


def paired(rows, name, ref):
    ids = sorted({r["scene"] for r in rows})
    def scene_means(key):
        return [float(np.mean([r[key] for r in rows if r["scene"] == sid])) for sid in ids]
    return exp.paired_bootstrap_ci(scene_means(name), scene_means(ref))


def calibrate():
    rule = {"ids":scene_pairs()[1], "sigma":4.0, "ridge_relative":0.02, "bounds":BOUNDS, "recipes":RECIPES,
            "selection":"Leave both crops of each scene out together. Require positive lower 95% paired bound "
                        "over ESD identity; pick the cheapest passing recipe within 0.02 dB of the best mean. "
                        "Fallback is identity. Confirm all held-out captures once with frozen coefficients."}
    # Use JSON native types for exact equality when pinning on a replay.
    pin(OUT/"real_calibration_protocol.json", json.loads(json.dumps(rule)))
    data = list(samples("validation"))
    stats = [equations(c, b, f) for c,b,f in data]
    rows = []
    for case, base, cols in data:
        others = [s for s,(c,_,_) in zip(stats,data) if c.scene != case.scene]
        row = {"scene":case.scene, "crop":case.group}
        for name, indices in RECIPES.items():
            row[name] = psnr(calibrated_image(base, cols, fit(others, indices)), case.clean)
        rows.append(row)
    metrics = {k: paired(rows,k,"identity") for k in RECIPES}
    eligible = [k for k in RECIPES if metrics[k]["ci95"][0] > 0] or ["identity"]
    best = max(metrics[k]["mean"] for k in eligible)
    name = next(k for k in eligible if metrics[k]["mean"] >= best - 0.02)
    result = {"recipe":name, "coefficients":fit(stats, RECIPES[name]).tolist(), "loo":metrics, "rows":rows,
              "source_sha256":digest(Path(__file__)), "protocol_sha256":digest(OUT/"real_calibration_protocol.json")}
    pin(OUT/"real_calibration_selection.json",result)
    print("Real calibration LOO", {k:(v["mean"],v["ci95"]) for k,v in metrics.items()},
          "selected",name,result["coefficients"],flush=True)


def confirm():
    lock = json.loads((OUT/"real_calibration_selection.json").read_bytes())
    if (digest(Path(__file__)) != lock["source_sha256"] or
        digest(OUT/"real_calibration_protocol.json") != lock["protocol_sha256"]):
        raise ValueError("Real color calibration changed after selection")
    rows = []
    for case, base, cols in samples("confirmation"):
        restored = calibrated_image(base, cols, lock["coefficients"])
        rows.append({"scene":case.scene, "crop":case.group, "identity":psnr(base,case.clean),
                     "calibrated":psnr(restored,case.clean)})
    result = {"selection_sha256":digest(OUT/"real_calibration_selection.json"),"rows":rows,
              "vs_esd1":paired(rows,"calibrated","identity")}
    write_json(OUT/"real_calibration_confirmation.json",result)
    print("Final calibrated versus ESDNet",result["vs_esd1"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate","confirm"))
    if parser.parse_args().stage == "calibrate":
        calibrate()
    else:
        confirm()
