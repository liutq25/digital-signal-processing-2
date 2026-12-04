"""Run from repository root with python -m paper_v3.experiments.exp2_texture_guard."""
import json
from dataclasses import replace

from paper_v3.experiments import exp1_positive_cone_ablation as exp
from paper_v3.src.gpu_varpro import two_color_residual_fraction
import numpy as np


def run():
    scenes = exp.load_v2_scenes()
    model = exp.load_arm("D", 511)
    gates = {name: exp.GATES[name] for name in ("fixed_rank2_006", "positive_cone_weyl")}
    gates["rank2_or_opponent"] = exp.GateConfig(mode="rank2_or_opponent")
    gates["unprotected_union"] = replace(gates["rank2_or_opponent"], two_color_fraction=-1)
    kodak = [(p.stem, exp.center_crop_256(p, 256))
             for p in sorted((exp.REPO_ROOT / "data/final_kodak").glob("kodim*.png"))]
    if not kodak:
        raise FileNotFoundError("Kodak evaluation images are missing")
    groups = {
        "wallpaper": exp.build_regime_e_painted_step_wallpaper(),
        "opponent": exp.build_regime_c_opponent_moire(scenes),
        "general": exp.build_regime_d_cubic_chromatic(scenes),
        "periodic_controls": exp.build_regime_a_unmodified_controls(),
        "dispersion": exp.build_regime_b_macbeth_lambertian(30),
        "fresh_wallpaper": exp.build_regime_e_painted_step_wallpaper(seed=40821),
        "smooth_wallpaper": exp.build_regime_e_painted_step_wallpaper(seed=40822, smooth=True),
        "kodak_opponent": exp.build_regime_c_opponent_moire(kodak, seed=40823),
    }
    results = {}
    for group, cases in groups.items():
        rows = []
        for case, clean, obs in cases:
            bypass = exp.infer(model, exp.tensor_features(exp.input_array(obs)))
            row = {"case": case, "two_color_fraction": two_color_residual_fraction(obs),
                   "bypass": exp.evaluate_pair(bypass, clean)["psnr"]}
            for name, cfg in gates.items():
                filtered, peaks, _ = exp.estimate_gpu_varpro(obs, gate_cfg=cfg)
                restored = exp.infer(model, exp.tensor_features(exp.input_array(filtered))) if peaks else bypass
                row[name] = {"psnr": exp.evaluate_pair(restored, clean)["psnr"],
                             "reasons": [p["gate_reason"] for p in peaks]}
            rows.append(row)
        summary = {}
        for name in gates:
            scores = [r[name]["psnr"] for r in rows]
            delta = np.array(scores) - [r["bypass"] for r in rows]
            summary[name] = {
                "triggered": sum(bool(r[name]["reasons"]) for r in rows),
                "vs_fixed": exp.paired_bootstrap_ci(scores, [r["fixed_rank2_006"]["psnr"] for r in rows]),
                "vs_bypass": exp.paired_bootstrap_ci(scores, [r["bypass"] for r in rows]),
                "q10_vs_bypass": float(np.quantile(delta, 0.10)),
            }
        curve = {}
        for threshold in (0.0, 0.25, 0.37, 0.45, 0.55, 1.0):
            # The image-level choice precedes peak search. Replay either complete path.
            outputs = [r["fixed_rank2_006"] if r["two_color_fraction"] <= threshold
                       else r["unprotected_union"] for r in rows]
            if threshold == gates["rank2_or_opponent"].two_color_fraction:
                if any(out != r["rank2_or_opponent"] for out, r in zip(outputs, rows)):
                    raise AssertionError("Threshold replay disagrees with direct inference")
            scores = [out["psnr"] for out in outputs]
            curve[str(threshold)] = {
                "triggered": sum(bool(out["reasons"]) for out in outputs),
                "vs_fixed": exp.paired_bootstrap_ci(scores, [r["fixed_rank2_006"]["psnr"] for r in rows]),
            }
        results[group] = {"rows": rows, "summary": summary, "threshold_sweep": curve}
        print(group, len(rows), summary["rank2_or_opponent"], flush=True)
    output = exp.V3_ROOT / "results/exp2_texture_guard.json"
    output.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    run()
