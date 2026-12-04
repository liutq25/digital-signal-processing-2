"""Replay the original failures and evaluate an explicitly ambiguous pair of synthetic targets."""
import json

from paper_v3.experiments import exp1_positive_cone_ablation as exp
from paper_v3.experiments.exp4_regional_amplitude import Case, synthetic_cases, transfer_scenes, score
from paper_v3.experiments.exp5_context_study import OUT, load_cnn, measure, summarize
from paper_v3.src.contextual_varpro import ContextConfig, estimate_contextual_varpro
from fetch_paired_moire import digest, write_json
import numpy as np


def twins(scenes, model, config):
    rows = []
    for i, (name, photo) in enumerate(scenes):
        signal = exp.opponent_wave(photo.shape, i, 63619)
        printed = (photo + signal).clip(0,1)
        noise, _ = exp.stimuli(photo.shape, 63620 + i, 0)
        obs, _ = exp.encode(exp.compose(printed, noise, signal, 18, False), 80, 2)
        filt, peaks, _ = estimate_contextual_varpro(obs, config=config)
        bypass = exp.infer(model, exp.tensor_features(exp.input_array(obs)))
        out = exp.infer(model, exp.tensor_features(exp.input_array(filt))) if peaks else bypass
        # For identical observations any deterministic estimate incurs this lower
        # bound on the mean of its squared errors under the two interpretations.
        x, p, z = (a.astype(np.float64) for a in (photo, printed, out))
        lower = np.mean((x-p)**2) / 4
        mse = (np.mean((z-x)**2) + np.mean((z-p)**2)) / 2
        np.testing.assert_allclose(mse, lower + np.mean((z - (x+p)/2)**2), atol=1e-12)
        rows.append({"scene":name, "peaks":len(peaks), "pair_mse_lower_bound":float(lower),
                     "pair_mse":float(mse),
                     "artifact_gain":score(out,photo,None)["full"] - score(bypass,photo,None)["full"],
                     "printed_gain":score(out,printed,None)["full"] - score(bypass,printed,None)["full"]})
    return rows


def main():
    selection = json.loads((OUT / "selection.json").read_bytes())
    config = ContextConfig(**selection["config"])
    model = load_cnn()
    prior = json.loads((exp.V3_ROOT / "results/exp4_regional_amplitude.json").read_bytes())["groups"]
    scenes = exp.load_v2_scenes()
    groups = {}
    for split, cases in (("replay", synthetic_cases(scenes, "replay", 59407, 59410)), ("transfer", transfer_scenes())):
        for case in cases:
            if case.group not in ("embedded_smooth", "embedded_with_opponent", "localized_opponent"):
                continue
            key = split + "/" +case.group
            row = measure(case, model, {"context":config}, previous=False, component_diagnostics=False)
            old = next(r for r in prior[key]["rows"] if r["scene"] == case.scene)
            np.testing.assert_allclose(row["scores"]["cnn"]["full"], old["cnn"]["full"], atol=0.001, rtol=0)
            row["scores"]["previous"] = old["modes"]["supported_regional"]["psnr"]
            groups.setdefault(key, []).append(row)
        print("Replayed", split, flush=True)
    for label, cases in (("periodic", exp.build_regime_a_unmodified_controls()),
                         ("dispersion", exp.build_regime_b_macbeth_lambertian(30)),
                         ("step_wallpaper", exp.build_regime_e_painted_step_wallpaper())):
        rows = [measure(Case(label, name, clean, obs), model, {"context":config}, previous=False)
                for name,clean,obs in cases]
        groups[label] = rows
    result = {k:{"rows":rows,"summary":summarize(rows)} for k,rows in groups.items()}
    write_json(OUT/"failure_audit.json", {"selection_sha256":digest(OUT/"selection.json"),"groups":result,
                                         "ambiguous_twins":twins(scenes, model, config)})


if __name__ == "__main__":
    main()
