"""Replay a frozen component estimator on the same 21 UHDM captures used in Exp5."""
from collections import defaultdict
from pathlib import Path

from paper_v3.experiments import exp1_positive_cone_ablation as exp
from paper_v3.experiments.exp4_regional_amplitude import score
from paper_v3.experiments.exp5_context_study import load_cnn
from paper_v3.experiments.exp5_real import load_esdnet, real_cases
from paper_v3.experiments.exp7_component_confirmation import OUT, V3_RESULTS, load_json
from paper_v3.src.component_varpro import estimate_components
from fetch_paired_moire import digest, write_json
import numpy as np
import torch


@torch.inference_mode()
def main():
    prior = V3_RESULTS / "exp5/real_confirmation.json"
    references = {(r["scene"], r["crop"]): r["scores"] for r in load_json(prior)["rows"]}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cnn, esdnet = load_cnn(), load_esdnet(device)
    rows = []
    by_scene = defaultdict(list)

    def course(frame):
        return exp.infer(cnn, exp.tensor_features(exp.input_array(frame)))

    def esd(frame):
        x = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1)[None].to(device)
        return esdnet(x)[0][0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()

    for case in real_cases("confirmation"):
        obs, target = case.observed, case.clean
        reference = references[(case.scene, case.group)]
        filtered, kept, info = estimate_components(obs, device=device)
        scores = {k: score(frame, target, None)["full"] for k, frame in
                  (("input", obs), ("cnn", course(obs)), ("esd1", esd(obs)))}
        for label, value in scores.items():
            np.testing.assert_allclose(value, reference[label]["full"], atol=2e-4, rtol=0)
        scores.update(components=scores["cnn"], components_esd=scores["esd1"])
        if kept:
            scores.update(components=score(course(filtered), target, None)["full"],
                          components_esd=score(esd(filtered), target, None)["full"])
        row = {"scene": case.scene, "crop": case.group, "branch": info["branch"], "applied": len(kept),
               "scores": scores}
        rows.append(row)
        by_scene[case.scene].append(scores)
    if len(by_scene) != 21 or any(len(items) != 2 for items in by_scene.values()):
        raise ValueError("Expected two predetermined crops for each of the 21 captures")
    means = {name: [np.mean([r[name] for r in pair]) for pair in by_scene.values()] for name in rows[0]["scores"]}
    summary = {k: {"mean_psnr": float(np.mean(v)), **{
        "vs_" + ref: exp.paired_bootstrap_ci(v, means[ref]) for ref in ("input", "cnn", "esd1")}}
               for k, v in means.items()}
    write_json(OUT / "real_replay.json", {"exp5_reused_sha256": digest(prior), "code": digest(Path(__file__)),
               "estimator": digest(exp.V3_ROOT / "src/component_varpro.py"), "captures": len(by_scene),
               "triggered_crops": sum(r["applied"] > 0 for r in rows), "summary": summary, "rows": rows})
    print({k: round(s["mean_psnr"], 3) for k, s in summary.items()}, flush=True)


if __name__ == "__main__":
    main()
