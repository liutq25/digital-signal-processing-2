"""Tune the repository's wavelet-FFT reference on validation scenes, then pair it with Exp6."""
import json
import os
from pathlib import Path

from paper_v3.experiments import exp1_positive_cone_ablation as exp
from paper_v3.experiments.exp4_regional_amplitude import score
from paper_v3.experiments.exp5_context_study import load_cnn
from paper_v3.experiments.exp5_data import ROOT, matched_cases, source_paths
from paper_v3.experiments.exp6_rank_confirmation import OUT, cases
from paper_v3.src.classical_baselines import wavelet_fft_destripe
from fetch_paired_moire import digest, pin, write_json
import numpy as np


def validation_cases():
    for c in matched_cases("validation"):
        yield c.group, c.clean, c.observed
    for i, path in enumerate(source_paths("validation")):
        clean = exp.center_crop_256(ROOT / path, 256)
        noise, signals = exp.stimuli(clean.shape, 49810+i, 0)
        for name in ("CF","CV"):
            obs, _ = exp.encode(exp.compose(clean, noise, signals[name][0], 25, True), 75, 2)
            yield name, clean, obs


def main():
    model = load_cnn()
    def restore(frame):
        return exp.infer(model, exp.tensor_features(exp.input_array(frame)))
    # Balance six matched conditions and the two cubic conditions equally.
    mixtures = (0.5,1.0)
    table = {"bypass":[]}
    for group, clean, obs in validation_cases():
        table["bypass"].append(score(restore(obs),clean,None)["full"])
        for ratio in (3.0,4.8,8.0):
            full = wavelet_fft_destripe(obs, ratio_thresh=ratio)
            for strength in mixtures:
                value = score(restore(obs + strength*(full-obs)),clean,None)["full"]
                table.setdefault(f"{ratio}/{strength}",[]).append(value)
    means = {k:float(np.mean(v)) for k,v in table.items()}
    choice = max(means,key=means.get)
    pin(OUT/"wavelet_selection.json",{"average_validation_psnr":means,"choice":choice,
                                      "validation_observations":len(table["bypass"]),"code":digest(Path(__file__))})
    result = json.loads((OUT/"confirmation.json").read_bytes())
    scores = {}
    sources = json.loads((OUT/"protocol.json").read_bytes())["sources"]
    folder = Path(os.environ.get("DSP_INSECT_DATA", "D:/hymenoptera_data/val"))
    for i, source in enumerate(sources):
        path = folder/source["path"]
        if digest(path) != source["sha256"]:
            raise ValueError("Exp6 source changed")
        for group,clean,obs,mask in cases(exp.center_crop_256(path,256),i):
            frame = obs
            if choice != "bypass":
                ratio,strength = map(float,choice.split("/"))
                frame = obs + strength*(wavelet_fft_destripe(obs,ratio_thresh=ratio)-obs)
            row = result["groups"][group]["rows"][i]
            if row["scene"] != source["path"]:
                raise ValueError("Unpaired reference scene")
            scores.setdefault(group,[]).append({"scene":row["scene"],"adaptive":row["scores"]["adaptive"],
                                                "wavelet":score(restore(frame),clean,mask)})
    report = {group:{"vs_wavelet":exp.paired_bootstrap_ci([r["adaptive"]["full"] for r in rows],
                                                          [r["wavelet"]["full"] for r in rows]),
                     "rows":rows} for group,rows in scores.items()}
    write_json(OUT/"wavelet_confirmation.json",{"validation_choice":choice,"groups":report})
    print("Wavelet validation selection",choice,flush=True)


if __name__ == "__main__":
    main()
