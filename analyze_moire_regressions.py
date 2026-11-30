"""Diagnose the locked UHDM contrasts and test the same two frozen arms on Huawei P9 examples."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from statistics import mean

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
from PIL import Image
import torch

from factorial_infer import load_arm
from fit_moire_strength import SEEDS, weights_info
from prepare_moire_strength import OUT, ROOT
from train_jpeg_course import write_json
from train_moire_ablation import frequency_input, predict, psnr8, sigma

ARMS = ("real_high_fft", "synthetic_high_fft")
DEST = ROOT / "results/moire_regressions"
PDF_URL = "https://yujingsun.github.io/suppMaterials/imageDemoire.pdf"
PDF_SHA = "c58631f38d288b390fe12397536e80ca717bdd82016eebbfc4acaa2a0512e1b2"


def diagnose():
    summary = json.loads((OUT / "summary.json").read_bytes())
    effect = summary["test"]["effects"]["high_source_fft"]
    manifest = json.loads((ROOT / "data/moire_strength/test_manifest.json").read_bytes())["pairs"]
    if set(manifest) != set(effect["scene"]):
        raise ValueError("Archived scene contrast and independent test manifest disagree")
    cases = []
    for scene, locked_gap in effect["scene"].items():
        source = OUT / "test" / scene / "scores.json"
        packet = json.loads(source.read_bytes())
        if packet["id"] != scene:
            raise ValueError(f"Unexpected score record {scene}")
        arms = [packet["arms"][key] for key in ARMS]
        def difference(metric, power=1):
            return [arms[0][str(seed)][metric]**power - arms[1][str(seed)][metric]**power for seed in SEEDS]
        gaps = difference("psnr")
        if not np.isclose(mean(gaps), locked_gap, rtol=0, atol=1e-6):
            raise ValueError(f"Archived PSNR contrast changed for {scene}")
        color = mean(difference("mean_color_rmse", 2))
        spatial = mean(difference("spatial_rmse", 2))
        cases.append(dict(id=scene, real_minus_synthetic_db=mean(gaps), seed_gaps_db=gaps,
                          real_minus_input_db=mean(v["psnr"] for v in arms[0].values()) - packet["baselines"]["input"]["psnr"],
                          global_color_mse_difference=color, spatial_mse_difference=spatial,
                          edge_mae_difference=mean(difference("edge_mae")) if packet["edge_pixels"] else None,
                          score_sha256=sha256(source.read_bytes()).hexdigest()))
    cases.sort(key=lambda row: row["real_minus_synthetic_db"])
    losses = [r for r in cases if r["real_minus_synthetic_db"] < 0]
    return dict(comparison="strong real FFT minus strong synthetic FFT, averaged over paired seeds",
                seeds=list(SEEDS), n=len(cases), mean_db=mean(r["real_minus_synthetic_db"] for r in cases),
                regressions=len(losses), worse_on_all_seeds=sum(max(r["seed_gaps_db"]) < 0 for r in losses),
                real_still_beats_input=sum(r["real_minus_input_db"] > 0 for r in losses),
                larger_excess_in_global_color=sum(r["global_color_mse_difference"] > r["spatial_mse_difference"] for r in losses),
                larger_excess_in_spatial=sum(r["spatial_mse_difference"] > r["global_color_mse_difference"] for r in losses),
                scenes=cases)


def evaluate_p9(pdf):
    import pymupdf
    from color_guard_moire import color_shift
    content = pdf.read_bytes()
    if sha256(content).hexdigest() != PDF_SHA:
        raise ValueError("Huawei P9 supplement differs from the inspected edition")
    models, hashes = {}, {}
    for arm in ARMS:
        hashes[arm] = {}
        for seed in SEEDS:
            checkpoint, signature = weights_info(arm, seed)
            model = load_arm("B", 511)
            model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["model"])
            models[arm, seed] = model.eval()
            hashes[arm][str(seed)] = signature

    cases, skipped = [], []
    with pymupdf.open(stream=content, filetype="pdf") as doc:
        if "EVA-AL10" not in doc[27].get_text():
            raise ValueError("Missing Huawei P9 device identifier")
        for page_number in (29, 30):
            page = doc[page_number - 1]
            # Each of the four rows has Input, the authors' estimate and Ground Truth.
            cells = sorted(page.get_image_info(xrefs=True), key=lambda cell: (cell["bbox"][1], cell["bbox"][0]))
            if len(cells) != 12:
                raise ValueError("Unexpected P9 figure layout")
            for i in range(0, 12, 3):
                row = sorted(cells[i:i + 3], key=lambda cell: cell["bbox"][0])
                arrays = []
                for cell in (row[0], row[2]):
                    with Image.open(BytesIO(doc.extract_image(cell["xref"])["image"])) as im:
                        arrays.append(np.asarray(im.convert("RGB")))
                obs, gt = arrays
                key = f"p{page_number}-row{i // 3 + 1}"
                if obs.shape != gt.shape:
                    skipped.append(dict(id=key, input_shape=list(obs.shape), reference_shape=list(gt.shape)))
                    continue
                fft = frequency_input(obs)
                features = fft, sigma(fft)
                scores, shifts = {}, {}
                for arm in ARMS:
                    scores[arm], shifts[arm] = {}, {}
                    for seed in SEEDS:
                        candidate = predict(models[arm, seed], features)
                        scores[arm][str(seed)] = psnr8(candidate, gt)
                        shifts[arm][str(seed)] = color_shift(obs, candidate)
                cases.append(dict(id=key, size=list(obs.shape[:2]), input_sha256=sha256(obs.tobytes()).hexdigest(),
                                  target_sha256=sha256(gt.tobytes()).hexdigest(), input_db=psnr8(obs, gt), scores=scores,
                                  color_shift_8bit=shifts,
                                  real_minus_synthetic_db=mean(scores[ARMS[0]].values()) - mean(scores[ARMS[1]].values())))
    return dict(device="Huawei P9 (EVA-AL10)", source=PDF_URL, source_sha256=PDF_SHA,
                scope="All equal-sized input/reference panels on pages 29-30, author's display-resolution examples",
                seeds=list(SEEDS), weights_sha256=hashes, excluded=skipped, n=len(cases),
                mean_input_db=mean(r["input_db"] for r in cases),
                mean_psnr_db={arm: mean(mean(r["scores"][arm].values()) for r in cases) for arm in ARMS},
                mean_real_minus_synthetic_db=mean(r["real_minus_synthetic_db"] for r in cases),
                real_wins=sum(r["real_minus_synthetic_db"] > 0 for r in cases), scenes=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p9-pdf", type=Path, help="Run the external pilot with the authors' supplement")
    args = parser.parse_args()
    torch.set_num_threads(4)
    DEST.mkdir(exist_ok=True)
    write_json(DEST / "uhdm.json", diagnose())
    if args.p9_pdf:
        write_json(DEST / "huawei_p9.json", evaluate_p9(args.p9_pdf))
