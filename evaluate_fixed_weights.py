"""Replay the 256px V2 observations in paired input/DSP x B/D-weight cells."""
import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from benchmark_refined import digest
from cubic_study import CONDITIONS, stimuli
from demod_cubic_spectral import estimate_demod_chromatic_cubic
from factorial_confirm import compose
from factorial_train import ROOT, SEEDS, infer, input_array, OUT as COURSE
from factorial_infer import load_arm
from jpeg_restoration import tensor_features
from run_generalization_study import resize_max_side, scene_bootstrap
from train_jpeg_course import encode
from train_spectral_unet_jpeg import load_unet_arm, OUT as UNET
from utils.metrics import calculate_psnr


def main():
    archive = ROOT / "results/paper_extension/v2_universality"
    manifest_path = ROOT / "data/external_v2/manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    models, weight_hashes = {}, {}
    for kind, loader, folder in (("course", load_arm, COURSE), ("unet", load_unet_arm, UNET)):
        locked = json.loads((folder / "frozen_weights.json").read_bytes())["weights"]
        for arm in ("B", "D"):
            for seed in SEEDS:
                name = f"{arm}_{seed}.pt" if kind == "course" else f"{arm}_unet_{seed}.pt"
                actual = digest(folder / name)
                if actual != locked[name]:
                    raise ValueError(f"Weight mismatch: {name}")
                weight_hashes[name] = actual
                models[kind, arm, seed] = loader(arm, seed)
    rows = []
    for idx, rec in enumerate(manifest["scenes"]):
        path = ROOT / rec["path"]
        if digest(path) != rec["sha256"]:
            raise ValueError(f"Changed input: {path}")
        clean = resize_max_side(path, 256)
        stored = json.loads((archive / f"cases_256/scene_{idx:02d}.json").read_bytes())
        hashes = {r["cell"]: r["input_sha256"] for r in stored["rows"]}
        noise, stimuli_by_cell = stimuli(clean.shape, 60000 + idx, 0)
        for cell in CONDITIONS:
            stripe, truth = stimuli_by_cell[cell]
            obs, stream = encode(compose(clean, noise, stripe, 25, bool(truth)), 75, 2)
            if sha256(stream).hexdigest() != hashes[cell]:
                raise ValueError(f"JPEG mismatch: {idx} {cell}")
            filtered = estimate_demod_chromatic_cubic(obs)[0]
            scores = {}
            for stage, image in (("raw", obs), ("dsp", filtered)):
                tensor = tensor_features(input_array(image))
                for (kind, arm, seed), model in models.items():
                    scores.setdefault(f"{kind}_{arm}_{stage}", {})[str(seed)] = float(
                        calculate_psnr(infer(model, tensor), clean))
            rows.append(dict(scene=idx, source=rec["name"], cell=cell, jpeg_sha256=hashes[cell], psnr=scores))
        print(f"Verified {idx + 1}/{len(manifest['scenes'])} scenes", flush=True)

    contrasts = {}
    for group, cells in (("striped", set(CONDITIONS) - {"none"}), ("no_stripe", {"none"})):
        contrasts[group] = {}
        for kind in ("course", "unet"):
            for arm in ("B", "D"):
                by_scene = []
                for idx in range(len(manifest["scenes"])):
                    gaps = [r["psnr"][f"{kind}_{arm}_dsp"][str(s)] - r["psnr"][f"{kind}_{arm}_raw"][str(s)]
                            for r in rows if r["scene"] == idx and r["cell"] in cells for s in SEEDS]
                    by_scene.append(float(np.mean(gaps)))
                contrasts[group][f"{kind}_{arm}"] = scene_bootstrap(by_scene)
    result = dict(seeds=list(SEEDS), scenes=len(manifest["scenes"]), manifest_sha256=digest(manifest_path),
                  evaluator_sha256=digest(Path(__file__)), weight_sha256=weight_hashes, contrasts_db=contrasts, rows=rows)
    output = ROOT / "results/paper_extension/fixed_weight_replay.json"
    with NamedTemporaryFile(dir=output.parent, mode="w", encoding="utf-8", delete=False) as tmp:
        json.dump(result, tmp, indent=2, allow_nan=False)
    Path(tmp.name).replace(output)


if __name__ == "__main__":
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        main()
