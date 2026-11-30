"""Retrospective checks for the photo tone option and the existing texture failures."""
from hashlib import sha256
import json
import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab
import torch

from benchmark_refined import digest, metrics
from cubic_analysis import bootstrap_indices, records
from cubic_study import OUT as CUBIC, TEXTURES, stimuli, texture_observation, texture_ref
from factorial_confirm import compose, reference
from factorial_infer import load_arm
from factorial_train import OUT as WEIGHTS, infer, input_array
from jpeg_restoration import tensor_features
from joint_spectral import estimate_interference_joint
from restore_photo import preserve_tone, TONE_SIGMA
from review_photo_cases import OUT, rgb8
from train_jpeg_course import encode, write_json


def export_metrics(estimate, clean, reference_lab):
    pixels = rgb8(estimate)
    score = metrics(pixels.astype(np.float32) / 255, clean)
    score["de00"] = float(deltaE_ciede2000(reference_lab, rgb2lab(pixels[::4, ::4])).mean())
    return score


def check_input(bitstream, row):
    if sha256(bitstream).hexdigest() != row["input_sha256"]:
        raise ValueError("Reconstructed JPEG differs from the frozen observation")


def quadratic_removal(observed, row):
    filtered, peaks = estimate_interference_joint(observed)
    removed = observed.astype(np.float64) - filtered
    energy = np.mean(removed ** 2)
    rms = float(np.sqrt(energy))
    if (not peaks or len(peaks) != len(row["old_peaks"])
            or not np.isclose(rms, row["old_removed_rms"], atol=1e-7, rtol=1e-5)):
        raise ValueError("Quadratic subtraction differs from the archived result")
    chroma = removed - removed.mean(axis=2, keepdims=True)
    return dict(rms_8bit=255*rms, chroma_energy_fraction=float(np.mean(chroma ** 2)/energy),
                components=len(peaks), input_sha256=row["input_sha256"])


def summarize(scenes, rows):
    indices = bootstrap_indices(scenes)
    results = {}
    for metric in ("psnr", "ssim", "de00"):
        # records() verifies scene and draw order; average the two draws within each scene.
        scores = np.array([[r[option][metric] for option in ("off", "on")] for r in rows])
        scene_means = scores.reshape(len(scenes), 2, 2).mean(axis=1)
        off, on = scene_means.T
        change = on - off
        results[metric] = dict(
            off=float(off.mean()), on=float(on.mean()), on_minus_off=float(change.mean()),
            scene_bootstrap_ci95=np.percentile(change[indices].mean(axis=1), [2.5, 97.5]).tolist(),
            improved_scenes=int((change < 0 if metric == "de00" else change > 0).sum()),
            min_change=float(change.min()), max_change=float(change.max()),
        )
    return results


def main():
    spec, packets, textures = records()
    by_key = {(p["scene"], p["draw"]): p["rows"] for p in packets}
    checkpoint = digest(WEIGHTS / "D_511.pt")
    if checkpoint != json.loads((WEIGHTS / "frozen_weights.json").read_bytes())["weights"]["D_511.pt"]:
        raise ValueError("Photo checkpoint changed")
    model = load_arm("D", 511)
    results, removals = [], []
    errors = dict(psnr=0., ssim=0.)
    for scene in spec["scenes"]:
        idx = scene["id"]
        clean = reference(scene)
        reference_lab = rgb2lab(clean[::4, ::4].astype(np.float64))
        for draw in (0, 1):
            cells = by_key[idx, draw]
            row = cells["none"]
            noise, conditions = stimuli(clean.shape, 9000 + idx, draw)
            observed, bitstream = encode(compose(clean, noise, conditions["none"][0], 25, False), 75, 2)
            check_input(bitstream, row)
            if row["new_peaks"] or row["new_removed_rms"] != 0:
                raise ValueError("The cached raw-CNN input requires a nonzero DSP subtraction")
            tensor = tensor_features(input_array(observed)).contiguous(memory_format=torch.channels_last)
            output = infer(model, tensor)
            archived = row["scores"]["new_511"]
            for metric, value in metrics(output, clean).items():
                errors[metric] = max(errors[metric], abs(archived[metric]-value))
            results.append(dict(scene=idx, draw=draw, input_sha256=row["input_sha256"],
                                off=export_metrics(output, clean, reference_lab),
                                on=export_metrics(preserve_tone(observed, output), clean, reference_lab)))
            if idx == 0 and draw == 0:
                for cell in ("QF", "QV"):
                    obs, stream = encode(compose(clean, noise, conditions[cell][0], 25, True), 75, 2)
                    check_input(stream, cells[cell])
                    removals.append(dict(example=f"scene 00 draw 0 {cell}",
                                         **quadratic_removal(obs, cells[cell])))
    if errors["psnr"] > 1e-4 or errors["ssim"] > 1e-5:
        raise ValueError(f"Replayed baseline differs from the archive: {errors}")
    source_names = list(TEXTURES)
    for row in textures:
        name = row["name"]
        if name not in TEXTURES or row["new_removed_rms"] <= 1/255:
            continue
        if digest(TEXTURES[name]) != spec["textures"][name] or row["decision"]["selected"] != "quadratic":
            raise ValueError("Texture reference or selected branch differs")
        obs, stream = texture_observation(texture_ref(name), source_names.index(name), row["sigma"])
        check_input(stream, row)
        removals.append(dict(example=name, sigma=row["sigma"], **quadratic_removal(obs, row)))
    report = dict(
        design="Retrospective; all 30 archived scene proxies and their two no-added-stripe draws. "
               "Fixed D_511; sigma25, JPEG Q75/420, 256 long side. Paired comparisons on rounded 8-bit "
               "outputs against the existing float reference. Mean pixel CIEDE2000 on a fixed stride-4 "
               "sRGB grid. Means and descriptive intervals are scene-weighted; 10000 stratified resamples.",
        protocol_sha256=digest(CUBIC/"protocol.json"), checkpoint_sha256=checkpoint,
        tone_sigma_pixels=TONE_SIGMA, replay_max_error=errors, scene_count=len(spec["scenes"]),
        summary=summarize(spec["scenes"], results), observations=results,
        quadratic_removal_examples=removals,
    )
    write_json(OUT / "tone_controls.json", report)
    print(json.dumps(dict(summary=report["summary"], removals=removals, replay_max_error=errors), indent=2))


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
