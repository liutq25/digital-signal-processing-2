"""Score preservation of intentional periodic RGB patterns with and without a user-supplied mask."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from threadpoolctl import threadpool_limits
import torch

from benchmark_refined import digest
from restore_rank2 import ROOT, restore_array
from train_jpeg_course import write_json


OUT = ROOT / "results/paper_extension/texture_protection"
CASES = ("printed_label", "woven_patch", "display_icon")


def pixels(image):
    return np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)


def make_case(index, noise_8bit):
    y, x = np.mgrid[:160, :192]
    u, v = x / 192, y / 160
    background = .48 + .05 * u + .04 * v + .025 * np.cos(2 * np.pi * v)
    base = background[:, :, None] + np.array([.015, -.02, .01])
    if index == 0:
        mask = (x >= 28) & (x < 112) & (y >= 35) & (y < 119)
        phase = 13*u + 8*v
    elif index == 1:
        mask = np.abs((u - .49) / .35) + np.abs((v - .52) / .43) < 1
        phase = 18*u - 6*v + 2*v**2
    else:
        radius = ((u-.58)/.27)**2 + ((v-.45)/.34)**2
        mask = (radius < 1) & (radius > .15)
        phase = 11*u + 16*v
    carrier = .12 * np.cos(2*np.pi*phase[:, :, None] + np.array([0, 2, 4.1]))
    # The exact same waveform is intentional inside the mask and interference outside.
    reference = pixels(base + mask[:, :, None] * carrier)
    rng = np.random.default_rng(81030 + index)
    observed = pixels(base + carrier + rng.normal(0, noise_8bit/255, base.shape))
    return reference, observed, mask


def region_rmse(pred, target, mask):
    error = pred.astype(np.float64) - target
    return {key:float(np.sqrt(np.mean(error[region]**2))) for key,region in (("inside", mask), ("outside", ~mask))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    panel = Image.new("RGB", (5*192, 28+3*160), "white")
    draw = ImageDraw.Draw(panel)
    for col, label in enumerate(("Reference", "Observed", "Preserve white", "Automatic", "User mask")):
        draw.text((col*192+8, 7), label, fill="black")
    for idx, case in enumerate(CASES):
        for noise in (0, 8):
            target, raw, mask = make_case(idx, noise)
            image = raw.astype(np.float32) / 255
            auto, info = restore_array(image)
            guarded, _ = restore_array(image, protect_mask=mask)
            if not np.array_equal(guarded[mask], image[mask]) or not np.array_equal(guarded[~mask], auto[~mask]):
                raise ValueError("Mask changed unprotected output or failed to preserve the selection")
            auto, guarded = pixels(auto), pixels(guarded)
            rows.append(dict(case=case, noise_sigma_8bit=noise, protected_pixels=int(mask.sum()),
                             detected_components=len(info["peaks"]), input=region_rmse(raw, target, mask),
                             automatic=region_rmse(auto, target, mask), protected=region_rmse(guarded, target, mask)))
            if noise == 0:
                stencil = Image.fromarray(mask.astype(np.uint8)*255)
                for col, tile in enumerate((Image.fromarray(target), Image.fromarray(raw), stencil,
                                            Image.fromarray(auto), Image.fromarray(guarded))):
                    panel.paste(tile, (col*192, 28+idx*160))
                if idx == 0:
                    Image.fromarray(raw).save(OUT / "input.png")
                    stencil.save(OUT / "mask.png")
    panel.save(OUT / "comparison.png")
    write_json(OUT / "metrics.json", dict(
        evaluator_sha256=digest(Path(__file__)), restore_sha256=digest(ROOT / "restore_rank2.py"),
        weights_sha256=info["weights_sha256"], seed=511, units="RGB RMSE in 8-bit levels",
        protocol="Three synthetic carriers, user-specified geometry, with or without additive noise. "
                 "Reference and masks are known by construction. Autorestoration uses the same default CourseCNN.",
        rows=rows))
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    torch.set_num_threads(4)
    with threadpool_limits(limits=1, user_api="blas"):
        main()
