"""JPEG-specific inference with the project's spectral estimator and CourseCNN."""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from PIL import Image

from demo_restoration import read, save
from joint_spectral import estimate_interference_joint
from restoration import ROOT, estimate_sigma
from tiny_cnn import CourseCNN


RUN = ROOT / "results/jpeg_course"
VARIANTS = ("adapted_rgb", "adapted_yc", "adapted_yc_stripe")


def make_model(variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown model {variant}")
    original = torch.load(ROOT / "results/checkpoints/course_cnn.pth", map_location="cpu", weights_only=True)
    model = CourseCNN(**original["architecture"])
    model.load_state_dict(original["state_dict"])
    channels = {"adapted_rgb":4, "adapted_yc":5, "adapted_yc_stripe":8}[variant]
    if channels > 4:
        old = model.head[0]
        new = nn.Conv2d(channels, old.out_channels, 3, padding=1, padding_mode="replicate")
        with torch.no_grad():
            new.weight.zero_()
            new.weight[:, :4].copy_(old.weight)
            new.bias.copy_(old.bias)
        model.head[0] = new
    return model


def features(observation, filtered):
    # Channel order shared with training. High-pass levels are measured on the
    # decoded signal, so they describe residual variation after JPEG quantization.
    y = filtered @ np.array([.299, .587, .114], np.float32)
    chroma = np.stack([.564*(filtered[:,:,2]-y), .713*(filtered[:,:,0]-y)], axis=-1)
    def detail_mad(planes):
        h, w = planes.shape[:2]
        a = planes[:h-h%2, :w-w%2]
        hh = (a[::2, ::2]-a[::2, 1::2]-a[1::2, ::2]+a[1::2, 1::2])*.5
        return np.median(np.abs(hh-np.median(hh, axis=(0, 1))))/.67448975
    levels = [estimate_sigma(filtered), detail_mad(y), detail_mad(chroma)]
    return np.dstack((filtered, *[np.full_like(y, s) for s in levels], observation-filtered))


def select_channels(tensor, variant):
    if variant == "adapted_rgb":
        return tensor[:, :4]
    if variant == "adapted_yc":
        return torch.cat([tensor[:, :3], tensor[:, 4:6]], 1)
    if variant == "adapted_yc_stripe":
        return torch.cat([tensor[:, :3], tensor[:, 4:]], 1)
    raise ValueError(variant)


def tensor_features(array):
    return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))[None]


@torch.inference_mode()
def predict(model, tensor, variant):
    return model(select_channels(tensor, variant))[0].permute(1, 2, 0).clamp(0, 1).numpy()


def load_model(variant):
    model = make_model(variant)
    checkpoint = torch.load(RUN / (variant + ".pt"), weights_only=True, map_location="cpu")
    if checkpoint["variant"] != variant:
        raise ValueError("Incorrect checkpoint variant")
    model.load_state_dict(checkpoint["model"])
    return model.eval()


def main():
    from jpeg_decode import read_observation
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noisy", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=ROOT/"results/jpeg_inference")
    parser.add_argument("--variant", choices=VARIANTS, help="Default: highest validation PSNR")
    parser.add_argument("--no-periodic", action="store_true", help="Preserve natural periodic textures")
    args = parser.parse_args()
    torch.set_num_threads(4)
    with Image.open(args.noisy) as source:
        fmt = source.format
    obs = read_observation(args.noisy)
    if min(obs.shape[:2]) < 16:
        parser.error("Use an RGB image at least 16 pixels wide and high")
    variant = args.variant or json.loads((RUN/"selection.json").read_text())["selected"]
    filtered, peaks = (obs, []) if args.no_periodic else estimate_interference_joint(obs)
    estimate = predict(load_model(variant), tensor_features(features(obs, filtered)), variant)
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out/"restored.png", estimate)
    info = dict(input_format=fmt, model=variant, peaks=peaks, periodic=not args.no_periodic)
    (args.out/"inference.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(args.out/"restored.png")


if __name__ == "__main__":
    main()
