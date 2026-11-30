"""Standalone CLI for Rank-2 Chromatic-Gated Cubic DSP + CourseCNN / SpectralResUNet restoration.

Handles EXIF orientation, 16-bit PNG scaling, opaque RGBA ICC preservation,
overwrite protection, and SHA-256 weight verification without modifying any
frozen historical protocol scripts.
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch

from benchmark_refined import digest
from demod_cubic_spectral import estimate_demod_chromatic_cubic
from factorial_infer import load_arm
from factorial_train import OUT as FACTORIAL_OUT, ROOT, infer, input_array
from jpeg_restoration import tensor_features
from real_sensor_artifacts import suppress_real_sensor_artifacts
from train_spectral_unet_jpeg import OUT as UNET_OUT, load_unet_arm


def read_rgb_safe(path: Path):
    """Read an image into float32 [0,1] HWC RGB, honoring EXIF orientation and 16-bit depth."""
    with Image.open(path) as src:
        fmt = src.format
        icc = src.info.get("icc_profile")
        oriented = ImageOps.exif_transpose(src)
        if oriented.mode.startswith("I;16"):
            arr = np.asarray(oriented, dtype=np.float32) / 65535.0
            if arr.ndim == 2:
                arr = np.repeat(arr[:, :, None], 3, axis=2)
            rgb = np.clip(arr, 0.0, 1.0)
        else:
            rgb = np.asarray(oriented.convert("RGB"), dtype=np.float32) / 255.0
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not np.isfinite(rgb).all():
        raise ValueError(f"Unsupported or non-finite image: {path}")
    return rgb, fmt, icc


def save_rgb_safe(path: Path, array: np.ndarray, icc_profile=None):
    array = np.asarray(array, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError("Restored image contains non-finite values")
    u8 = np.rint(np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)
    img = Image.fromarray(u8, mode="RGB")
    tmp = path.with_suffix(".part.png")
    kwargs = {"format": "PNG"}
    if icc_profile:
        kwargs["icc_profile"] = icc_profile
    img.save(tmp, **kwargs)
    tmp.replace(path)


def load_verified_backbone(backbone: str, seed: int = 511):
    if backbone == "course":
        name = f"D_{seed}.pt"
        expected = json.loads((FACTORIAL_OUT / "frozen_weights.json").read_text(encoding="utf-8"))["weights"][name]
        actual = digest(FACTORIAL_OUT / name)
        if actual != expected:
            raise ValueError(f"Checkpoint hash mismatch for {name}")
        return load_arm("D", seed), name, actual
    if backbone == "unet":
        name = f"D_unet_{seed}.pt"
        expected = json.loads((UNET_OUT / "frozen_weights.json").read_text(encoding="utf-8"))["weights"][name]
        actual = digest(UNET_OUT / name)
        if actual != expected:
            raise ValueError(f"Checkpoint hash mismatch for {name}")
        return load_unet_arm("D", seed), name, actual
    raise ValueError(f"Unknown backbone: {backbone}")


def restore_array(
    obs: np.ndarray,
    *,
    backbone: str = "course",
    seed: int = 511,
    periodic: bool = True,
    protect_achromatic: bool = True,
    min_rank2_ratio: float = 0.06,
    enable_demod: bool = True,
    sensor_artifacts: bool = False,
    skip_cnn: bool = False,
):
    work = obs
    sensor_info = dict(enabled=False, any_applied=False)
    if sensor_artifacts:
        work, s_res = suppress_real_sensor_artifacts(work)
        sensor_info = dict(enabled=True, **s_res)
    if periodic:
        filtered, peaks, decision = estimate_demod_chromatic_cubic(
            work,
            protect_achromatic=protect_achromatic,
            min_rank2_ratio=min_rank2_ratio,
            enable_demod=enable_demod,
        )
    else:
        filtered, peaks, decision = work, [], dict(selected="disabled")
    if skip_cnn:
        output = np.clip(filtered, 0.0, 1.0).astype(np.float32)
        weight_name, weight_sha = None, None
    else:
        model, weight_name, weight_sha = load_verified_backbone(backbone, seed)
        tensor = tensor_features(input_array(filtered))
        output = infer(model, tensor)
    info = dict(
        backbone=None if skip_cnn else backbone,
        weight_file=weight_name,
        weights_sha256=weight_sha,
        periodic=periodic,
        protect_achromatic=protect_achromatic,
        min_rank2_ratio=min_rank2_ratio,
        enable_demod=enable_demod,
        sensor_artifacts=sensor_info,
        peaks=peaks,
        decision=decision,
    )
    return output, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noisy", type=Path, required=True, help="Input RGB/grayscale/16-bit JPEG or PNG path")
    parser.add_argument("--out", type=Path, default=ROOT / "results/my_rank2", help="Output directory")
    parser.add_argument("--backbone", choices=("course", "unet"), default="course",
                        help="CNN denoiser backbone: course (57.5k CourseCNN) or unet (57.2k SpectralResUNet)")
    parser.add_argument("--seed", type=int, choices=(511, 733, 947), default=511)
    parser.add_argument("--no-periodic", action="store_true", help="Skip periodic stripe removal")
    parser.add_argument("--no-demod", action="store_true", help="Disable checkerboard lock-in envelope demodulation")
    parser.add_argument("--allow-achromatic", action="store_true",
                        help="Disable chromatic/Rank-2 texture protection (use for grayscale/in-phase stripes)")
    parser.add_argument("--min-rank2", type=float, default=0.06,
                        help="Rank-2 singular value ratio threshold (default 0.06; 0.0 disables Rank-1 gate)")
    parser.add_argument("--sensor-artifacts", action="store_true",
                        help="Enable gated rolling-shutter flicker debanding and CCD vertical smear suppression")
    parser.add_argument("--dsp-only", action="store_true",
                        help="Skip the CNN denoiser stage (useful for clean high-res photos with sensor banding)")
    args = parser.parse_args()

    if not args.noisy.is_file():
        parser.error(f"Input file does not exist: {args.noisy}")
    dest_img = args.out / "restored.png"
    if args.noisy.resolve() == dest_img.resolve():
        parser.error("Choose a different --out directory to avoid overwriting the input image")
    if not np.isfinite(args.min_rank2) or args.min_rank2 < 0:
        parser.error("--min-rank2 must be finite and >= 0")

    obs, fmt, icc = read_rgb_safe(args.noisy)
    if min(obs.shape[:2]) < 16:
        parser.error("Input image must be at least 16x16 pixels")

    torch.set_num_threads(4)
    protect = not args.allow_achromatic
    min_r2 = 0.0 if args.allow_achromatic else args.min_rank2
    output, info = restore_array(
        obs,
        backbone=args.backbone,
        seed=args.seed,
        periodic=not args.no_periodic,
        protect_achromatic=protect,
        min_rank2_ratio=min_r2,
        enable_demod=not args.no_demod,
        sensor_artifacts=args.sensor_artifacts,
        skip_cnn=args.dsp_only,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    save_rgb_safe(dest_img, output, icc_profile=icc)
    info.update(
        input_format=fmt,
        input_shape=list(obs.shape),
        input_sha256=sha256(args.noisy.read_bytes()).hexdigest(),
        preserved_icc=bool(icc),
    )
    (args.out / "inference.json").write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
    print(dest_img)


if __name__ == "__main__":
    main()
