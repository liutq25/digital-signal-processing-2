"""Standalone CLI for Rank-2 Chromatic-Gated Cubic DSP + CourseCNN / SpectralResUNet restoration.

Handles EXIF orientation, 16-bit PNG scaling, opaque RGBA ICC preservation,
overwrite protection, and SHA-256 weight verification without modifying any
frozen historical protocol scripts.
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import argparse
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch

from demod_cubic_spectral import estimate_demod_chromatic_cubic
from factorial_train import OUT as FACTORIAL_OUT, ROOT, infer, input_array
from jpeg_restoration import make_model, tensor_features
from real_sensor_artifacts import suppress_real_sensor_artifacts
from spectral_unet import SpectralResUNet
from train_spectral_unet_jpeg import CFG, OUT as UNET_OUT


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


def read_protection_mask(path, size):
    with Image.open(path) as src:
        if src.format != "PNG" or src.mode not in ("1", "L") or "transparency" in src.info:
            raise ValueError("Use an opaque black-and-white grayscale PNG protection mask")
        mask = ImageOps.exif_transpose(src).convert("L")
        if mask.size != size:
            raise ValueError(f"Mask size {mask.size} differs from displayed input size {size}")
        colors = mask.getcolors(2)
        if colors is None or any(value not in (0, 255) for _, value in colors):
            raise ValueError("The protection mask must contain only black (0) and white (255)")
        return np.asarray(mask) == 255


def backbone_paths(backbone, seed):
    if backbone == "course":
        return FACTORIAL_OUT, f"D_{seed}.pt"
    if backbone == "unet":
        return UNET_OUT, f"D_unet_{seed}.pt"
    raise ValueError(f"Unknown backbone: {backbone}")


def load_verified_backbone(backbone: str, seed: int = 511):
    folder, name = backbone_paths(backbone, seed)
    expected = json.loads((folder / "frozen_weights.json").read_bytes())["weights"][name]
    payload = (folder / name).read_bytes()
    actual = sha256(payload).hexdigest()
    if actual != expected:
        raise ValueError(f"Checkpoint hash mismatch for {name}")
    checkpoint = torch.load(BytesIO(payload), weights_only=True, map_location="cpu")
    if backbone == "course":
        model = make_model("adapted_rgb").to(memory_format=torch.channels_last)
    else:
        model = SpectralResUNet(**CFG)
    model.load_state_dict(checkpoint["model"])
    return model.eval().requires_grad_(False), name, actual


def file_version(path):
    stat = path.stat()
    return path, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=6)
def _inference_backbone(backbone, seed, versions):
    # Keep inference instances private. A changed checkpoint or lock forces verification again.
    return load_verified_backbone(backbone, seed)


def restore_array(
    obs: np.ndarray,
    *,
    backbone: str = "course",
    seed: int = 511,
    periodic: bool = True,
    protect_achromatic: bool = True,
    min_rank2_ratio: float = 0.06,
    enable_demod: bool = True,
    pnp_iq: bool = False,
    curved_tiles: bool = False,
    pnp_iters: int = 3,
    sensor_artifacts: bool = False,
    skip_cnn: bool = False,
    protect_mask: np.ndarray | None = None,
):
    if protect_mask is not None:
        if protect_mask.dtype != np.bool_ or protect_mask.shape != obs.shape[:2]:
            raise ValueError("protect_mask must be a boolean array matching the input height and width")
    work = obs
    sensor_info = dict(enabled=False, any_applied=False)
    if sensor_artifacts:
        work, s_res = suppress_real_sensor_artifacts(work)
        sensor_info = dict(enabled=True, **s_res)
    pnp_info = None
    tiled_info = None
    if periodic and pnp_iq and not skip_cnn:
        from pnp_varpro import restore_pnp_varpro

        folder, name = backbone_paths(backbone, seed)
        paths = [folder / name, folder / "frozen_weights.json"]
        if backbone == "course":
            paths.append(ROOT / "results/checkpoints/course_cnn.pth")
        versions = tuple(file_version(path) for path in paths)
        model, weight_name, weight_sha = _inference_backbone(backbone, seed, versions)
        output, pnp_info = restore_pnp_varpro(
            work,
            model,
            protect_achromatic=protect_achromatic,
            min_rank2_ratio=min_rank2_ratio,
            n_iters=pnp_iters,
            enable_tiled_fallback=curved_tiles,
            tile_min_rank2=max(0.10, min_rank2_ratio),
        )
        peaks = []
        decision = pnp_info.get("decision", dict(selected=pnp_info.get("mode", "pnp_iq")))
        tiled_info = pnp_info.get("tiled_info")
    else:
        if periodic:
            filtered, peaks, decision = estimate_demod_chromatic_cubic(
                work,
                protect_achromatic=protect_achromatic,
                min_rank2_ratio=min_rank2_ratio,
                enable_demod=enable_demod,
            )
            if not peaks and curved_tiles:
                from curved_local_varpro import estimate_tiled_curved_chromatic

                filtered, tiled_info = estimate_tiled_curved_chromatic(
                    work,
                    min_rank2_ratio=max(0.10, min_rank2_ratio),
                    enable_iq=enable_demod,
                )
        else:
            filtered, peaks, decision = work, [], dict(selected="disabled")
        if skip_cnn:
            output = np.clip(filtered, 0.0, 1.0).astype(np.float32)
            weight_name, weight_sha = None, None
        else:
            folder, name = backbone_paths(backbone, seed)
            paths = [folder / name, folder / "frozen_weights.json"]
            if backbone == "course":
                paths.append(ROOT / "results/checkpoints/course_cnn.pth")
            versions = tuple(file_version(path) for path in paths)
            model, weight_name, weight_sha = _inference_backbone(backbone, seed, versions)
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
        pnp_iq=pnp_iq,
        curved_tiles=curved_tiles,
        sensor_artifacts=sensor_info,
        peaks=peaks,
        decision=decision,
    )
    if pnp_info is not None:
        info["pnp_info"] = pnp_info
    if tiled_info is not None:
        info["tiled_info"] = tiled_info
    if protect_mask is not None:
        output = np.where(protect_mask[:, :, None], obs, output)
        info["protected_pixels"] = int(np.count_nonzero(protect_mask))
    return output, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noisy", type=Path, nargs="+", required=True, help="One or more input images; batches get one output directory per stem")
    parser.add_argument("--out", type=Path, default=ROOT / "results/my_rank2", help="Output directory")
    parser.add_argument("--protect-mask", type=Path, nargs="+", help="One binary grayscale PNG per input, in displayed orientation; white preserves original pixels")
    parser.add_argument("--backbone", choices=("course", "unet"), default="course",
                        help="CNN denoiser backbone: course (57.5k CourseCNN) or unet (57.2k SpectralResUNet)")
    parser.add_argument("--seed", type=int, choices=(511, 733, 947), default=511)
    parser.add_argument("--no-periodic", action="store_true", help="Skip periodic stripe removal")
    parser.add_argument("--no-demod", action="store_true", help="Disable checkerboard lock-in envelope demodulation")
    parser.add_argument("--pnp-iq", action="store_true",
                        help="Enable closed-loop 2-DOF Complex I/Q PnP-VarPro alternating refinement (Direction 3)")
    parser.add_argument("--pnp-iters", type=int, default=3,
                        help="Number of PnP-IQ alternating iterations (default 3)")
    parser.add_argument("--curved-tiles", action="store_true",
                        help="Enable overlapping local-polynomial Rank-2 tiled fallback for strongly curved moire (Direction 2)")
    parser.add_argument("--allow-achromatic", action="store_true",
                        help="Disable chromatic/Rank-2 texture protection (use for grayscale/in-phase stripes)")
    parser.add_argument("--min-rank2", type=float, default=0.06,
                        help="Rank-2 singular value ratio threshold (default 0.06; 0.0 disables Rank-1 gate)")
    parser.add_argument("--sensor-artifacts", action="store_true",
                        help="Enable gated rolling-shutter flicker debanding and CCD vertical smear suppression")
    parser.add_argument("--dsp-only", action="store_true",
                        help="Skip the CNN denoiser stage (useful for clean high-res photos with sensor banding)")
    args = parser.parse_args()

    folders = [args.out] if len(args.noisy) == 1 else [args.out / p.stem for p in args.noisy]
    if len({p.resolve() for p in folders}) != len(folders):
        parser.error("Batch input names must have distinct stems")
    inputs = {path.resolve() for path in args.noisy}
    masks = args.protect_mask or []
    if masks and len(masks) != len(args.noisy):
        parser.error("Supply one protection mask per input, in the same order")
    inputs.update(mask.resolve() for mask in masks)
    checked_masks = []
    for idx, (path, folder) in enumerate(zip(args.noisy, folders)):
        if not path.is_file():
            parser.error(f"Input file does not exist: {path}")
        if any((folder / name).resolve() in inputs for name in ("restored.png", "inference.json", "restored.part.png")):
            parser.error("Choose a different --out directory to avoid overwriting an input")
        if masks:
            try:
                with Image.open(path) as src:
                    size = src.size[::-1] if src.getexif().get(274) in (5, 6, 7, 8) else src.size
                payload = masks[idx].read_bytes()
                checked_masks.append((read_protection_mask(BytesIO(payload), size), sha256(payload).hexdigest()))
            except (OSError, ValueError) as exc:
                parser.error(f"Invalid mask for {path.name}: {exc}")
    if not np.isfinite(args.min_rank2) or args.min_rank2 < 0:
        parser.error("--min-rank2 must be finite and >= 0")

    torch.set_num_threads(4)
    for idx, (path, folder) in enumerate(zip(args.noisy, folders)):
        obs, fmt, icc = read_rgb_safe(path)
        if min(obs.shape[:2]) < 16:
            parser.error("Input image must be at least 16x16 pixels")

        protect = not args.allow_achromatic
        min_r2 = 0.0 if args.allow_achromatic else args.min_rank2
        mask, mask_sha = checked_masks[idx] if checked_masks else (None, None)
        output, info = restore_array(
            obs,
            backbone=args.backbone,
            seed=args.seed,
            periodic=not args.no_periodic,
            protect_achromatic=protect,
            min_rank2_ratio=min_r2,
            enable_demod=not args.no_demod,
            pnp_iq=args.pnp_iq,
            curved_tiles=args.curved_tiles,
            pnp_iters=args.pnp_iters,
            sensor_artifacts=args.sensor_artifacts,
            skip_cnn=args.dsp_only,
            protect_mask=mask,
        )
        if mask is not None:
            info["protect_mask_sha256"] = mask_sha
        folder.mkdir(parents=True, exist_ok=True)
        dest_img = folder / "restored.png"
        save_rgb_safe(dest_img, output, icc_profile=icc)
        info.update(
            input_format=fmt,
            input_shape=list(obs.shape),
            input_sha256=sha256(path.read_bytes()).hexdigest(),
            preserved_icc=bool(icc),
        )
        (folder / "inference.json").write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
        print(dest_img)


if __name__ == "__main__":
    main()
