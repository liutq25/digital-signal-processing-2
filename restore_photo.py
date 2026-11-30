"""Restore camera photos with the frozen course model and export their display colors."""
import argparse
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps
import torch

from restore_image import restore_cubic_jpeg
from train_jpeg_course import write_json


SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
SRGB_BYTES = SRGB.tobytes()


def render_srgb(image, profile_bytes):
    profile = ImageCms.ImageCmsProfile(BytesIO(profile_bytes))
    return ImageCms.profileToProfile(
        image, profile, SRGB, outputMode="RGB",
        renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
    )


def read_photo(path, *, allow_png=False):
    with Image.open(path) as source:
        fmt = source.format
        if fmt == "PNG" and allow_png:
            if ("A" in source.getbands() or "transparency" in source.info) and source.convert("RGBA").getchannel("A").getextrema()[0] < 255:
                raise ValueError("Screen restoration requires an opaque photo.")
        elif fmt != "JPEG":
            raise ValueError("Expected a camera JPEG for the JPEG restoration model.")
        embedded = source.info.get("icc_profile")
        orientation = int(source.getexif().get(274, 1))
        photo = ImageOps.exif_transpose(source)
    description = "untagged (assumed sRGB)"
    profile = embedded or SRGB_BYTES
    if embedded:
        parsed = ImageCms.ImageCmsProfile(BytesIO(embedded))
        description = ImageCms.getProfileDescription(parsed).strip()
        if photo.mode != "RGB":
            photo = render_srgb(photo, embedded)
            profile = SRGB_BYTES
    photo = photo.convert("RGB")
    info = dict(source_format=fmt, source_profile=description, source_orientation=orientation,
                embedded_icc_sha256=sha256(embedded).hexdigest() if embedded else None,
                output_size=list(photo.size))
    return photo, profile, info


TONE_SIGMA = 8.0  # Pixels, equal to the radius of the eight 3x3 convolutions in CourseCNN.


def preserve_tone(observed, restored):
    # Retain the input's broad RGB tone while allowing local CNN corrections.
    slow_change = cv2.GaussianBlur(restored - observed, (0, 0), TONE_SIGMA,
                                   borderType=cv2.BORDER_REFLECT_101)
    return (restored - slow_change).clip(0, 1)


def denoise_screen_background(page, weight):
    prediction, info = restore_cubic_jpeg(page, periodic=False)
    detail = preserve_tone(page, prediction) - page
    correction = np.clip(.25*detail, -2/255, 2/255)
    return np.clip(page + weight[:, :, None]*correction, 0, 1), info


def restore_screen_page(observed, region, periodic=True):
    from screen_banding import remove_page_bands

    x, y, w, h = region
    if x < 0 or y < 0 or min(w, h) < 1 or x+w > observed.shape[1] or y+h > observed.shape[0]:
        raise ValueError("Screen page rectangle must be inside the oriented photo (left, top, width, height).")
    page = observed[y:y+h, x:x+w]
    filtered, weight, screen = remove_page_bands(page)
    screen.update(region=list(region), subtracted=False, cnn_calls=0)
    if weight is None:
        return observed, dict(model=None, peaks=[], phase=dict(selected="unchanged"), screen=screen)
    # Both arms use the same spatial support and CNN. --no-periodic skips just the subtraction.
    cnn_input = filtered if periodic else page
    restored, info = denoise_screen_background(cnn_input, weight)
    result = observed.copy()
    result[y:y+h, x:x+w] = restored
    screen.update(subtracted=periodic, cnn_calls=1, cnn_detail_fraction=.25, cnn_limit_8bit=2.)
    if periodic:
        kx, ky = screen["frequency_xy"]
        info.update(peaks=[dict(kx=kx, ky=ky, coordinate_system="cycles across page rectangle")],
                    phase=dict(selected="screen_harmonics"))
    info["screen"] = screen
    return result, info


def denoise_moire_background(image, support):
    """The same D_511 detail correction as denoise_screen_background, tiled at native resolution."""
    import json
    from factorial_infer import load_arm
    from factorial_train import OUT, infer
    from jpeg_restoration import tensor_features
    from optimized_tiling import _axis_cores
    from restoration import estimate_sigma

    name = "D_511.pt"
    signature = json.loads((OUT / "frozen_weights.json").read_bytes())["weights"][name]
    if sha256((OUT/name).read_bytes()).hexdigest() != signature:
        raise ValueError("The screen CNN checkpoint differs from the evaluated weights.")
    network = load_arm("D", 511)
    sigma = estimate_sigma(image)
    output = image.copy()
    h, w = image.shape[:2]
    calls = 0
    # Eight 3x3 convolutions followed by a float Gaussian with sigma 8 (radius 32).
    # Use a single whole-image noise estimate, including when an adjacent core is empty.
    for sy, ey, y0, y1 in _axis_cores(h, 320, 40):
        for sx, ex, x0, x1 in _axis_cores(w, 320, 40):
            weight = support[sy:ey, sx:ex, None]
            if not np.any(weight):
                continue
            patch = image[y0:y1, x0:x1]
            features = np.dstack((patch, np.full(patch.shape[:2], sigma, np.float32)))
            tensor = tensor_features(features).contiguous(memory_format=torch.channels_last)
            prediction = infer(network, tensor)
            detail = preserve_tone(patch, prediction) - patch
            core = detail[sy-y0:ey-y0, sx-x0:ex-x0]
            output[sy:ey, sx:ex] += weight*np.clip(.25*core, -2/255, 2/255)
            calls += 1
    np.clip(output, 0, 1, out=output)
    return output, dict(model=name, weights_sha256=signature, cnn_calls=calls, noise_sigma=sigma)


def restore_screen_moire(observed, periodic=True):
    from screen_moire import suppress_ui_moire

    filtered, support, record = suppress_ui_moire(observed)
    if support is None:
        return observed, dict(model=None, peaks=[], phase=dict(selected="unchanged"),
                              screen_moire=dict(record, subtracted=False, cnn_calls=0))
    output, info = denoise_moire_background(filtered if periodic else observed, support)
    record.update(subtracted=periodic, cnn_calls=info["cnn_calls"], cnn_detail_fraction=.25, cnn_limit_8bit=2.)
    info.update(peaks=[], phase=dict(selected="local_screen_spectra" if periodic else "disabled"),
                screen_moire=record)
    return output, info


def restore_photo(path, folder, periodic=True, keep_tone=False, screen_region=None, screen_moire=False):
    names = ("restored.png", "restored_srgb.png", "inference.json")
    if any((folder / name).resolve() == path.resolve() for name in names):
        raise ValueError("Choose an output folder distinct from the input file.")
    if screen_region is not None and screen_moire:
        raise ValueError("Choose one screen mode.")
    photo, profile, info = read_photo(path, allow_png=screen_moire or screen_region is not None)
    if min(photo.size) < 16:
        raise ValueError("Input dimensions must be at least 16 pixels.")
    observed = np.asarray(photo, dtype=np.float32) / 255
    if screen_moire:
        output, model_info = restore_screen_moire(observed, periodic=periodic)
        apply_tone = bool(model_info["screen_moire"]["cnn_calls"])
    elif screen_region is None:
        output, model_info = restore_cubic_jpeg(observed, periodic=periodic)
        apply_tone = keep_tone and not model_info["peaks"]
        if apply_tone:
            output = preserve_tone(observed, output)
    else:
        output, model_info = restore_screen_page(observed, screen_region, periodic=periodic)
        apply_tone = bool(model_info["screen"]["cnn_calls"])
    native = Image.fromarray(np.rint(np.clip(output, 0, 1) * 255).astype(np.uint8))
    portable = render_srgb(native, profile)
    folder.mkdir(exist_ok=True, parents=True)
    native.save(folder / names[0], icc_profile=profile)
    portable.save(folder / names[1], icc_profile=SRGB_BYTES)
    info.update(model_info, periodic=periodic, source_sha256=sha256(path.read_bytes()).hexdigest(),
                output_icc_sha256=sha256(profile).hexdigest(), portable_profile="sRGB",
                rendering_intent="relative colorimetric", keep_tone_requested=keep_tone,
                keep_tone_applied=apply_tone, tone_sigma_pixels=TONE_SIGMA if apply_tone else None)
    write_json(folder / names[2], info)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noisy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-periodic", action="store_true", help="Skip stripe subtraction with the same CNN.")
    parser.add_argument("--keep-tone", action="store_true",
                        help="Retain broad source tones when no stripe has been subtracted.")
    screen = parser.add_mutually_exclusive_group()
    screen.add_argument("--screen-page", type=int, nargs=4, metavar=("LEFT", "TOP", "WIDTH", "HEIGHT"),
                        help="Weak repeating bands on a uniform screen document. Use oriented pixel coordinates.")
    screen.add_argument("--screen-moire", action="store_true",
                        help="Locally varying colored moire on screen interfaces (opaque PNG or JPEG).")
    args = parser.parse_args()
    torch.set_num_threads(4)
    restore_photo(args.noisy, args.out, periodic=not args.no_periodic, keep_tone=args.keep_tone,
                  screen_region=args.screen_page, screen_moire=args.screen_moire)
    print(args.out / "restored_srgb.png")
