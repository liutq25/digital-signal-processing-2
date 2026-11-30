"""Refine residual chromatic moiré on a manually identified single-color UI panel."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import cv2
import numpy as np
from PIL import Image

from restore_photo import SRGB_BYTES, read_photo, render_srgb
from screen_banding import trend
from screen_moire import OPPONENT, TO_RGB, suppress_ui_moire
from train_jpeg_course import write_json


def illumination(planes):
    """Robust polynomial trend plus very slow shading, ignoring outlying foreground cells."""
    h, w = planes.shape[:2]
    step = max(4, int(np.ceil(max(h, w)/180)))
    nx, ny = int(np.ceil(w/step)), int(np.ceil(h/step))
    samples = cv2.resize(planes, (nx, ny), interpolation=cv2.INTER_AREA)
    y, x = np.mgrid[:ny, :nx]
    design = trend(np.column_stack(((x.ravel()+.5)/nx-.5, (y.ravel()+.5)/ny-.5)))
    values = samples.reshape(-1, 3)
    predicted = np.median(values, axis=0)
    for _ in range(4):
        distance = np.max(np.abs(values-predicted), axis=1)
        weight = 1/(1+(distance/23.)**4)
        root = np.sqrt(weight[:, None])
        coeff = np.linalg.lstsq(design*root, values*root, rcond=None)[0]
        predicted = design @ coeff
    distance = np.max(np.abs(values-predicted), axis=1)
    valid = distance < 33
    coverage = float(valid.mean())
    if coverage < .72:
        return None, coverage
    weight = (np.clip((39-distance)/13, 0, 1)**2).reshape(ny, nx).astype(np.float32)
    residual = (values-predicted).reshape(ny, nx, 3).astype(np.float32)
    sx, sy = max(1.5, .105*min(w, h)*nx/w), max(1.5, .105*min(w, h)*ny/h)
    mass = cv2.GaussianBlur(weight, (0, 0), sigmaX=sx, sigmaY=sy)
    slow = cv2.GaussianBlur(residual*weight[:, :, None], (0, 0), sigmaX=sx, sigmaY=sy)
    centers = predicted.reshape(ny, nx, 3).astype(np.float32)+slow/np.maximum(mass, .05)[:, :, None]
    return cv2.resize(centers, (w, h), interpolation=cv2.INTER_LINEAR), coverage


def refine_panel(source, base, region):
    """The operator asserts the predominant panel color is uniform. Preserve base luminance."""
    x, y, w, h = region
    if base.shape != source.shape or x < 0 or y < 0 or min(w, h) < 64 or x+w > base.shape[1] or y+h > base.shape[0]:
        raise ValueError("Panel needs at least 64x64 pixels inside the oriented photo.")
    box = np.s_[y:y+h, x:x+w]
    factor = min(1., 960/max(h, w))
    if round(min(h, w)*factor) < 64:
        factor = min(1., 64/min(h, w))
    probe = cv2.resize(source[box], (max(64, round(w*factor)), max(64, round(h*factor))), interpolation=cv2.INTER_AREA)
    _, _, evidence = suppress_ui_moire(probe.astype(np.float32)/255)
    info = dict(region=list(region), accepted=False, probe_size=list(probe.shape[:2][::-1]),
                probe_accepted=evidence["accepted"])
    if not evidence["accepted"]:
        return base, dict(info, reason="no local chromatic repetition in selected panel")
    current = base[box].astype(np.float32)
    planes = cv2.transform(current, OPPONENT)
    background, coverage = illumination(planes)
    info["background_cell_fraction"] = coverage
    if background is None:
        return base, dict(info, reason="single-color background model has insufficient support")
    residual = planes-background
    # Exclude dark ink, strongly colored objects and their neighborhood from signal estimation.
    smooth = cv2.GaussianBlur(planes, (0, 0), 1.3)
    level = np.ascontiguousarray(smooth[:, :, 0])
    grad = cv2.magnitude(cv2.Sobel(level, cv2.CV_32F, 1, 0, scale=.125),
                         cv2.Sobel(level, cv2.CV_32F, 0, 1, scale=.125))
    foreign = ((np.abs(residual[:, :, 0]) > 37) | (np.abs(residual[:, :, 1:]).max(axis=2) > 55)
               | (grad > 7))
    dist = cv2.distanceTransform((~foreign).astype(np.uint8), cv2.DIST_L2, 3)
    support = np.clip((dist-1.9)/4, 0, 1)
    mass = cv2.GaussianBlur(support, (0, 0), 2.2)
    signal = cv2.GaussianBlur(residual[:, :, 1:]*support[:, :, None], (0, 0), 2.2)
    signal /= np.maximum(mass, .1)[:, :, None]
    # Remove the predictable low-frequency color residual, leaving a small dead zone.
    signal = np.sign(signal)*np.clip(np.abs(signal)-.75, 0, 35)
    delta = cv2.transform(signal, TO_RGB[:, 1:])  # zero encoded-luma change before quantization
    rim_x = np.minimum(np.arange(w), np.arange(w)[::-1])
    rim_y = np.minimum(np.arange(h), np.arange(h)[::-1])
    rim = np.minimum(rim_x[None, :], rim_y[:, None]).astype(np.float32)
    strength = .94*support*np.minimum(1, rim/16)
    # Scale the chroma correction as a vector to stay in gamut without clipping a single channel.
    for k in range(3):
        d = delta[:, :, k]
        room = np.where(d >= 0, current[:, :, k], 255-current[:, :, k])
        strength = np.minimum(strength, room/np.maximum(np.abs(d), 1.e-4))
    output = base.copy()
    output[box] = np.rint(current-strength[:, :, None]*delta).clip(0, 255).astype(np.uint8)
    return output, dict(info, accepted=True, reason="periodic color on the stated single-color panel",
                        mean_strength=float(strength.mean()))


def export_panel(path, base_folder, region, out):
    out_names = ("restored.png", "restored_srgb.png", "inference.json")
    if out.resolve() == base_folder.resolve() or any((out/n).resolve() == path.resolve() for n in out_names):
        raise ValueError("Choose a separate output folder for the panel refinement.")
    previous = json.loads((base_folder/"inference.json").read_bytes())
    source_hash = sha256(path.read_bytes()).hexdigest()
    if previous.get("source_sha256") != source_hash or "screen_moire" not in previous or not previous.get("periodic"):
        raise ValueError("The supplied base must be a --screen-moire result for this input.")
    image, profile, source = read_photo(path, allow_png=True)
    with Image.open(base_folder/"restored.png") as base_image:
        base_icc = base_image.info.get("icc_profile")
        if base_image.size != image.size or base_icc is None or sha256(base_icc).hexdigest() != previous.get("output_icc_sha256"):
            raise ValueError("Base dimensions or color profile differ from the inference record.")
        base = np.array(base_image.convert("RGB"))
    result, info = refine_panel(np.asarray(image), base, region)
    out.mkdir(parents=True, exist_ok=True)
    native = Image.fromarray(result)
    native.save(out/out_names[0], icc_profile=profile)
    render_srgb(native, profile).save(out/out_names[1], icc_profile=SRGB_BYTES)
    write_json(out/out_names[2], dict(source=source, source_sha256=source_hash, base_raster_sha256=sha256(base.tobytes()).hexdigest(),
               weights_sha256=previous.get("weights_sha256"), panel=info))
    print(out/out_names[1], info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noisy", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True, help="Existing --screen-moire output folder for this input.")
    parser.add_argument("--panel", type=int, nargs=4, required=True, metavar=("LEFT", "TOP", "WIDTH", "HEIGHT"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    export_panel(args.noisy, args.base, args.panel, args.out)
