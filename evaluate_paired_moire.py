"""Evaluate frozen screen restoration on paired, preselected public samples."""
import argparse
import importlib.metadata
import json
import os
import platform
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import cv2
import numpy as np
from PIL import Image
import torch
from threadpoolctl import threadpool_limits

from factorial_infer import load_arm, restore
from fetch_paired_moire import DATA, PROTOCOL, ROOT, digest, pin, write_json
from restore_photo import read_photo, render_srgb
from review_screen_photo import previous_photo
from review_ui_moire import pixels, reference_scores, stage_images


OUT = ROOT / "results/paired_moire"
METHODS = ("input", "chroma_blur", "cnn", "dsp", "screen", "standalone", "previous_global")
FILES = (
    "evaluate_paired_moire.py", "review_ui_moire.py", "review_screen_photo.py", "screen_moire.py",
    "screen_banding.py", "restore_photo.py", "restore_image.py", "optimized_tiling.py",
    "factorial_infer.py", "factorial_train.py", "restoration.py", "tiny_cnn.py",
    "jpeg_restoration.py", "cubic_spectral.py", "joint_spectral.py", "robust_spectral.py",
    "benchmark_refined.py", "utils/metrics.py", "results/factorial/frozen_weights.json",
    "results/factorial/B_511.pt", "results/factorial/D_511.pt",
)


def lock_evaluation():
    files = {name:digest(ROOT/name) for name in FILES}
    original = json.loads((ROOT/"results/photo_cases/ui_moire/protocol.json").read_bytes())
    frozen = json.loads((ROOT/"results/factorial/frozen_weights.json").read_bytes())["weights"]
    for name, hashed in original["algorithm"].items():
        if files[name] != hashed:
            raise ValueError(f"Original screen implementation changed: {name}")
    for name in ("B_511.pt", "D_511.pt"):
        if files["results/factorial/"+name] != frozen[name]:
            raise ValueError(f"Frozen network changed: {name}")
    lock = OUT/"evaluation_lock.json"
    packages = ("numpy", "scipy", "Pillow", "torch", "scikit-image", "threadpoolctl")
    versions = {k:importlib.metadata.version(k) for k in packages}
    versions.update(python=platform.python_version(), opencv=cv2.__version__)
    pin(lock, dict(files=files, protocol_sha256=digest(PROTOCOL), versions=versions))
    return digest(lock)


def read_pair(pair):
    images = {}
    for role in ("moire", "gt"):
        info = pair[role]
        path = ROOT/info["path"]
        if digest(path) != info["sha256"]:
            raise ValueError(f"Input file changed: {path}")
        image, profile, _ = read_photo(path, allow_png=True)
        if list(image.size) != info["dimensions"]:
            raise ValueError(f"Image dimensions changed: {path}")
        images[role] = (image, profile)
    observed, profile = images["moire"]
    reference, target_profile = images["gt"]
    if observed.size != reference.size:
        raise ValueError("Unequal paired dimensions")
    w, h = observed.size
    width, height = min(w, 1024), min(h, 1024)
    left, top = (w-width)//2, (h-height)//2
    box = (left, top, left+width, top+height)
    frame = np.asarray(observed.crop(box), np.float32)/255
    truth = np.asarray(render_srgb(reference.crop(box), target_profile), np.float32)/255
    return frame, profile, truth, box


def measure(pair, model, output):
    frame, profile, truth, box = read_pair(pair)
    variants, record = stage_images(frame)
    variants["standalone"] = pixels(restore(frame, "B", model)[0])
    variants["previous_global"], global_record = previous_photo(frame)
    estimates = {}
    for method in METHODS:
        srgb = render_srgb(Image.fromarray(variants[method]), profile)
        rgb = np.asarray(srgb)
        estimates[method] = reference_scores(rgb, truth)
        if method == "screen":
            srgb.save(output, format="PNG")
    if any(v["psnr"] is None for v in estimates.values()):
        raise ValueError("An exact reconstruction needs explicit infinite-PSNR handling")
    return dict(crop=list(box), input_sha256=pair["moire"]["sha256"], reference_sha256=pair["gt"]["sha256"],
                restored_sha256=digest(output), scores=estimates, screen_record=record,
                previous_global_peaks=len(global_record["peaks"]))


def run(domain):
    signature = lock_evaluation()
    folder = DATA/domain
    manifest = json.loads((folder/"manifest.json").read_bytes())
    selection = json.loads((folder/"selection.json").read_bytes())
    keys = selection["ids"]
    if (manifest["dataset"] != domain or selection["protocol_sha256"] != digest(PROTOCOL)
            or manifest["selection_sha256"] != digest(folder/"selection.json")
            or list(manifest["pairs"]) != keys or len(set(keys)) != len(keys)):
        raise ValueError("Manifest and pinned selection differ")
    if domain == "uhdm":
        old = json.loads((ROOT/"data/uhdm_screen_test/sources.json").read_bytes())
        seen = {record["sha256"] for record in old["files"].values()}
        selected = [entry["sha256"] for pair in manifest["pairs"].values() for entry in pair.values()]
        if seen.intersection(selected) or len(selected) != len(set(selected)):
            raise ValueError("A UHDM file is repeated or was seen in the earlier three cases")
    experiment = dict(lock_sha256=signature, manifest_sha256=digest(folder/"manifest.json"), dataset=domain)
    dest = OUT/domain
    dest.mkdir(parents=True, exist_ok=True)
    model = load_arm("B", 511)
    for i, key in enumerate(keys, 1):
        case = dest/key
        case.mkdir(exist_ok=True)
        path, output = case/"scores.json", case/"screen_srgb.png"
        if path.exists():
            row = json.loads(path.read_bytes())
            if row["run"] != experiment or row["restored_sha256"] != digest(output):
                raise ValueError(f"Previous result differs at {key}")
            continue
        scores = measure(manifest["pairs"][key], model, output)
        write_json(path, dict(run=experiment, id=key, **scores))
        print(f"{domain} scored {i}/{len(keys)} ({key})", flush=True)
    print(f"{domain} complete: {len(keys)} paired cases.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.dataset)
