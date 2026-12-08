"""Generate four reproducible degradations on ten fixed natural photographs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfileobj
from statistics import fmean
import tarfile
from tempfile import TemporaryDirectory, TemporaryFile

from PIL import Image
import cv2
import numpy as np
import requests
import torch

from fetch_paired_moire import digest, write_json
from paper_v3.src.structured_rank2 import estimate_structured_rank2
from real_sensor_artifacts import remove_rolling_shutter_banding
from restore_rank2 import infer, input_array, load_verified_backbone, tensor_features
from run_paper_supplements import synthetic_flicker


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/my_stripe_collection/synthetic"
SOURCES = ROOT / "paper_v3/results/stripe_gallery/synthetic_sources.json"
KINDS = ("regular", "flicker", "moire", "gaussian")


def extract_photos(handle, spec, missing):
    checksum = sha256()
    for block in iter(lambda: handle.read(1 << 20), b""):
        checksum.update(block)
    formats = {spec["archive_sha256"]: "r|gz", spec["archive_tar_sha256"]: "r|"}
    if checksum.hexdigest() not in formats:
        raise ValueError("Unexpected BSDS500 archive SHA-256. Omit --bsds-archive to download the official file.")
    handle.seek(0)
    members = {f'{spec["member_folder"]}/{p.name}': p for p in missing}
    with tarfile.open(fileobj=handle, mode=formats[checksum.hexdigest()]) as bundle:
        for member in bundle:
            if member.name not in members or not member.isfile():
                continue
            path = members.pop(member.name)
            with bundle.extractfile(member) as source:
                payload = source.read()
            if sha256(payload).hexdigest() != spec["files"][path.name]:
                raise ValueError(f"Unexpected photo SHA-256: {path.name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as folder:
                tmp = Path(folder) / path.name
                tmp.write_bytes(payload)
                tmp.replace(path)
            if not members:
                return
    raise FileNotFoundError(", ".join(members))


def base_sources(archive):
    spec = json.loads(SOURCES.read_bytes())
    folder = ROOT / "data/exp9_bsds/test"
    paths = [folder / name for name in spec["files"]]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        if archive is None:
            print("Downloading the official BSDS500 archive (about 68 MiB)...", flush=True)
            with TemporaryFile() as handle:
                with requests.get(spec["archive_url"], stream=True, timeout=(10, 60)) as response:
                    response.raise_for_status()
                    # Berkeley labels the .tgz with Content-Encoding: gzip.
                    copyfileobj(response.raw, handle, length=1 << 20)
                handle.seek(0)
                extract_photos(handle, spec, missing)
        else:
            with archive.open("rb") as handle:
                extract_photos(handle, spec, missing)
    for p in paths:
        if digest(p) != spec["files"][p.name]:
            raise ValueError(f"Unexpected photo SHA-256: {p}")
    return paths


def observed(clean, kind, index):
    seed = 20261205 + 100 * KINDS.index(kind) + index
    rng = np.random.default_rng(seed)
    y, x = (np.mgrid[:256, :256] - 127.5) / 256
    detail = dict(seed=seed)
    if kind == "flicker":
        axis = "horizontal" if index%2==0 else "vertical"
        strength = 0.75 + 0.07*index
        degraded, f0 = synthetic_flicker(clean, seed, axis, gain_scale=strength)
        detail.update(axis=axis, cycles=f0, strength_scale=strength,
                      effective_seed=20261126+5000+2*seed+int(axis=="vertical"))
    elif kind == "gaussian":
        sigma = float(rng.uniform(10, 28))
        noise = rng.normal(size=clean.shape).astype(np.float32)
        # The second half uses anisotropic correlation to form stochastic streaks.
        blur = (0.45, float(rng.uniform(2.2, 4.8))) if index >= 5 else None
        if blur is not None:
            noise = cv2.GaussianBlur(noise, (0, 0), sigmaX=blur[0], sigmaY=blur[1])
            noise /= max(1e-6,float(noise.std()))
        degraded = clean+noise*(sigma/255)
        detail.update(noise_sigma_8bit=sigma, correlation_sigma_xy=blur)
    else:
        angle = float(rng.uniform(0.30, 1.05))
        freq = float(rng.uniform(13, 22))
        phase = float(rng.uniform(0, 2*np.pi))
        first = (x*np.cos(angle)+y*np.sin(angle))*freq
        if kind=="moire":
            first += float(rng.uniform(6,13))*(x**3-y**3)+float(rng.uniform(1,5))*x*y
        t = 2*np.pi*first + phase
        strength = float(rng.uniform(.85,1.18))
        wave = np.cos(t)[...,None]*[29,-18,-11] + np.sin(t)[...,None]*[-5,24,-19]
        if kind=="moire":
            secondary = float(rng.uniform(7,11))
            t2 = 2*np.pi*secondary*(y*np.cos(angle)-x*np.sin(angle)+.7*x*y)+phase/2
            wave = .78*wave*(.85+.27*np.cos(2*np.pi*y[...,None])) + np.cos(t2)[...,None]*[11,-6,-5]
            detail["secondary_cycles"]=secondary
        degraded = clean+strength*wave/255+rng.normal(0,3/255,size=clean.shape)
        detail.update(angle_radians=angle, cycles=freq, phase=phase, strength_scale=strength)
    return pixels(degraded), detail


def pixels(rgb):
    return np.rint(255*np.clip(rgb,0,1)).astype(np.uint8)


def psnr(image, clean):
    mse = np.mean((image.astype(np.float32)-clean)**2, dtype=np.float64)
    return float(10*np.log10(255**2/max(float(mse),1e-9)))


def photo(path):
    expected = json.loads(SOURCES.read_bytes())["crop_rgb_sha256"][path.name]
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8),
                         cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is not None:
        h, w = image.shape[:2]
        x, y = (w-256)//2, (h-256)//2
        crop = cv2.cvtColor(image[y:y+256, x:x+256], cv2.COLOR_BGR2RGB)
        if sha256(crop.tobytes()).hexdigest() == expected:
            return crop
    with Image.open(path) as im:
        x, y = ((n-256)//2 for n in im.size)
        crop = np.array(im.convert("RGB").crop((x, y, x+256, y+256)))
    if sha256(crop.tobytes()).hexdigest() != expected:
        raise ValueError(f"JPEG decoders did not reproduce the registered RGB crop: {path}")
    return crop


def process(kind, paths, model, device):
    rows = []
    for index, path in enumerate(paths):
        ref = photo(path)
        before, detail = observed(ref.astype(np.float32)/255, kind, index)
        src = before.astype(np.float32)/255
        if kind=="flicker":
            restored, info = remove_rolling_shutter_banding(src, axis="auto")
            diagnostic = info
            images = dict(input=before, output=pixels(restored), reference=ref)
        else:
            filtered, peaks, info = estimate_structured_rank2(src, device=device)
            baseline = infer(model,tensor_features(input_array(src)))
            restored = infer(model,tensor_features(input_array(filtered))) if len(peaks) else baseline
            diagnostic = dict(components=len(peaks), branch=info["branch"])
            images = dict(input=before, cnn=pixels(baseline), output=pixels(restored), reference=ref)
        folder = OUT/"cases"/kind/path.stem
        folder.mkdir(parents=True, exist_ok=True)
        for label, image in images.items():
            Image.fromarray(image).save(folder/f"{label}.png")
        scores = {k:psnr(im,ref) for k,im in images.items() if k!="reference"}
        rows.append(dict(case=path.stem, kind=kind, parameters=detail, diagnostic=diagnostic,
                         psnr=scores, gain=scores["output"]-scores["input"]))
    print(kind, len(rows), "mean gain", fmean(r["gain"] for r in rows), flush=True)
    return rows


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bsds-archive", type=Path, help="Official BSDS500 archive for missing photos")
    args = parser.parse_args()
    output=OUT/"results.json"
    if output.exists():
        from paper_v3.experiments.stripe_gallery_render import verify_synthetic
        verify_synthetic()
        print("Verified existing 40 synthetic cases.")
        raise SystemExit(0)
    paths=base_sources(args.bsds_archive)
    write_json(OUT/"protocol.json",dict(cases=list(KINDS), selection="Ten BSDS Test sources by fixed SHA-256 rank",
        provenance="Synthetic degradations on ten previously archived Exp9 source photos, 256px center. "
                   "Seeds vary by scene and degradation. Equal spacing and moire-like waves are digital models.",
        code_sha256=digest(Path(__file__)), files={p.relative_to(ROOT).as_posix():digest(p) for p in paths}))
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    device="cuda" if torch.cuda.is_available() else "cpu"
    model, name, weight=load_verified_backbone("course",511)
    with torch.inference_mode():
        groups={k:process(k,paths,model,device) for k in KINDS}
    write_json(output,dict(device=device, weight=name, weight_sha256=weight,
                          protocol_sha256=digest(OUT/"protocol.json"), groups=groups))
