"""New natural-photo identities, plus low-contrast stripes and intentional rank-two prints."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import tarfile

from paper_v3.experiments import exp8_cycle_confirmation as old
from paper_v3.src.setup_workspace import compute_dhash
from PIL import Image
import numpy as np
from scipy.ndimage import gaussian_filter


OUT = old.V3_RESULTS / "exp9"
DATA = old.ROOT / "data/exp9_bsds"
ARCHIVE_SHA = "97e49d31764f3912f0c4122707d53062ac9e783ba0f095e447a4d53c1a41af8e"
URL = "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz"
SEED = 824064


def select_sources(archive):
    if old.digest(archive) != ARCHIVE_SHA:
        raise ValueError("Unexpected BSDS500 archive checksum")
    paths = set()
    for items in old.load_json(old.V3_RESULTS / "dataset_manifest.json")["splits"].values():
        paths.update(old.ROOT / (r.get("abs_path") or r["rel_path"]) for r in items)
    for name in ("external_benchmarks", "external_v2", "final_kodak", "test_clean"):
        paths.update((old.ROOT / "data" / name).rglob("*.png"))
    paths.update(old.ROOT.glob("*.png"))
    paths.update(Path("D:/hymenoptera_data").rglob("*.jpg"))
    paths.update(Path("D:/MATLAB/toolbox") / r["path"] for r in old.load_json(old.OUT / "protocol.json")["sources"]
                 if r["domain"] == "toolbox")
    known, prints = set(), set()
    for path in paths:
        hashed = old.digest(path)
        if hashed in known:
            continue
        known.add(hashed)
        with Image.open(path) as im:
            for rotated in (im, im.transpose(Image.Transpose.FLIP_LEFT_RIGHT), im.transpose(Image.Transpose.ROTATE_90),
                            im.transpose(Image.Transpose.ROTATE_180), im.transpose(Image.Transpose.ROTATE_270)):
                prints.add(int(compute_dhash(rotated), 16))
    historical = len(known)
    sources = []
    with tarfile.open(archive, "r:gz") as tar:
        entries = [m for m in tar if m.isfile() and m.name.startswith("BSR/BSDS500/data/images/")
                   and m.name.endswith(".jpg")]
        for domain in ("train", "test"):
            eligible = sorted((m for m in entries if m.name.split("/")[-2] == domain),
                              key=lambda m: sha256(("exp9/" + m.name).encode()).digest())
            selected = []
            for entry in eligible:
                with tar.extractfile(entry) as f:
                    payload = f.read()
                hashed = sha256(payload).hexdigest()
                with Image.open(BytesIO(payload)) as im:
                    variants = (im, im.transpose(Image.Transpose.FLIP_LEFT_RIGHT), im.transpose(Image.Transpose.ROTATE_90),
                                im.transpose(Image.Transpose.ROTATE_180), im.transpose(Image.Transpose.ROTATE_270))
                    hashes = [int(compute_dhash(view), 16) for view in variants]
                nearest = min((hashes[0]^v).bit_count() for v in prints)
                if hashed in known or nearest <= 6:
                    continue
                name = Path(entry.name).name
                if not name[:-4].isdigit():
                    raise ValueError("Unexpected BSDS filename")
                relative = f"{domain}/{name}"
                dest = DATA / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.is_file() and old.digest(dest) != hashed:
                    raise ValueError(f"Different existing photo: {dest}")
                if not dest.exists():
                    dest.write_bytes(payload)
                selected.append({"domain": domain, "path": relative, "sha256": hashed, "dhash": f"{hashes[0]:016x}",
                                 "nearest_at_selection": nearest})
                prints.update(hashes)
                known.add(hashed)
                if len(selected) == 24:
                    break
            if len(selected) != 24:
                raise ValueError(f"Only {len(selected)} fresh BSDS {domain} identities")
            sources.extend(selected)
    # Match draws to file order independently of the archive split and mask geometry.
    sources.sort(key=lambda r: sha256(("exp9/draw/" + r["path"]).encode()).digest())
    return sources, historical


def extra_cases(clean, index):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 19, index]))
    y, x = np.mgrid[:256, :256]/256 - 0.5
    direction = rng.uniform(0, 2*np.pi)
    u = x*np.cos(direction) - y*np.sin(direction)
    phase = 2*np.pi*(rng.uniform(14, 26)*u + rng.uniform(-4, 4)*u**3 + rng.uniform(-2, 2)*x*y)
    offsets = rng.uniform(0, 2*np.pi) + np.arange(3)*2*np.pi/3
    paint = (rng.uniform(0.09, 0.15)*np.cos(phase[..., None] + offsets)).astype(np.float32)
    shade = 1 + rng.uniform(-0.2, 0.2)*y + rng.uniform(-0.2, 0.2)*x
    wall = np.clip(shade[..., None]*rng.uniform(0.32, 0.68, 3) + paint, 0, 1).astype(np.float32)
    mask = (x, -x, y, -y)[index % 4] < rng.uniform(-0.05, 0.25)
    envelope = gaussian_filter(mask.astype(np.float32), 2.0)[..., None]
    panel = clean*(1-envelope) + wall*envelope
    flat = (0.5 + 0.4*(clean - 0.5)).astype(np.float32)
    noise, cubic = old.exp.stimuli(clean.shape, SEED + index, 0)
    sigma, quality = int(rng.choice([12, 18, 25])), int(rng.choice([70, 80, 90]))
    for name,target,signal in (("rank2_print", wall, np.zeros_like(paint)),
                               ("rank2_panel", panel, np.zeros_like(paint)),
                               ("flat_CF", flat, cubic["CF"][0]), ("flat_CV", flat, cubic["CV"][0])):
        obs, _ = old.exp.encode(old.exp.compose(target, noise, signal, sigma, True), quality, 2)
        yield name, target, obs, mask, None


def cases(clean, index):
    for c in old.rank.cases(clean, SEED + index):
        yield *c, None
    yield from old.companion_cases(clean, SEED + index)
    yield "unmodified", clean, clean, None, None
    yield from extra_cases(clean, index)
