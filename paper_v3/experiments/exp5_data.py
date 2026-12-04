"""Matched native-texture and artifact cases. Images, injection and mask are evaluation data only."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from paper_v3.experiments import exp1_positive_cone_ablation as exp
from paper_v3.experiments.exp4_regional_amplitude import Case
from fetch_paired_moire import digest


ROOT = exp.REPO_ROOT
SEEDS = {"development": 17541, "validation": 32571, "confirmation": 89761}


def source_paths(split):
    if split == "development":
        rows = json.loads((ROOT / "data/external_v2/manifest.json").read_bytes())["scenes"]
    elif split == "validation":
        rows = json.loads((ROOT / "data/external_benchmarks/manifest.json").read_bytes())["splits"]["confirm"]
    elif split == "confirmation":
        kodak = sorted((ROOT / "data/final_kodak").glob("kodim*.png"))
        cbsd = [ROOT / f"data/test_clean/{i:04}.png" for i in range(40, 68)]
        if len(kodak) != 19:
            raise ValueError("Expected 19 Kodak scenes")
        return [p.relative_to(ROOT).as_posix() for p in cbsd + kodak]
    else:
        raise ValueError(split)
    return [r["path"] for r in rows]


def identities(split):
    return {p: digest(ROOT / p) for p in source_paths(split)}


def varied_wave(shape, index, seed, rng):
    wave = exp.opponent_wave(shape, index, seed)
    # Allow luminance leakage and phase warps outside the cubic model.
    channel = np.argmax(wave.reshape(-1, 3).std(axis=0))
    wave = wave + rng.uniform(-0.45, 0.45) * wave[:, :, channel:channel + 1]
    h, w = shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    if index % 2:
        offset = rng.uniform(0.5, 2.2) * np.sin(2*np.pi*(x/w + 0.4*y/h) + rng.uniform(0, 2*np.pi))
        wave = cv2.remap(wave.astype(np.float32), x, (y + offset).astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return wave.astype(np.float32)


def matched_cases(split, paths=None):
    seed = SEEDS[split]
    for i, path in enumerate(source_paths(split) if paths is None else paths):
        clean = exp.center_crop_256(ROOT / path, 256)
        rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
        size = (128, 160, 192)[i % 3]
        y, x = (int(v) for v in rng.integers(0, 257 - size, size=2))
        mask = np.zeros((256, 256), dtype=np.float32)
        mask[y:y+size, x:x+size] = 1
        mask = gaussian_filter(mask, 2.0)[:, :, None]
        pattern = varied_wave(clean.shape, i, seed + 1000, rng)
        injected = varied_wave(clean.shape, i + 1, seed + 2000, rng)
        if i % 2:
            pattern, injected = injected, pattern
        yy, xx = np.mgrid[:256, :256] / 255 - 0.5
        shade = 1 + rng.uniform(-0.16, 0.16) * yy + rng.uniform(-0.16, 0.16) * xx
        surface = (shade[:, :, None] * rng.uniform(0.29, 0.69, size=3) + pattern).clip(0, 1).astype(np.float32)
        pasted = clean * (1 - mask) + surface * mask
        noise = rng.normal(size=clean.shape).astype(np.float32)
        sigma, quality = int(rng.choice([12, 18, 25])), int(rng.choice([70, 80, 90]))
        zero = np.zeros_like(clean)
        conditions = (
            ("plain", clean, zero, False), ("full_texture", surface, zero, True),
            ("embedded_texture", pasted, zero, True), ("global", clean, injected, False),
            ("mixed", pasted, injected, True), ("local", clean, mask * pattern, False),
        )
        for group, target, signal, contains_wall in conditions:
            noisy, _ = exp.encode(exp.compose(target, noise, signal, sigma, True), quality, 2)
            yield Case(group, Path(path).stem, target, noisy, (y, x, size), injected=signal,
                       contains_wall=contains_wall)
