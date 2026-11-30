"""Train parameter-matched SpectralResUNet (57,227 params) on the locked factorial JPEG cache.

Provides a stronger multi-scale + 2D-FFT pure-CNN baseline (B_unet) and paired DSP+CNN arm (D_unet)
at the exact parameter budget of CourseCNN (57,539 params), using 3 paired seeds (511, 733, 947).
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import json
from pathlib import Path
import time
import numpy as np
import torch

from benchmark_refined import digest, resize
from factorial_train import OUT as FACTORIAL_OUT, ROOT, SEEDS, infer
from jpeg_restoration import tensor_features
from spectral_unet import SpectralResUNet, count_parameters
from train_jpeg_course import write_json
from utils.metrics import calculate_psnr

OUT = ROOT / "results/paper_extension/unet_jpeg"
ARMS = ("B", "D")
CFG = dict(in_channels=4, base=14, mid=16, bot=22)  # 57,227 params (vs CourseCNN 57,539)
STEPS = 1200
PATCH = 64
BATCH = 8


def load_cache(indices, draws):
    cases = []
    for i in indices:
        target = resize(ROOT / f"data/test_clean/{i:04}.png")
        for j in range(draws):
            with np.load(FACTORIAL_OUT / f"training_cache/{i:02}_{j}.npz") as data:
                cases.append((target, {k: data[k] for k in ARMS}))
    return cases


def crop_batch(cases, seed, step):
    rng = np.random.default_rng(np.random.SeedSequence([9901, seed, step]))
    tensors = {k: [] for k in (*ARMS, "target")}
    for _ in range(BATCH):
        target, inputs = cases[rng.integers(len(cases))]
        h, w = target.shape[:2]
        y = int(rng.integers(h - PATCH + 1))
        x = int(rng.integers(w - PATCH + 1))
        n = int(rng.integers(4))
        flip = bool(rng.random() < 0.5)
        for k, image in {**inputs, "target": target}.items():
            patch = np.rot90(image[y : y + PATCH, x : x + PATCH], n)
            patch = patch[:, ::-1] if flip else patch
            tensors[k].append(np.ascontiguousarray(patch.transpose(2, 0, 1)))
    return {k: torch.from_numpy(np.stack(items)) for k, items in tensors.items()}


def load_unet_arm(arm: str, seed: int) -> SpectralResUNet:
    model = SpectralResUNet(**CFG)
    ckpt = torch.load(OUT / f"{arm}_unet_{seed}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"])
    return model.eval().requires_grad_(False)


def train_seed(seed: int, train_set, val_set):
    done = OUT / f"seed_{seed}.json"
    if done.exists():
        rec = json.loads(done.read_text(encoding="utf-8"))
        if all(digest(OUT / f"{k}_unet_{seed}.pt") == rec["weights"][k] for k in ARMS):
            print(f"Seed {seed} already trained and verified.", flush=True)
            return rec
    torch.manual_seed(seed)
    base_init = SpectralResUNet(**CFG).state_dict()
    models = {}
    for k in ARMS:
        m = SpectralResUNet(**CFG)
        m.load_state_dict({n: v.clone() for n, v in base_init.items()})
        models[k] = m
    optims = {k: torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-4) for k, m in models.items()}
    best = dict.fromkeys(ARMS, -100.0)
    history = []
    start = time.perf_counter()

    for step in range(1, STEPS + 1):
        batch = crop_batch(train_set, seed, step)
        lr = float(1e-4 + 1.4e-3 * (1.0 + np.cos(np.pi * step / STEPS)) / 2.0)
        for k, model in models.items():
            opt = optims[k]
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss = (model(batch[k]) - batch["target"]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss at step {step} arm {k}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if step % 200 == 0:
            scores = {}
            for k, model in models.items():
                model.eval()
                scores[k] = float(
                    np.mean([calculate_psnr(infer(model, tensor_features(inputs[k])), target) for target, inputs in val_set])
                )
                model.train()
                if scores[k] > best[k]:
                    best[k] = scores[k]
                    dest = OUT / f"{k}_unet_{seed}.pt"
                    tmp = dest.with_suffix(".tmp")
                    torch.save(dict(model=model.state_dict(), cfg=CFG, step=step, val_psnr=best[k]), tmp)
                    tmp.replace(dest)
            history.append(dict(step=step, validation=scores))
            print(f"seed={seed} step={step:4d} val={ {k: round(v, 2) for k, v in scores.items()} }", flush=True)

    rec = dict(
        seed=seed,
        steps=STEPS,
        patch=PATCH,
        batch=BATCH,
        cfg=CFG,
        parameters=count_parameters(models["B"]),
        best_val=best,
        history=history,
        seconds=time.perf_counter() - start,
        weights={k: digest(OUT / f"{k}_unet_{seed}.pt") for k in ARMS},
    )
    write_json(done, rec)
    return rec


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    train_set = load_cache(range(30), 3)
    val_set = load_cache(range(30, 40), 2)
    records = {}
    for seed in SEEDS:
        records[str(seed)] = train_seed(seed, train_set, val_set)
    manifest = dict(
        architecture="SpectralResUNet-Matched",
        cfg=CFG,
        parameters=records[str(SEEDS[0])]["parameters"],
        course_cnn_parameters=57539,
        seeds=list(SEEDS),
        steps=STEPS,
        patch=PATCH,
        batch=BATCH,
        training_cache_source="results/factorial/training_cache (scenes 0..29 train, 30..39 val)",
        code_sha256={
            "spectral_unet.py": digest(ROOT / "spectral_unet.py"),
            "train_spectral_unet_jpeg.py": digest(Path(__file__)),
        },
        weights={f"{k}_unet_{s}.pt": records[str(s)]["weights"][k] for s in SEEDS for k in ARMS},
    )
    write_json(OUT / "frozen_weights.json", manifest)
    print("Completed SpectralResUNet-Matched JPEG training:", OUT / "frozen_weights.json", flush=True)


if __name__ == "__main__":
    main()
