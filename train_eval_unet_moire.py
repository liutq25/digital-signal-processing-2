"""Train and evaluate SpectralResUNet-Moire on the exact 84/28/36 UHDM split + UI & classroom controls.

Tests whether upgrading from flat 17x17 CourseCNN (57.5k params, 64x64 crops, MSE loss) to a
compact 3-scale 2D-FFT SpectralResUNet (~149k params, 22x smaller than ESDNet) with 128x128 crops
and L1 + Sobel edge-preserving loss improves real UHDM moire removal and classroom text fidelity,
while directly re-evaluating whether local FFT preprocessing helps or stays neutral on real moire.
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import json
import math
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image
import torch

from compare_esdnet_captures import measure as measure_capture
from evaluate_moire_ablation import OLD_PHOTOS, inputs as screen_inputs, pixel_hash, scores as domain_scores
from fetch_paired_moire import digest, write_json
from fit_moire_strength import OUT as STRENGTH_OUT, SEEDS, read as read_json
from optimized_tiling import _axis_cores
from prepare_moire_ablation import DATA as ABLATION_DATA, center_box
from prepare_moire_strength import ROOT, fresh_test
from report_moire_ablation import boot
from review_ui_moire import CASES, gradients, pixels
from spectral_unet import SpectralResUNet, count_parameters, sobel_edge_loss
from train_moire_ablation import CACHE as CROP_CACHE, INPUTS, native_srgb, observed_features, psnr8, read_real

OUT = ROOT / "results/paper_extension/unet_moire"
WEIGHTS = OUT / "weights"
CFG = dict(in_channels=4, base=20, mid=28, bot=36)  # ~149k params (22x smaller than ESDNet 3.26M)
ARMS = ("real_raw", "real_fft")
STEPS = 600
PATCH = 128
BATCH = 6
EDGE_WEIGHT = 0.25


def load_training_crops():
    splits = read_json(ABLATION_DATA / "uhdm.json")["splits"]["train"]
    cases = []
    for key in splits:
        path = CROP_CACHE / (key.replace("/", "-") + ".npz")
        with np.load(path) as z:
            levels = z["levels"]
            cases.append(
                dict(
                    id=key,
                    target=z["target"],
                    real_raw=(z["real_raw"], float(levels[INPUTS.index("real_raw")])),
                    real_fft=(z["real_fft"], float(levels[INPUTS.index("real_fft")])),
                )
            )
    if len(cases) != 84:
        raise ValueError(f"Expected 84 UHDM training crops, found {len(cases)}")
    return cases


def sample_batch(cases, seed: int, step: int):
    rng = np.random.default_rng(np.random.SeedSequence([20261125, 404, seed, step]))
    batches = {arm: [] for arm in ARMS}
    targets = []
    for _ in range(BATCH):
        case = cases[int(rng.integers(len(cases)))]
        h, w = case["target"].shape[:2]
        y = int(rng.integers(h - PATCH + 1))
        x = int(rng.integers(w - PATCH + 1))
        rot = int(rng.integers(4))
        flip = bool(rng.random() < 0.5)

        def transform(arr):
            p = np.rot90(arr[y : y + PATCH, x : x + PATCH], rot)
            if flip:
                p = p[:, ::-1]
            return np.ascontiguousarray(p.transpose(2, 0, 1), dtype=np.float32) / 255.0

        targets.append(transform(case["target"]))
        for arm in ARMS:
            img, level = case[arm]
            rgb = transform(img)
            sig = np.full((1, PATCH, PATCH), level, dtype=np.float32)
            batches[arm].append(np.concatenate([rgb, sig], axis=0))
    return (
        {arm: torch.from_numpy(np.stack(batches[arm])) for arm in ARMS},
        torch.from_numpy(np.stack(targets)),
    )


@torch.inference_mode()
def predict_unet(model: SpectralResUNet, feat):
    image, level = feat
    h, w = image.shape[:2]
    if max(h, w) <= 1024:
        rgb = image.astype(np.float32) / 255.0
        inp = np.dstack((rgb, np.full((h, w), level, dtype=np.float32)))
        tensor = torch.from_numpy(np.ascontiguousarray(inp.transpose(2, 0, 1)))[None]
        out = model(tensor)[0].permute(1, 2, 0).numpy()
        return pixels(out)
    output = np.empty_like(image)
    for sy, ey, y0, y1 in _axis_cores(h, 512, 48):
        for sx, ex, x0, x1 in _axis_cores(w, 512, 48):
            rgb = image[y0:y1, x0:x1].astype(np.float32) / 255.0
            inp = np.dstack((rgb, np.full(rgb.shape[:2], level, dtype=np.float32)))
            tensor = torch.from_numpy(np.ascontiguousarray(inp.transpose(2, 0, 1)))[None]
            out = model(tensor)[0].permute(1, 2, 0).numpy()
            output[sy:ey, sx:ex] = pixels(out[sy - y0 : ey - y0, sx - x0 : ex - x0])
    return output


def train_seed(seed: int, cases):
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    done = WEIGHTS / f"seed_{seed}.json"
    if done.exists():
        rec = read_json(done)
        if all(digest(WEIGHTS / f"{arm}_{seed}.pt") == rec["weights"][arm] for arm in ARMS):
            print(f"Moire UNet seed {seed} already trained.", flush=True)
            return rec

    torch.manual_seed(seed)
    base_state = SpectralResUNet(**CFG).state_dict()
    nets = {}
    for arm in ARMS:
        m = SpectralResUNet(**CFG)
        m.load_state_dict({k: v.clone() for k, v in base_state.items()})
        nets[arm] = m
    opts = {arm: torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-4) for arm, m in nets.items()}
    trace = []
    sums = dict.fromkeys(ARMS, 0.0)
    t0 = time.perf_counter()

    for step in range(1, STEPS + 1):
        batch, target = sample_batch(cases, seed, step)
        lr = float(1e-4 + 1.4e-3 * (1.0 + math.cos(math.pi * (step - 1) / (STEPS - 1))) / 2.0)
        for arm, model in nets.items():
            opt = opts[arm]
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            pred = model(batch[arm])
            loss = (pred - target).abs().mean() + EDGE_WEIGHT * sobel_edge_loss(pred, target)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss at seed={seed} arm={arm} step={step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sums[arm] += float(loss.detach())
        if step % 150 == 0:
            avg = {k: round(sums[k] / 150.0, 5) for k in ARMS}
            trace.append(dict(step=step, mean_loss=avg))
            sums = dict.fromkeys(ARMS, 0.0)
            print(f"[UHDM UNet] seed={seed} step={step:3d}/{STEPS} loss={avg} ({time.perf_counter()-t0:.1f}s)", flush=True)

    for arm, model in nets.items():
        dest = WEIGHTS / f"{arm}_{seed}.pt"
        tmp = dest.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), cfg=CFG, seed=seed, arm=arm, steps=STEPS), tmp)
        tmp.replace(dest)

    rec = dict(
        seed=seed,
        steps=STEPS,
        patch=PATCH,
        batch=BATCH,
        edge_weight=EDGE_WEIGHT,
        cfg=CFG,
        parameters=count_parameters(nets["real_raw"]),
        seconds=time.perf_counter() - t0,
        trace=trace,
        weights={arm: digest(WEIGHTS / f"{arm}_{seed}.pt") for arm in ARMS},
    )
    write_json(done, rec)
    return rec


def load_models():
    models = {}
    for seed in SEEDS:
        for arm in ARMS:
            m = SpectralResUNet(**CFG)
            ckpt = torch.load(WEIGHTS / f"{arm}_{seed}.pt", map_location="cpu", weights_only=True)
            m.load_state_dict(ckpt["model"])
            models[arm, seed] = m.eval().requires_grad_(False)
    return models


def eval_validation(models):
    val_dir = OUT / "validation"
    val_dir.mkdir(parents=True, exist_ok=True)
    scenes = read_json(ABLATION_DATA / "uhdm.json")["splits"]["val"]
    rows = {}
    for i, (key, pair) in enumerate(scenes.items(), 1):
        p = val_dir / (key.replace("/", "-") + ".json")
        if p.exists():
            rows[key] = read_json(p)["scores"]
            continue
        image, gt, _ = read_real(pair)
        feats = observed_features(image)
        vals = {}
        for arm in ARMS:
            mode = arm.rsplit("_", 1)[1]
            vals[arm] = {str(s): psnr8(predict_unet(models[arm, s], feats[mode]), gt) for s in SEEDS}
        write_json(p, dict(id=key, scores=vals))
        rows[key] = vals
        if i % 7 == 0:
            print(f"[UHDM UNet Val] {i}/{len(scenes)}", flush=True)
    means = {arm: float(np.mean([row[arm][str(s)] for row in rows.values() for s in SEEDS])) for arm in ARMS}
    selected = sorted(ARMS, key=lambda k: (-means[k], k))[0]
    sel = dict(selected=selected, deployment_seed=511, validation_means=means)
    write_json(OUT / "selection.json", sel)
    print("[UHDM UNet Val] means:", means, "selected:", selected, flush=True)
    return sel


def eval_fresh_test(models):
    test_dir = OUT / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    pairs = fresh_test()["pairs"]
    old_summary = read_json(STRENGTH_OUT / "summary.json")["test"]
    rows = {}
    latencies = []

    for i, (key, pair) in enumerate(pairs.items(), 1):
        p = test_dir / f"{key}.json"
        if p.exists():
            rows[key] = read_json(p)
            continue
        image, gt, box = read_real(pair)
        feats = observed_features(image)
        gt_float = gt.astype(np.float32) / 255.0
        edge = gradients(gt) >= 12
        arm_scores = {}
        for arm in ARMS:
            mode = arm.rsplit("_", 1)[1]
            arm_scores[arm] = {}
            for s in SEEDS:
                t0 = time.perf_counter()
                pred = predict_unet(models[arm, s], feats[mode])
                latencies.append(time.perf_counter() - t0)
                arm_scores[arm][str(s)] = domain_scores(pred, gt, gt_float, edge, "real")
                if key in ("0317", "0237") and s == 511:
                    ex_dir = OUT / "examples" / key
                    ex_dir.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(pred).save(ex_dir / f"unet_{arm}.png")
        rec = dict(id=key, crop=list(box), arms=arm_scores)
        write_json(p, rec)
        rows[key] = rec
        if i % 6 == 0:
            print(f"[UHDM UNet Test] {i}/{len(pairs)}", flush=True)

    # Pair scene-by-scene against CourseCNN (real_high_fft & real_high_raw) from results/moire_strength/test/
    course_rows = {key: read_json(STRENGTH_OUT / "test" / key / "scores.json") for key in pairs}

    def val_unet(key, arm, metric, seed=None):
        seeds = [seed] if seed else SEEDS
        return float(np.mean([rows[key]["arms"][arm][str(s)][metric] for s in seeds]))

    def val_course(key, arm, metric, seed=None):
        if arm in ("input", "B_511"):
            return float(course_rows[key]["baselines"][arm][metric])
        seeds = [seed] if seed else SEEDS
        return float(np.mean([course_rows[key]["arms"][arm][str(s)][metric] for s in seeds]))

    metrics_list = ("psnr", "ssim", "mean_color_rmse", "spatial_rmse")
    means = {
        "input": old_summary["means"]["input"],
        "course_real_raw": old_summary["means"]["real_high_raw"],
        "course_real_fft": old_summary["means"]["real_high_fft"],
    }
    for arm in ARMS:
        means[f"unet_{arm}"] = {m: float(np.mean([val_unet(k, arm, m) for k in pairs])) for m in metrics_list}

    effects = {}
    comparisons = [
        ("unet_raw_minus_course_fft", lambda k, s=None: val_unet(k, "real_raw", "psnr", s) - val_course(k, "real_high_fft", "psnr", s)),
        ("unet_fft_minus_course_fft", lambda k, s=None: val_unet(k, "real_fft", "psnr", s) - val_course(k, "real_high_fft", "psnr", s)),
        ("unet_raw_minus_input", lambda k, s=None: val_unet(k, "real_raw", "psnr", s) - val_course(k, "input", "psnr", s)),
        ("unet_fft_minus_input", lambda k, s=None: val_unet(k, "real_fft", "psnr", s) - val_course(k, "input", "psnr", s)),
        ("unet_fft_minus_unet_raw", lambda k, s=None: val_unet(k, "real_fft", "psnr", s) - val_unet(k, "real_raw", "psnr", s)),
    ]
    for name, fn in comparisons:
        scene_diffs = {k: fn(k) for k in pairs}
        effects[name] = dict(
            **boot(list(scene_diffs.values())),
            seed_means={str(s): float(np.mean([fn(k, s) for k in pairs])) for s in SEEDS},
        )
    return dict(n=len(pairs), means=means, effects=effects, mean_infer_1024_seconds=float(np.mean(latencies)) if latencies else None)


def eval_controls_and_captures(models):
    # 1. Clean UI & synthetic UI controls (24 reused screens, seed 511)
    panel = read_json(ABLATION_DATA / "sources.json")["ui"]
    ctrl_out = {}
    for domain in ("ui", "clean_ui"):
        rows = {arm: [] for arm in ARMS}
        for key, scene in panel.items():
            rgb, gt, _ = screen_inputs(domain, scene)
            feats = observed_features(rgb)
            gt_float = gt.astype(np.float32) / 255.0
            edge = gradients(gt) >= 12
            for arm in ARMS:
                pred = predict_unet(models[arm, 511], feats[arm.rsplit("_", 1)[1]])
                rows[arm].append(domain_scores(pred, gt, gt_float, edge, domain))
        ctrl_out[domain] = {
            arm: {
                k: float(np.mean([r[k] for r in rows[arm] if r.get(k) is not None]))
                for k in ("psnr", "ssim", "edge_mae", "fraction_ge5")
                if any(r.get(k) is not None for r in rows[arm])
            }
            for arm in ARMS
        }

    # 2. Classroom photos (SQL & Explorer, seed 511)
    cap_records = read_json(OLD_PHOTOS / "summary.json")["rows"]
    cap_out = {}
    for key, rec in cap_records.items():
        source = ROOT / "results/photo_cases/inputs" / CASES[key]["source"]
        image, _ = native_srgb(source, central=False)
        a, d, c, e = rec["context"]
        x, y, r, b = rec["detail"]
        feats = observed_features(image[d:e, a:c])
        observed = image[y:b, x:r]
        folder = OUT / "captures" / key
        folder.mkdir(parents=True, exist_ok=True)
        vals = {}
        for arm in ARMS:
            pred = predict_unet(models[arm, 511], feats[arm.rsplit("_", 1)[1]])[y - d : b - d, x - a : r - a]
            Image.fromarray(pred).save(folder / f"unet_{arm}.png")
            vals[arm] = measure_capture(observed, pred, rec["flat_boxes_local"], rec["text_boxes_local"])
        cap_out[key] = vals
    return ctrl_out, cap_out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    cv2.setNumThreads(2)
    cases = load_training_crops()
    train_recs = {}
    for seed in SEEDS:
        train_recs[str(seed)] = train_seed(seed, cases)
    models = load_models()
    sel = eval_validation(models)
    test_res = eval_fresh_test(models)
    ctrl_res, cap_res = eval_controls_and_captures(models)

    summary = dict(
        architecture="SpectralResUNet-Moire",
        cfg=CFG,
        parameters=train_recs[str(SEEDS[0])]["parameters"],
        course_cnn_parameters=57539,
        esdnet_parameters=3262080,
        loss=f"L1 + {EDGE_WEIGHT} * SobelEdgeLoss",
        patch=PATCH,
        steps=STEPS,
        batch=BATCH,
        seeds=list(SEEDS),
        code_sha256={
            "spectral_unet.py": digest(ROOT / "spectral_unet.py"),
            "train_eval_unet_moire.py": digest(Path(__file__)),
        },
        weights={f"{arm}_{s}.pt": train_recs[str(s)]["weights"][arm] for s in SEEDS for arm in ARMS},
        selection=sel,
        test=test_res,
        controls=ctrl_res,
        captures=cap_res,
    )
    write_json(OUT / "summary.json", summary)
    print("\n=== UHDM MOIRE UNET SUMMARY ===", flush=True)
    print("Means:", {k: (round(v["psnr"], 3), round(v["ssim"], 4)) for k, v in test_res["means"].items()}, flush=True)
    for k, v in test_res["effects"].items():
        print(f"  {k:28s}: {v['mean']:+.3f} dB  CI95=[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]", flush=True)
    print("Clean UI:", ctrl_res["clean_ui"], flush=True)
    for k, v in cap_res.items():
        print(f"Capture {k}:", {a: (round(m["flat_opponent_rms"], 2), round(m["input_edge_gradient_ratio"], 3)) for a, m in v.items()}, flush=True)


if __name__ == "__main__":
    main()
