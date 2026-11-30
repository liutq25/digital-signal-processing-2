"""Train and evaluate DualResSpectralNet (197.6k params) on the exact 84/28/36 UHDM split.

Tests the global-context hypothesis diagnosed from moire_strength:
  Because 33.5% of UHDM MSE is global color/tone shift (22.41/255 RMSE) plus broad
  100-400px moire waves, combining a whole-frame 192x192 global color-affine + 2D-FFT
  coarse branch with a native-resolution local refinement branch should substantially
  outperform patch-only CourseCNN (18.44 dB) and patch-only SpectralResUNet (18.21 dB)
  at ~1/16th the parameter budget of ESDNet (3.26M).
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import math
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from compare_esdnet_captures import measure as measure_capture
from dual_res_moire import DualResSpectralNet, charbonnier_fft_loss
from evaluate_moire_ablation import OLD_PHOTOS, inputs as screen_inputs, scores as domain_scores
from fetch_paired_moire import digest, write_json
from fit_moire_strength import OUT as STRENGTH_OUT, SEEDS, read as read_json
from prepare_moire_ablation import DATA as ABLATION_DATA
from prepare_moire_strength import ROOT, fresh_test
from report_moire_ablation import boot
from review_ui_moire import CASES, gradients, pixels
from spectral_unet import count_parameters
from train_moire_ablation import CACHE as CROP_CACHE, INPUTS, native_srgb, observed_features, psnr8, read_real

OUT = ROOT / "results/paper_extension/dualres_moire"
WEIGHTS = OUT / "weights"
ARMS = ("real_raw", "real_fft")
COARSE = 192
PATCH = 128
BATCH = 6
STEPS = 600


def load_training_data():
    splits = read_json(ABLATION_DATA / "uhdm.json")["splits"]["train"]
    cases = []
    for key in splits:
        path = CROP_CACHE / (key.replace("/", "-") + ".npz")
        with np.load(path) as z:
            levels = z["levels"]
            tgt = z["target"]
            tgt_c = cv2.resize(tgt, (COARSE, COARSE), interpolation=cv2.INTER_AREA)
            entry = dict(id=key, target=tgt, target_c=tgt_c)
            for arm in ARMS:
                img = z[arm]
                img_c = cv2.resize(img, (COARSE, COARSE), interpolation=cv2.INTER_AREA)
                entry[arm] = (img, img_c, float(levels[INPUTS.index(arm)]))
            cases.append(entry)
    if len(cases) != 84:
        raise ValueError(f"Expected 84 UHDM training crops, found {len(cases)}")
    return cases


def sample_dual_batch(cases, seed: int, step: int):
    rng = np.random.default_rng(np.random.SeedSequence([20261126, 707, seed, step]))
    coarse_x = {a: [] for a in ARMS}
    hi_rgb = {a: [] for a in ARMS}
    hi_sig = {a: [] for a in ARMS}
    coarse_t, hi_t, boxes = [], [], []

    for _ in range(BATCH):
        case = cases[int(rng.integers(len(cases)))]
        h, w = case["target"].shape[:2]
        y = int(rng.integers(h - PATCH + 1))
        x = int(rng.integers(w - PATCH + 1))
        rot = int(rng.integers(4))
        flip = bool(rng.random() < 0.5)

        def aug(arr):
            p = np.rot90(arr, rot)
            if flip:
                p = p[:, ::-1]
            return np.ascontiguousarray(p.transpose(2, 0, 1), dtype=np.float32) / 255.0

        # Track crop box coordinates after applying the SAME rot90 + horizontal flip to the whole frame
        # Represent box corners in [0, 1] on the original frame, then map through rot90 + flip
        cy0, cx0, cy1, cx1 = y / h, x / w, (y + PATCH) / h, (x + PATCH) / w
        pts = np.array([[cy0, cx0], [cy0, cx1], [cy1, cx0], [cy1, cx1]], dtype=np.float64)
        for _ in range(rot):
            # np.rot90 rotates counter-clockwise: (r, c) -> (1 - c, r)
            pts = np.column_stack([1.0 - pts[:, 1], pts[:, 0]])
        if flip:
            pts[:, 1] = 1.0 - pts[:, 1]
        ny0, ny1 = float(pts[:, 0].min()), float(pts[:, 0].max())
        nx0, nx1 = float(pts[:, 1].min()), float(pts[:, 1].max())
        # Convert [0, 1] box to [-1, 1] grid_sample pixel-center bounds
        # With align_corners=False, pixel i of N maps to (2*i + 1)/N - 1
        boxes.append([2.0 * ny0 - 1.0, 2.0 * nx0 - 1.0, 2.0 * ny1 - 1.0, 2.0 * nx1 - 1.0])

        coarse_t.append(aug(case["target_c"]))
        hi_t.append(aug(case["target"][y : y + PATCH, x : x + PATCH]))
        for arm in ARMS:
            img, img_c, level = case[arm]
            c_rgb = aug(img_c)
            c_sig = np.full((1, COARSE, COARSE), level, dtype=np.float32)
            coarse_x[arm].append(np.concatenate([c_rgb, c_sig], axis=0))
            hi_rgb[arm].append(aug(img[y : y + PATCH, x : x + PATCH]))
            hi_sig[arm].append(np.full((1, PATCH, PATCH), level, dtype=np.float32))

    return (
        {a: torch.from_numpy(np.stack(coarse_x[a])) for a in ARMS},
        {a: torch.from_numpy(np.stack(hi_rgb[a])) for a in ARMS},
        {a: torch.from_numpy(np.stack(hi_sig[a])) for a in ARMS},
        torch.from_numpy(np.stack(coarse_t)),
        torch.from_numpy(np.stack(hi_t)),
        torch.tensor(boxes, dtype=torch.float32),
    )


@torch.inference_mode()
def predict_dual(model: DualResSpectralNet, feat):
    image, level = feat
    h, w = image.shape[:2]
    rgb = image.astype(np.float32) / 255.0
    inp = np.dstack((rgb, np.full((h, w), level, dtype=np.float32)))
    tensor = torch.from_numpy(np.ascontiguousarray(inp.transpose(2, 0, 1)))[None]
    out = model(tensor)[0].permute(1, 2, 0).numpy()
    return pixels(out)


def train_seed(seed: int, cases):
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    done = WEIGHTS / f"seed_{seed}.json"
    if done.exists():
        rec = read_json(done)
        if all(digest(WEIGHTS / f"{arm}_{seed}.pt") == rec["weights"][arm] for arm in ARMS):
            print(f"[DualRes] seed {seed} already trained.", flush=True)
            return rec

    torch.manual_seed(seed)
    base_state = DualResSpectralNet(coarse_size=COARSE).state_dict()
    nets = {}
    for arm in ARMS:
        m = DualResSpectralNet(coarse_size=COARSE)
        m.load_state_dict({k: v.clone() for k, v in base_state.items()})
        nets[arm] = m
    opts = {arm: torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-4) for arm, m in nets.items()}
    trace = []
    sums = dict.fromkeys(ARMS, 0.0)
    t0 = time.perf_counter()

    for step in range(1, STEPS + 1):
        cx, hrgb, hsig, ct, ht, boxes = sample_dual_batch(cases, seed, step)
        lr = float(1e-4 + 1.4e-3 * (1.0 + math.cos(math.pi * (step - 1) / (STEPS - 1))) / 2.0)
        for arm, model in nets.items():
            opt = opts[arm]
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            hp, cp = model.forward_train(cx[arm], hrgb[arm], hsig[arm], boxes)
            loss = charbonnier_fft_loss(hp, ht, fft_weight=0.08) + 0.5 * charbonnier_fft_loss(cp, ct, fft_weight=0.04)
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
            print(f"[DualRes] seed={seed} step={step:3d}/{STEPS} loss={avg} ({time.perf_counter()-t0:.1f}s)", flush=True)

    for arm, model in nets.items():
        dest = WEIGHTS / f"{arm}_{seed}.pt"
        tmp = dest.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), coarse_size=COARSE, seed=seed, arm=arm, steps=STEPS), tmp)
        tmp.replace(dest)

    rec = dict(
        seed=seed, steps=STEPS, coarse_size=COARSE, patch=PATCH, batch=BATCH,
        parameters=count_parameters(nets["real_raw"]),
        seconds=time.perf_counter() - t0, trace=trace,
        weights={arm: digest(WEIGHTS / f"{arm}_{seed}.pt") for arm in ARMS},
    )
    write_json(done, rec)
    return rec


def load_models():
    models = {}
    for seed in SEEDS:
        for arm in ARMS:
            m = DualResSpectralNet(coarse_size=COARSE)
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
        vals = {arm: {str(s): psnr8(predict_dual(models[arm, s], feats[arm.rsplit("_", 1)[1]]), gt) for s in SEEDS} for arm in ARMS}
        write_json(p, dict(id=key, scores=vals))
        rows[key] = vals
        if i % 7 == 0:
            print(f"[DualRes Val] {i}/{len(scenes)}", flush=True)
    means = {arm: float(np.mean([row[arm][str(s)] for row in rows.values() for s in SEEDS])) for arm in ARMS}
    selected = sorted(ARMS, key=lambda k: (-means[k], k))[0]
    sel = dict(selected=selected, deployment_seed=511, validation_means=means)
    write_json(OUT / "selection.json", sel)
    print("[DualRes Val] means:", {k: round(v, 3) for k, v in means.items()}, "selected:", selected, flush=True)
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
                pred = predict_dual(models[arm, s], feats[mode])
                latencies.append(time.perf_counter() - t0)
                arm_scores[arm][str(s)] = domain_scores(pred, gt, gt_float, edge, "real")
                if key in ("0317", "0237") and s == 511:
                    ex_dir = OUT / "examples" / key
                    ex_dir.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(pred).save(ex_dir / f"dualres_{arm}.png")
        rec = dict(id=key, crop=list(box), arms=arm_scores)
        write_json(p, rec)
        rows[key] = rec
        if i % 6 == 0:
            print(f"[DualRes Test] {i}/{len(pairs)}", flush=True)

    course_rows = {key: read_json(STRENGTH_OUT / "test" / key / "scores.json") for key in pairs}

    def val_d(key, arm, metric, seed=None):
        seeds = [seed] if seed else SEEDS
        return float(np.mean([rows[key]["arms"][arm][str(s)][metric] for s in seeds]))

    def val_c(key, arm, metric, seed=None):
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
        means[f"dualres_{arm}"] = {m: float(np.mean([val_d(k, arm, m) for k in pairs])) for m in metrics_list}

    effects = {}
    for name, fn in (
        ("dualres_raw_minus_course_fft", lambda k, s=None: val_d(k, "real_raw", "psnr", s) - val_c(k, "real_high_fft", "psnr", s)),
        ("dualres_fft_minus_course_fft", lambda k, s=None: val_d(k, "real_fft", "psnr", s) - val_c(k, "real_high_fft", "psnr", s)),
        ("dualres_raw_minus_input", lambda k, s=None: val_d(k, "real_raw", "psnr", s) - val_c(k, "input", "psnr", s)),
        ("dualres_fft_minus_input", lambda k, s=None: val_d(k, "real_fft", "psnr", s) - val_c(k, "input", "psnr", s)),
        ("dualres_fft_minus_dualres_raw", lambda k, s=None: val_d(k, "real_fft", "psnr", s) - val_d(k, "real_raw", "psnr", s)),
    ):
        scene_diffs = {k: fn(k) for k in pairs}
        effects[name] = dict(
            **boot(list(scene_diffs.values())),
            seed_means={str(s): float(np.mean([fn(k, s) for k in pairs])) for s in SEEDS},
        )
    return dict(n=len(pairs), means=means, effects=effects, mean_infer_1024_seconds=float(np.mean(latencies)) if latencies else None)


def eval_controls_and_captures(models):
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
                pred = predict_dual(models[arm, 511], feats[arm.rsplit("_", 1)[1]])
                rows[arm].append(domain_scores(pred, gt, gt_float, edge, domain))
        ctrl_out[domain] = {
            arm: {
                k: float(np.mean([r[k] for r in rows[arm] if r.get(k) is not None]))
                for k in ("psnr", "ssim", "edge_mae", "fraction_ge5")
                if any(r.get(k) is not None for r in rows[arm])
            }
            for arm in ARMS
        }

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
            pred = predict_dual(models[arm, 511], feats[arm.rsplit("_", 1)[1]])[y - d : b - d, x - a : r - a]
            Image.fromarray(pred).save(folder / f"dualres_{arm}.png")
            vals[arm] = measure_capture(observed, pred, rec["flat_boxes_local"], rec["text_boxes_local"])
        cap_out[key] = vals
    return ctrl_out, cap_out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    cv2.setNumThreads(2)
    cases = load_training_data()
    train_recs = {str(s): train_seed(s, cases) for s in SEEDS}
    models = load_models()
    sel = eval_validation(models)
    test_res = eval_fresh_test(models)
    ctrl_res, cap_res = eval_controls_and_captures(models)

    summary = dict(
        architecture="DualResSpectralNet",
        coarse_size=COARSE, patch=PATCH, batch=BATCH, steps=STEPS,
        parameters=train_recs[str(SEEDS[0])]["parameters"],
        course_cnn_parameters=57539,
        esdnet_parameters=3262080,
        loss="Charbonnier + 0.08 FFT_Mag (local) + 0.5 * (Charbonnier + 0.04 FFT_Mag) (global)",
        seeds=list(SEEDS),
        code_sha256={
            "dual_res_moire.py": digest(ROOT / "dual_res_moire.py"),
            "train_eval_dualres_moire.py": digest(Path(__file__)),
        },
        weights={f"{arm}_{s}.pt": train_recs[str(s)]["weights"][arm] for s in SEEDS for arm in ARMS},
        selection=sel, test=test_res, controls=ctrl_res, captures=cap_res,
    )
    write_json(OUT / "summary.json", summary)
    print("\n=== DUAL-RES UHDM MOIRE SUMMARY ===", flush=True)
    for k, v in test_res["means"].items():
        print(f"  {k:18s}: PSNR={v['psnr']:.3f} SSIM={v['ssim']:.4f} color_rmse={v['mean_color_rmse']:.2f} spatial_rmse={v['spatial_rmse']:.2f}", flush=True)
    for k, v in test_res["effects"].items():
        print(f"  {k:32s}: {v['mean']:+.3f} dB  CI95=[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]", flush=True)
    for k, v in cap_res.items():
        print(f"Capture {k}:", {a: (round(m["flat_opponent_rms"], 2), round(m["input_edge_gradient_ratio"], 3)) for a, m in v.items()}, flush=True)


if __name__ == "__main__":
    main()
