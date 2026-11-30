"""Paper-grade supplementary experiments closing peer-review gaps:

S1. Rank-2 threshold (tau_rank) sensitivity & Pareto sweep across negative-control
    textures (classic 8 + Urban 6) and 256px unseen V2 striped scenes (CV).
S2. Controlled quantitative benchmarks (N=30 unseen V2 scenes, 95% Bootstrap CI)
    for real_sensor_artifacts.py:
    - S2a: Dual-axis rolling-shutter AC flicker (H & V, N=60 cases):
           Input vs Rank-2 Cubic vs Additive Row-Sinusoid Ablation vs Ours (Linear-Light).
    - S2b: Nighttime CCD vertical smear (N=30 scenes, 60 lamp zones):
           Input vs Rank-2 Cubic vs sRGB-Domain (gamma=1.0) Ablation vs Ours (gamma=1.5).
S3. Standardized CPU latency (Mean / P95 ms) & Peak RSS memory profiling across
    256x256 and 512x512 resolutions for all DSP stages and neural/classical backbones.

Produces `results/paper_extension/supplements/summary.json` and
`results/paper_extension/fig9_paper_supplements.png`. Does not modify any locked file.
"""
from __future__ import annotations

import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
import psutil
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from chromatic_cubic_spectral import estimate_chromatic_cubic
from cubic_study import TEXTURES, stimuli
from demod_cubic_spectral import estimate_demod_chromatic_cubic
from dual_res_moire import DualResSpectralNet
from factorial_confirm import compose
from factorial_infer import load_arm
from factorial_train import ROOT, infer, input_array
from jpeg_restoration import tensor_features
from real_sensor_artifacts import (
    remove_ccd_vertical_smear,
    remove_rolling_shutter_banding,
)
from spectral_unet import count_parameters
from train_jpeg_course import encode
from train_spectral_unet_jpeg import load_unet_arm

EXT = ROOT / "results/paper_extension"
OUT = EXT / "supplements"
OUT.mkdir(parents=True, exist_ok=True)


def psnr_f(a: np.ndarray, b: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(b, np.clip(a, 0.0, 1.0), data_range=1.0))


def ssim_f(a: np.ndarray, b: np.ndarray) -> float:
    return float(structural_similarity(b, np.clip(a, 0.0, 1.0), channel_axis=2, data_range=1.0))


def boot_ci(diffs: list[float], n_boot: int = 5000, seed: int = 20261126) -> tuple[float, list[float]]:
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def center_crop_256(path: Path, size: int = 256) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if min(w, h) < size:
        scale = size / min(w, h)
        im = im.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.BICUBIC)
        w, h = im.size
    x0 = (w - size) // 2
    y0 = (h - size) // 2
    arr = np.asarray(im.crop((x0, y0, x0 + size, y0 + size)), dtype=np.float32) / 255.0
    return arr


def load_v2_scenes() -> list[tuple[str, np.ndarray]]:
    man = json.loads((ROOT / "data/external_v2/manifest.json").read_text(encoding="utf-8"))
    return [(r.get("id", r.get("name", f"s{i}")), center_crop_256(ROOT / r["path"], 256)) for i, r in enumerate(man["scenes"])]


# =============================================================================
# S1: Rank-2 tau Sensitivity & Pareto Sweep
# =============================================================================
def run_s1_tau_sweep(v2_scenes: list[tuple[str, np.ndarray]], course_model) -> dict:
    print("[S1] Running Rank-2 tau sensitivity sweep...", flush=True)
    taus = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.16, 0.20]

    # Negative controls: 8 classic textures + 6 Urban100 negative controls at sigma=15/255 JPEG Q75
    v1_man = json.loads((ROOT / "data/external_benchmarks/manifest.json").read_text(encoding="utf-8"))
    urbans = [(r.get("id", r.get("name", f"u{i}")), center_crop_256(ROOT / r["path"], 256)) for i, r in enumerate(v1_man["splits"]["urban_negative_controls"])]

    classic_obs = []
    for i, item in enumerate(TEXTURES):
        name, fn = item if isinstance(item, tuple) else (str(item), TEXTURES[item])
        if callable(fn):
            clean = fn()
        elif isinstance(fn, (Path, str)):
            clean = center_crop_256(Path(fn), 256)
        else:
            clean = fn
        if clean.ndim == 2:
            clean = np.repeat(clean[:, :, None], 3, axis=2)
        clean = np.clip(clean, 0.0, 1.0).astype(np.float32)
        noise, _ = stimuli(clean.shape, 81000 + i, 0)
        raw = compose(clean, noise, np.zeros_like(clean), 15, False)
        obs, _ = encode(raw, 75, 2)
        classic_obs.append((name, clean, obs))

    urban_obs = []
    for i, (name, clean) in enumerate(urbans):
        noise, _ = stimuli(clean.shape, 82000 + i, 0)
        raw = compose(clean, noise, np.zeros_like(clean), 15, False)
        obs, _ = encode(raw, 75, 2)
        urban_obs.append((name, clean, obs))

    # Striped evaluation subset: first 12 unseen V2 scenes under challenging CV (cubic variable-amp)
    cv_cases = []
    for i, (sid, clean) in enumerate(v2_scenes[:12]):
        noise, stim = stimuli(clean.shape, 60000 + i, 0)
        stripe, truth = stim["CV"]
        raw = compose(clean, noise, stripe, 25, bool(truth))
        obs, _ = encode(raw, 75, 2)
        cv_cases.append((sid, clean, obs, truth))

    rows = []
    for tau in taus:
        c_fp = 0
        c_psnrs = []
        for _, clean, obs in classic_obs:
            filt, peaks, _ = estimate_chromatic_cubic(obs, protect_achromatic=True, min_rank2_ratio=tau)
            if len(peaks) > 0:
                c_fp += 1
            out = infer(course_model, tensor_features(input_array(filt)))
            c_psnrs.append(psnr_f(out, clean))

        u_fp = 0
        u_psnrs = []
        for _, clean, obs in urban_obs:
            filt, peaks, _ = estimate_chromatic_cubic(obs, protect_achromatic=True, min_rank2_ratio=tau)
            if len(peaks) > 0:
                u_fp += 1
            out = infer(course_model, tensor_features(input_array(filt)))
            u_psnrs.append(psnr_f(out, clean))

        cv_psnrs = []
        cv_detected = 0
        for _, clean, obs, _ in cv_cases:
            filt, peaks, _ = estimate_demod_chromatic_cubic(
                obs, protect_achromatic=True, min_rank2_ratio=tau, enable_demod=True
            )
            if len(peaks) > 0:
                cv_detected += 1
            out = infer(course_model, tensor_features(input_array(filt)))
            cv_psnrs.append(psnr_f(out, clean))

        row = dict(
            tau=tau,
            classic_fp=c_fp,
            classic_n=len(classic_obs),
            classic_psnr=round(float(np.mean(c_psnrs)), 3),
            urban_fp=u_fp,
            urban_n=len(urban_obs),
            urban_psnr=round(float(np.mean(u_psnrs)), 3),
            cv_detected=cv_detected,
            cv_n=len(cv_cases),
            cv_psnr=round(float(np.mean(cv_psnrs)), 3),
        )
        rows.append(row)
        print(
            f"  tau={tau:.2f} | classic_FP={c_fp}/{len(classic_obs)} ({row['classic_psnr']:.2f}dB) "
            f"| urban_FP={u_fp}/{len(urban_obs)} ({row['urban_psnr']:.2f}dB) "
            f"| CV_det={cv_detected}/{len(cv_cases)} ({row['cv_psnr']:.2f}dB)",
            flush=True,
        )
    return dict(taus=taus, rows=rows)


# =============================================================================
# S2a: Controlled Rolling-Shutter Benchmark (N=30 scenes x 2 axes = 60 cases)
# =============================================================================
def _additive_row_sinusoid_baseline(rgb: np.ndarray, f0: float, axis: str) -> np.ndarray:
    """Ablation baseline: fit and subtract 1D row/col sinusoid ADDITIVELY in sRGB."""
    arr = np.transpose(rgb, (1, 0, 2)) if axis == "vertical" else rgb
    h, w, _ = arr.shape
    y = np.arange(h, dtype=np.float64)
    yn = y / h - 0.5
    cols = [np.ones(h), yn, yn ** 2]
    for m in (1, 2):
        ang = 2.0 * np.pi * m * f0 * y / h
        cols.extend([np.cos(ang), np.sin(ang)])
    b_mat = np.column_stack(cols)
    out = arr.copy()
    for c in range(3):
        prof = np.median(arr[:, :, c], axis=1)
        coef = np.linalg.lstsq(b_mat, prof, rcond=None)[0]
        wave = (b_mat[:, 3:] @ coef[3:]).astype(np.float32)
        out[:, :, c] = np.clip(arr[:, :, c] - wave[:, None], 0.0, 1.0)
    return np.transpose(out, (1, 0, 2)).copy() if axis == "vertical" else out


def run_s2a_rolling_shutter(v2_scenes: list[tuple[str, np.ndarray]]) -> dict:
    print("[S2a] Running controlled rolling-shutter benchmark (30 scenes x H/V = 60 cases)...", flush=True)
    per_scene = {m: [] for m in ("input", "rank2", "add_srgb", "ours_lin")}
    per_scene_ssim = {m: [] for m in ("input", "rank2", "add_srgb", "ours_lin")}
    freq_errs = []
    axis_hits = 0
    accepted = 0
    fft_reds = []

    for i, (sid, clean) in enumerate(v2_scenes):
        sc_p = {m: [] for m in per_scene}
        sc_s = {m: [] for m in per_scene}
        for ax_idx, axis in enumerate(("horizontal", "vertical")):
            rng = np.random.default_rng(20261126 + 5000 + i * 2 + ax_idx)
            f0 = float(rng.uniform(4.2, 8.8))
            phi = float(rng.uniform(0.0, 2.0 * np.pi))
            amp1 = float(rng.uniform(0.32, 0.42))
            amp2 = float(rng.uniform(0.02, 0.05))
            # Slight realistic AC phosphor color-temp modulation (R > G > B)
            ch_scale = np.array([1.06, 1.00, 0.92], dtype=np.float64)
            h, w, _ = clean.shape
            n_len = h if axis == "horizontal" else w
            coord = np.arange(n_len, dtype=np.float64)
            wave = amp1 * np.cos(2.0 * np.pi * f0 * coord / n_len + phi) + amp2 * np.cos(
                4.0 * np.pi * f0 * coord / n_len + 2.0 * phi
            )
            gain = np.exp(wave[:, None] * ch_scale[None, :])
            clean_lin = np.power(np.clip(clean, 0.0, 1.0), 2.2)
            if axis == "horizontal":
                obs_lin = clean_lin * gain[:, None, :]
            else:
                obs_lin = clean_lin * gain[None, :, :]
            obs = np.power(np.clip(obs_lin, 0.0, 1.0), 1.0 / 2.2).astype(np.float32)
            obs = np.clip(obs + rng.normal(0.0, 3.0 / 255.0, obs.shape).astype(np.float32), 0.0, 1.0)

            # 1. Input
            sc_p["input"].append(psnr_f(obs, clean))
            sc_s["input"].append(ssim_f(obs, clean))

            # 2. Existing Rank-2 Cubic (high-freq additive) — run on first 10 scenes or all 30
            r2_out, _, _ = estimate_chromatic_cubic(obs, protect_achromatic=True, min_rank2_ratio=0.06)
            sc_p["rank2"].append(psnr_f(r2_out, clean))
            sc_s["rank2"].append(ssim_f(r2_out, clean))

            # 3. Additive sRGB sinusoid ablation (oracle f0!)
            add_out = _additive_row_sinusoid_baseline(obs, f0=f0, axis=axis)
            sc_p["add_srgb"].append(psnr_f(add_out, clean))
            sc_s["add_srgb"].append(ssim_f(add_out, clean))

            # 4. Ours: Blind dual-axis linear-light rolling-shutter DSP
            ours_out, info = remove_rolling_shutter_banding(obs, axis="auto")
            sc_p["ours_lin"].append(psnr_f(ours_out, clean))
            sc_s["ours_lin"].append(ssim_f(ours_out, clean))
            if info.get("accepted"):
                accepted += 1
                if info.get("axis") == axis:
                    axis_hits += 1
                freq_errs.append(abs(float(info["f0_cycles"]) - f0))
                fft_reds.append(float(info["fft_peak_reduction_pct"]))

        for m in per_scene:
            per_scene[m].append(float(np.mean(sc_p[m])))
            per_scene_ssim[m].append(float(np.mean(sc_s[m])))

    gain_vs_in, ci_in = boot_ci([a - b for a, b in zip(per_scene["ours_lin"], per_scene["input"])])
    gain_vs_add, ci_add = boot_ci([a - b for a, b in zip(per_scene["ours_lin"], per_scene["add_srgb"])])
    res = dict(
        scenes=len(v2_scenes),
        total_cases=len(v2_scenes) * 2,
        accepted=accepted,
        axis_correct=axis_hits,
        freq_mae_cycles=round(float(np.mean(freq_errs)), 4) if freq_errs else None,
        mean_fft_reduction_pct=round(float(np.mean(fft_reds)), 2) if fft_reds else None,
        means={
            m: dict(psnr=round(float(np.mean(per_scene[m])), 3), ssim=round(float(np.mean(per_scene_ssim[m])), 4))
            for m in per_scene
        },
        contrasts=dict(
            ours_minus_input=dict(mean=round(gain_vs_in, 3), ci95=[round(x, 3) for x in ci_in]),
            ours_minus_additive_oracle=dict(mean=round(gain_vs_add, 3), ci95=[round(x, 3) for x in ci_add]),
        ),
    )
    print(
        f"  [S2a] acc={accepted}/60 axis={axis_hits}/60 f_MAE={res['freq_mae_cycles']} "
        f"| input={res['means']['input']['psnr']:.2f} rank2={res['means']['rank2']['psnr']:.2f} "
        f"add_srgb={res['means']['add_srgb']['psnr']:.2f} ours={res['means']['ours_lin']['psnr']:.2f} dB "
        f"(+{gain_vs_add:.2f} vs additive)",
        flush=True,
    )
    return res


# =============================================================================
# S2b: Controlled CCD Vertical Smear Benchmark (N=30 darkened V2 scenes)
# =============================================================================
def run_s2b_ccd_smear(v2_scenes: list[tuple[str, np.ndarray]]) -> dict:
    print("[S2b] Running controlled nighttime CCD smear benchmark (30 unseen V2 scenes)...", flush=True)
    methods = ("input", "rank2", "srgb_g10", "ours_g15")
    psnrs = {m: [] for m in methods}
    ssims = {m: [] for m in methods}
    zone_psnrs = {m: [] for m in methods}
    bright_err = {m: [] for m in methods}
    accepted = 0
    total_zones_det = 0

    h = w = 256
    yy, xx = np.mgrid[:h, :w].astype(np.float32)

    for i, (sid, base) in enumerate(v2_scenes):
        rng = np.random.default_rng(20261126 + 7000 + i)
        # Nighttime scene: darken top/bottom + preserve a mid-tone bumper/hood band around y=145..180
        dark = np.clip(base * 0.20, 0.01, 0.25).astype(np.float32)
        # Add realistic bright metallic bumper strip (y=155..178) so we test gamma=1.0 over-subtraction!
        bumper = np.exp(-((yy - 166.0) / 9.0) ** 2) * np.exp(-((xx - 128.0) / 92.0) ** 2)
        dark = np.clip(dark + 0.52 * bumper[:, :, None], 0.0, 0.80)

        # Two saturated compact headlights at x1 ~ 72, x2 ~ 184, y ~ 125
        x1 = float(rng.uniform(62, 82))
        x2 = float(rng.uniform(174, 194))
        yc = float(rng.uniform(118, 134))
        lamps = (
            np.exp(-((yy - yc) / 8.0) ** 2 - ((xx - x1) / 11.0) ** 2)
            + np.exp(-((yy - yc) / 8.0) ** 2 - ((xx - x2) / 11.0) ** 2)
        )
        clean = np.clip(dark + 1.25 * lamps[:, :, None], 0.0, 1.0).astype(np.float32)

        # Physical CCD smear in midtone-linearized gamma=1.5 space strictly along lamp columns
        a1 = float(rng.uniform(0.16, 0.26))
        a2 = float(rng.uniform(0.16, 0.26))
        sm_x = a1 * np.exp(-((xx[0] - x1) / 5.5) ** 2) + a2 * np.exp(-((xx[0] - x2) / 5.5) ** 2)
        tint = np.array([0.85, 0.92, 1.15], dtype=np.float32)
        smear_3d = sm_x[None, :, None] * tint[None, None, :]
        obs_lin = np.clip(np.power(clean, 1.5) + smear_3d, 0.0, 1.0)
        obs = np.power(obs_lin, 1.0 / 1.5).astype(np.float32)
        obs = np.clip(obs + rng.normal(0.0, 4.0 / 255.0, obs.shape).astype(np.float32), 0.0, 1.0)

        # Masks for smear columns & bright bumper region inside smear columns
        sm_mask = sm_x > 0.04
        bumper_sm_mask = (np.abs(yy - 166.0) <= 10.0) & sm_mask[None, :]

        r2_out, _, _ = estimate_chromatic_cubic(obs, protect_achromatic=True, min_rank2_ratio=0.06)
        g10_out, _ = remove_ccd_vertical_smear(obs, gamma=1.0)
        g15_out, info = remove_ccd_vertical_smear(obs, gamma=1.5)
        if info.get("accepted"):
            accepted += 1
            total_zones_det += len(info.get("zones", []))

        for m, arr in (("input", obs), ("rank2", r2_out), ("srgb_g10", g10_out), ("ours_g15", g15_out)):
            psnrs[m].append(psnr_f(arr, clean))
            ssims[m].append(ssim_f(arr, clean))
            z_mse = float(np.mean((arr[:, sm_mask, :] - clean[:, sm_mask, :]) ** 2))
            zone_psnrs[m].append(float(-10.0 * np.log10(max(z_mse, 1e-12))))
            bright_err[m].append(float(np.sqrt(np.mean((arr[bumper_sm_mask] - clean[bumper_sm_mask]) ** 2)) * 255.0))

    g_in, ci_in = boot_ci([a - b for a, b in zip(psnrs["ours_g15"], psnrs["input"])])
    g_srgb, ci_srgb = boot_ci([a - b for a, b in zip(psnrs["ours_g15"], psnrs["srgb_g10"])])
    g_zone, ci_zone = boot_ci([a - b for a, b in zip(zone_psnrs["ours_g15"], zone_psnrs["input"])])
    res = dict(
        scenes=len(v2_scenes),
        accepted=accepted,
        zones_detected=total_zones_det,
        expected_zones=len(v2_scenes) * 2,
        means={
            m: dict(
                psnr=round(float(np.mean(psnrs[m])), 3),
                ssim=round(float(np.mean(ssims[m])), 4),
                zone_psnr=round(float(np.mean(zone_psnrs[m])), 3),
                bumper_rmse_8bit=round(float(np.mean(bright_err[m])), 2),
            )
            for m in methods
        },
        contrasts=dict(
            ours_minus_input_full=dict(mean=round(g_in, 3), ci95=[round(x, 3) for x in ci_in]),
            ours_minus_input_zone=dict(mean=round(g_zone, 3), ci95=[round(x, 3) for x in ci_zone]),
            ours_g15_minus_srgb_g10=dict(mean=round(g_srgb, 3), ci95=[round(x, 3) for x in ci_srgb]),
        ),
    )
    print(
        f"  [S2b] acc={accepted}/30 zones={total_zones_det}/60 "
        f"| full PSNR: in={res['means']['input']['psnr']:.2f} r2={res['means']['rank2']['psnr']:.2f} "
        f"g1.0={res['means']['srgb_g10']['psnr']:.2f} g1.5={res['means']['ours_g15']['psnr']:.2f} dB "
        f"| bumper RMSE: g1.0={res['means']['srgb_g10']['bumper_rmse_8bit']:.2f} vs g1.5={res['means']['ours_g15']['bumper_rmse_8bit']:.2f}",
        flush=True,
    )
    return res


# =============================================================================
# S3: Runtime (Mean / P95 ms) & Peak Memory (RSS) Profiling
# =============================================================================
def run_s3_profiling(v2_scenes: list[tuple[str, np.ndarray]], course_model) -> dict:
    print("[S3] Running CPU latency (Mean/P95) & Peak RSS profiling...", flush=True)
    torch.set_num_threads(4)
    proc = psutil.Process(os.getpid())

    unet_model = load_unet_arm("D", 511)
    dual_model = DualResSpectralNet(coarse_size=192)
    dual_model.eval()

    img256 = v2_scenes[0][1]
    img512 = np.asarray(
        Image.fromarray(np.rint(img256 * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.BICUBIC),
        dtype=np.float32,
    ) / 255.0

    # Add synthetic stripe to img256 / img512 so DSP stages execute full solve (not fast bypass)
    n256, st256 = stimuli(img256.shape, 90001, 0)
    obs256, _ = encode(compose(img256, n256, st256["CV"][0], 25, True), 75, 2)
    n512, st512 = stimuli(img512.shape, 90002, 0)
    obs512, _ = encode(compose(img512, n512, st512["CV"][0], 25, True), 75, 2)

    def profile_fn(fn, n_runs: int = 5):
        fn()  # warmup
        times = []
        peak_rss = 0.0
        for _ in range(n_runs):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000.0)
            peak_rss = max(peak_rss, proc.memory_info().rss / (1024.0 ** 2))
        return dict(
            mean_ms=round(float(np.mean(times)), 1),
            p95_ms=round(float(np.percentile(times, 95)), 1),
            peak_rss_mb=round(peak_rss, 1),
        )

    entries = []
    # Parameter counts
    course_params = sum(p.numel() for p in course_model.parameters())
    unet_params = count_parameters(unet_model)
    dual_params = count_parameters(dual_model)

    for res_lbl, obs in (("256x256", obs256), ("512x512", obs512)):
        t_r2 = profile_fn(lambda: estimate_chromatic_cubic(obs, protect_achromatic=True, min_rank2_ratio=0.06), n_runs=3)
        t_demod = profile_fn(
            lambda: estimate_demod_chromatic_cubic(obs, protect_achromatic=True, min_rank2_ratio=0.06, enable_demod=True),
            n_runs=3,
        )
        t_rs = profile_fn(lambda: remove_rolling_shutter_banding(obs, axis="auto"), n_runs=4)
        t_ccd = profile_fn(lambda: remove_ccd_vertical_smear(obs), n_runs=4)
        tens = tensor_features(input_array(obs))
        t_course = profile_fn(lambda: infer(course_model, tens), n_runs=5)
        t_unet = profile_fn(lambda: infer(unet_model, tens), n_runs=5)

        h, w = obs.shape[:2]
        inp4 = torch.from_numpy(np.ascontiguousarray(np.dstack((obs, np.full((h, w), 0.05, np.float32))).transpose(2, 0, 1)))[None]
        with torch.inference_mode():
            t_dual = profile_fn(lambda: dual_model(inp4), n_runs=5)

        entries.append(
            dict(
                resolution=res_lbl,
                modules=dict(
                    rank2_cubic_dsp=dict(params=0, **t_r2),
                    rank2_demod_dsp=dict(params=0, **t_demod),
                    rolling_shutter_dsp=dict(params=0, **t_rs),
                    ccd_smear_dsp=dict(params=0, **t_ccd),
                    course_cnn=dict(params=course_params, **t_course),
                    spectral_res_unet=dict(params=unet_params, **t_unet),
                    dual_res_spectral_net=dict(params=dual_params, **t_dual),
                ),
            )
        )
        print(
            f"  [S3 {res_lbl}] Rank2={t_r2['mean_ms']}ms Demod={t_demod['mean_ms']}ms "
            f"RS={t_rs['mean_ms']}ms CCD={t_ccd['mean_ms']}ms "
            f"CourseCNN={t_course['mean_ms']}ms UNet={t_unet['mean_ms']}ms DualRes={t_dual['mean_ms']}ms",
            flush=True,
        )
    return dict(threads=4, cpu_count=os.cpu_count(), entries=entries)


# =============================================================================
# Plot Fig 9: 3-Panel Supplement Figure (S1 Tau Pareto + S2a/S2b + S3 Latency)
# =============================================================================
def build_fig9(s1: dict, s2a: dict, s2b: dict, s3: dict):
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.2,
    })
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), layout="constrained")

    # Panel A: Tau sensitivity curve
    ax = axes[0]
    taus = [r["tau"] for r in s1["rows"]]
    cv_p = [r["cv_psnr"] for r in s1["rows"]]
    tot_fp = [r["classic_fp"] + r["urban_fp"] for r in s1["rows"]]
    l1 = ax.plot(taus, cv_p, "o-", color="#1b6b56", lw=2.0, label="256px CV 条纹 PSNR (dB)")
    ax.axvline(0.06, color="#d35400", ls="--", lw=1.2, label="选定工作点 τ=0.06")
    ax.set_xlabel("Rank-2 奇异值比门槛 τ_rank")
    ax.set_ylabel("CV 含条纹平均 PSNR (dB)", color="#1b6b56")
    ax.tick_params(axis="y", labelcolor="#1b6b56")
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(taus, tot_fp, "s--", color="#c0392b", lw=1.6, label="14 纹理负对照总误检数")
    ax2.set_ylabel("负对照总误检数 (越低越好)", color="#c0392b")
    ax2.tick_params(axis="y", labelcolor="#c0392b")
    ax2.set_ylim(-0.3, max(tot_fp) + 1.2)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="lower left", frameon=True, fontsize=8.0)
    ax.set_title("(a) Rank-2 门槛 τ 敏感性与帕累托拐点", fontsize=10.2)

    # Panel B: Controlled Sensor Benchmarks (S2a Rolling Shutter & S2b CCD Smear)
    ax = axes[1]
    groups = ["卷帘频闪 (N=60)\n双轴 H/V", "CCD 拖影 (N=30)\n全图 PSNR", "CCD 拖影 (N=30)\n灯柱区 PSNR"]
    v_in = [s2a["means"]["input"]["psnr"], s2b["means"]["input"]["psnr"], s2b["means"]["input"]["zone_psnr"]]
    v_r2 = [s2a["means"]["rank2"]["psnr"], s2b["means"]["rank2"]["psnr"], s2b["means"]["rank2"]["zone_psnr"]]
    v_ab = [s2a["means"]["add_srgb"]["psnr"], s2b["means"]["srgb_g10"]["psnr"], s2b["means"]["srgb_g10"]["zone_psnr"]]
    v_ou = [s2a["means"]["ours_lin"]["psnr"], s2b["means"]["ours_g15"]["psnr"], s2b["means"]["ours_g15"]["zone_psnr"]]
    x = np.arange(len(groups))
    w = 0.19
    for idx, (vals, lbl, col) in enumerate([
        (v_in, "退化输入", "#95a5a6"),
        (v_r2, "原 Rank-2 DSP", "#7f8c8d"),
        (v_ab, "域消融 (加性/γ=1.0)", "#d4a373"),
        (v_ou, "本文物理 DSP", "#1b6b56"),
    ]):
        bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=lbl)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8.8)
    ax.set_ylim(10, max(v_ou) + 5.5)
    ax.set_ylabel("平均 RGB PSNR (dB)")
    ax.set_title("(b) 传感器退化受控定量基准（N=30 未见 V2 图）", fontsize=10.2)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Latency Scaling (256px vs 512px)
    ax = axes[2]
    m256 = s3["entries"][0]["modules"]
    m512 = s3["entries"][1]["modules"]
    keys = ["course_cnn", "spectral_res_unet", "dual_res_spectral_net", "rolling_shutter_dsp", "ccd_smear_dsp", "rank2_demod_dsp"]
    lbls = ["CourseCNN\n(57.5k)", "SpectralUNet\n(57.2k)", "DualResNet\n(197.6k)", "卷帘 DSP\n(双轴)", "CCD 拖影\nDSP", "Rank-2+\n锁相 DSP"]
    y256 = [m256[k]["mean_ms"] for k in keys]
    y512 = [m512[k]["mean_ms"] for k in keys]
    xm = np.arange(len(keys))
    wm = 0.36
    b1 = ax.bar(xm - wm / 2, y256, width=wm, color="#5c7a99", label="256×256 CPU 耗时")
    b2 = ax.bar(xm + wm / 2, y512, width=wm, color="#2a528a", label="512×512 CPU 耗时")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h * 1.08, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_yscale("log")
    ax.set_xticks(xm)
    ax.set_xticklabels(lbls, fontsize=8.0)
    ax.set_ylabel("CPU 单图耗时 ms（对数刻度）")
    ax.set_ylim(5, max(y512) * 3.0)
    ax.set_title("(c) 全模块计算开销与分辨率缩放（4 核 CPU）", fontsize=10.2)
    ax.legend(loc="upper left", frameon=False, fontsize=8.2)
    ax.grid(axis="y", alpha=0.25)

    out_fig = EXT / "fig9_paper_supplements.png"
    fig.savefig(out_fig, dpi=220)
    plt.close(fig)
    print(f"Saved {out_fig}", flush=True)


def main():
    torch.set_num_threads(4)
    v2_scenes = load_v2_scenes()
    course_model = load_arm("D", 511)
    s1 = run_s1_tau_sweep(v2_scenes, course_model)
    s2a = run_s2a_rolling_shutter(v2_scenes)
    s2b = run_s2b_ccd_smear(v2_scenes)
    s3 = run_s3_profiling(v2_scenes, course_model)
    summary = dict(s1_tau_sweep=s1, s2a_rolling_shutter=s2a, s2b_ccd_smear=s2b, s3_profiling=s3)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    build_fig9(s1, s2a, s2b, s3)
    print("All supplementary paper experiments complete.", flush=True)


if __name__ == "__main__":
    main()
