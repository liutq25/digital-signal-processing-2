"""Controlled 30-scene falsification & zero-regression benchmark for Direction 2
(Tiled Local-Polynomial Rank-2 + Complex I/Q) and Direction 3 (Closed-Loop Iterative
Phase-Locked PnP-IQ).

Evaluates on the strictly unseen 30-scene V2 benchmark (data/external_v2/manifest.json)
across TWO backbones (CourseCNN 57.5k & SpectralResUNet-Matched 57.2k) plus 44 negative
controls (8 classic + 6 Urban100 + ALL 30 clean V2 scenes):
  - Regime 1 (Moderate Non-Polynomial Quartic + Sinusoidal Phase Warp, N=30):
      Input vs Pure CNN vs Global V2 Scalar Lock-in vs D3a (1-Pass Complex I/Q)
      vs D3b (3-Iter Closed-Loop Phase-Locked PnP-IQ), with mean/P95 timing.
  - Regime 2 (Strong Non-Polynomial Curved Moire where Global V2 Fails, N=30):
      Input vs Pure CNN vs Global V2 vs D2 (Tiled Local-Polynomial Rank-2)
      vs D2+D3 (Tiled Local-Polynomial Rank-2 + Complex I/Q), with mean/P95 timing
      and explicit worst-case failure scene cataloging.
  - Regime 3 (Full Negative Control & Clean-Image Safety Audit, N=44):
      8 classic textures + 6 Urban100 controls + ALL 30 clean V2 scenes, recording
      per-scene MAE, PSNR vs observation, and unified vs V2 PSNR delta.
  - Regime 4 (Standard V2 3rd-Order Variable-Amplitude CV Zero-Regression, N=30):
      Evaluates unified --pnp-iq --curved-tiles vs Global V2 Scalar on standard V2 CV
      stripes under identical frozen D_511 weights.

Outputs (all SHA-256 locked in protocol.json and verified by audit_direction23.py):
  - results/paper_extension/direction23/regime1_pnp_iq.json
  - results/paper_extension/direction23/regime2_tiled_curved.json
  - results/paper_extension/direction23/regime3_controls.json
  - results/paper_extension/direction23/regime4_v2_cv_regression.json
  - results/paper_extension/direction23/summary.json
  - results/paper_extension/direction23/protocol.json
  - results/paper_extension/fig10_direction23_curved_pnp.png
"""
from __future__ import annotations

import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import ctypes
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from cubic_study import TEXTURES, stimuli
from curved_local_varpro import estimate_tiled_curved_chromatic
from demod_cubic_spectral import estimate_demod_chromatic_cubic
from factorial_confirm import compose
from factorial_infer import load_arm
from factorial_train import ROOT, infer, input_array
from jpeg_restoration import tensor_features
from pnp_varpro import restore_pnp_varpro
from run_paper_supplements import boot_ci, center_crop_256, load_v2_scenes
from train_jpeg_course import encode
from train_spectral_unet_jpeg import load_unet_arm

EXT = ROOT / "results/paper_extension"
OUT = EXT / "direction23"
OUT.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def peak_rss_mib() -> float:
    """Return current Windows process peak working set (MiB)."""
    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.c_ulong]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    handle = k32.GetCurrentProcess()
    if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
        raise OSError("GetProcessMemoryInfo failed")
    return round(float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0), 1)


def psnr_f(a: np.ndarray, b: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(b, np.clip(a, 0.0, 1.0), data_range=1.0))


def ssim_f(a: np.ndarray, b: np.ndarray) -> float:
    return float(structural_similarity(b, np.clip(a, 0.0, 1.0), channel_axis=2, data_range=1.0))


def make_nonpoly_stripe(shape, seed: int, regime: str) -> np.ndarray:
    """Generate deterministic non-polynomial curved chromatic moire stripe."""
    h, w = shape[:2]
    yy, xx = np.mgrid[:h, :w]
    yn, xn = yy / h - 0.5, xx / w - 0.5
    rng = np.random.default_rng(seed)
    ky = float(rng.uniform(11.5, 18.0)) * (1.0 if rng.random() < 0.5 else -1.0)
    kx = float(rng.uniform(8.0, 15.0)) * (1.0 if rng.random() < 0.5 else -1.0)
    q1, q2 = float(rng.uniform(1.2, 2.0)), float(rng.uniform(-1.8, -1.0))
    p0 = float(rng.uniform(0.0, 2.0 * np.pi))
    cy, cx = float(rng.uniform(-0.18, 0.18)), float(rng.uniform(-0.18, 0.18))
    env = 0.62 + 0.52 * np.exp(-((yn - cy) ** 2 + (xn - cx) ** 2) / 0.14)

    if regime == "moderate_quartic":
        phi = ky * yn + kx * xn + q1 * (yn ** 2) + q2 * (xn ** 2) + 1.8 * (yn ** 4 - xn ** 4) + 0.32 * np.sin(2 * np.pi * yn) * np.cos(2 * np.pi * xn)
    elif regime == "strong_curved":
        phi = ky * yn + kx * xn + 2.3 * (yn ** 2) - 1.9 * (xn ** 2) + 3.6 * (yn ** 4 + xn ** 4) + 0.55 * np.sin(2 * np.pi * yn * 1.2) * np.cos(2 * np.pi * xn * 1.2)
    else:
        raise ValueError(regime)

    s_r = 0.14 * env * np.cos(2.0 * np.pi * phi + p0)
    s_g = 0.14 * env * np.cos(2.0 * np.pi * phi + p0 + 2.094)
    s_b = 0.14 * env * np.cos(2.0 * np.pi * phi + p0 + 4.189)
    return np.stack([s_r, s_g, s_b], axis=2).astype(np.float32)


def run_regime1_pnp_iq(v2_scenes, course_b, course_d, unet_d):
    """Regime 1: N=30 moderate non-polynomial quartic + sinusoidal stripes (D3 ablation)."""
    print("[Regime 1] Running N=30 Moderate Non-Polynomial Quartic + Sinusoidal (Direction 3)...", flush=True)
    keys = ("input", "pure_course", "v2_course", "iq1_course", "pnp3_course", "v2_unet", "pnp3_unet")
    ps = {k: [] for k in keys}
    ss = {k: [] for k in keys}
    t_v2, t_pnp = [], []
    iters_list = []
    rows = []
    example_vis = None

    for i, (sid, clean) in enumerate(v2_scenes):
        noise, _ = stimuli(clean.shape, 96000 + i, 0)
        stripe = make_nonpoly_stripe(clean.shape, 20261210 + i, "moderate_quartic")
        obs, _ = encode(compose(clean, noise, stripe, 25, True), 75, 2)

        x_pure = infer(course_b, tensor_features(input_array(obs)))

        t0 = time.perf_counter()
        f_v2, _, _ = estimate_demod_chromatic_cubic(obs, min_rank2_ratio=0.06, enable_demod=True)
        x_v2_c = infer(course_d, tensor_features(input_array(f_v2)))
        ms_v2 = (time.perf_counter() - t0) * 1000.0
        t_v2.append(ms_v2)
        x_v2_u = infer(unet_d, tensor_features(input_array(f_v2)))

        x_iq1_c, _ = restore_pnp_varpro(obs, course_d, min_rank2_ratio=0.06, n_iters=1)

        t1 = time.perf_counter()
        x_pnp_c, inf_c = restore_pnp_varpro(obs, course_d, min_rank2_ratio=0.06, n_iters=3)
        ms_pnp = (time.perf_counter() - t1) * 1000.0
        t_pnp.append(ms_pnp)
        iters_list.append(inf_c["iters_applied"])

        x_pnp_u, _ = restore_pnp_varpro(obs, unet_d, min_rank2_ratio=0.06, n_iters=3)

        rec = dict(
            index=i,
            scene_id=sid,
            iters_applied=int(inf_c["iters_applied"]),
            v2_ms=round(ms_v2, 2),
            pnp3_ms=round(ms_pnp, 2),
            scores={},
        )
        for k, arr in (
            ("input", obs),
            ("pure_course", x_pure),
            ("v2_course", x_v2_c),
            ("iq1_course", x_iq1_c),
            ("pnp3_course", x_pnp_c),
            ("v2_unet", x_v2_u),
            ("pnp3_unet", x_pnp_u),
        ):
            pv = psnr_f(arr, clean)
            sv = ssim_f(arr, clean)
            ps[k].append(pv)
            ss[k].append(sv)
            rec["scores"][k] = dict(psnr=round(pv, 4), ssim=round(sv, 5))
        rec["delta_pnp3_minus_v2_course"] = round(rec["scores"]["pnp3_course"]["psnr"] - rec["scores"]["v2_course"]["psnr"], 4)
        rec["delta_pnp3_minus_v2_unet"] = round(rec["scores"]["pnp3_unet"]["psnr"] - rec["scores"]["v2_unet"]["psnr"], 4)
        rows.append(rec)

        if i == 0:
            example_vis = dict(sid=sid, clean=clean, obs=obs, v2=x_v2_c, pnp=x_pnp_c)

    g_c, ci_c = boot_ci([a - b for a, b in zip(ps["pnp3_course"], ps["v2_course"])])
    g_iq, ci_iq = boot_ci([a - b for a, b in zip(ps["iq1_course"], ps["v2_course"])])
    g_cl, ci_cl = boot_ci([a - b for a, b in zip(ps["pnp3_course"], ps["iq1_course"])])
    g_u, ci_u = boot_ci([a - b for a, b in zip(ps["pnp3_unet"], ps["v2_unet"])])
    wins_c = sum(1 for a, b in zip(ps["pnp3_course"], ps["v2_course"]) if a > b)
    wins_u = sum(1 for a, b in zip(ps["pnp3_unet"], ps["v2_unet"]) if a > b)

    res = dict(
        scenes=len(v2_scenes),
        means={k: dict(psnr=round(float(np.mean(ps[k])), 3), ssim=round(float(np.mean(ss[k])), 4)) for k in keys},
        wins_pnp_over_v2=dict(course=wins_c, unet=wins_u),
        mean_iters_applied=round(float(np.mean(iters_list)), 2),
        timing_ms=dict(
            v2_mean=round(float(np.mean(t_v2)), 1),
            v2_p95=round(float(np.percentile(t_v2, 95)), 1),
            pnp3_mean=round(float(np.mean(t_pnp)), 1),
            pnp3_p95=round(float(np.percentile(t_pnp, 95)), 1),
        ),
        contrasts=dict(
            pnp3_minus_v2_course=dict(mean=round(g_c, 3), ci95=[round(x, 3) for x in ci_c]),
            iq1_minus_v2_course=dict(mean=round(g_iq, 3), ci95=[round(x, 3) for x in ci_iq]),
            pnp3_minus_iq1_course=dict(mean=round(g_cl, 3), ci95=[round(x, 3) for x in ci_cl]),
            pnp3_minus_v2_unet=dict(mean=round(g_u, 3), ci95=[round(x, 3) for x in ci_u]),
        ),
    )
    print(
        f"  [R1 N=30] V2_c={res['means']['v2_course']['psnr']:.2f} -> IQ1={res['means']['iq1_course']['psnr']:.2f} "
        f"-> PnP3_c={res['means']['pnp3_course']['psnr']:.2f} ({g_c:+.3f} dB, CI {res['contrasts']['pnp3_minus_v2_course']['ci95']}, wins={wins_c}/30) "
        f"| UNet: {res['means']['v2_unet']['psnr']:.2f} -> {res['means']['pnp3_unet']['psnr']:.2f} ({g_u:+.3f} dB, wins={wins_u}/30)",
        flush=True,
    )
    return res, rows, example_vis


def run_regime2_tiled_curved(v2_scenes, course_b, course_d, unet_d):
    """Regime 2: N=30 strong non-polynomial curved moire where global V2 fails (D2 + D2/D3)."""
    print("[Regime 2] Running N=30 Strong Non-Polynomial Curved Moire (Direction 2)...", flush=True)
    keys = ("input", "pure_course", "v2_course", "tiled_const_course", "tiled_iq_course", "v2_unet", "tiled_iq_unet")
    ps = {k: [] for k in keys}
    ss = {k: [] for k in keys}
    t_tiled = []
    v2_det = 0
    tiled_det = 0
    rows = []
    example_vis = None

    for i, (sid, clean) in enumerate(v2_scenes):
        noise, _ = stimuli(clean.shape, 97000 + i, 0)
        stripe = make_nonpoly_stripe(clean.shape, 20261220 + i, "strong_curved")
        obs, _ = encode(compose(clean, noise, stripe, 25, True), 75, 2)

        x_pure = infer(course_b, tensor_features(input_array(obs)))

        f_v2, pk_v2, _ = estimate_demod_chromatic_cubic(obs, min_rank2_ratio=0.06, enable_demod=True)
        if pk_v2:
            v2_det += 1
        x_v2_c = infer(course_d, tensor_features(input_array(f_v2)))
        x_v2_u = infer(unet_d, tensor_features(input_array(f_v2)))

        f_tc, _ = estimate_tiled_curved_chromatic(obs, tile=128, stride=64, min_rank2_ratio=0.10, enable_iq=False)
        x_tc = infer(course_d, tensor_features(input_array(f_tc)))

        t0 = time.perf_counter()
        f_tiq, inf_t = estimate_tiled_curved_chromatic(obs, tile=128, stride=64, min_rank2_ratio=0.10, enable_iq=True)
        x_tiq_c = infer(course_d, tensor_features(input_array(f_tiq)))
        ms_tiled = (time.perf_counter() - t0) * 1000.0
        t_tiled.append(ms_tiled)
        if inf_t["accepted"]:
            tiled_det += 1
        x_tiq_u = infer(unet_d, tensor_features(input_array(f_tiq)))

        rec = dict(
            index=i,
            scene_id=sid,
            v2_detected=bool(pk_v2),
            tiled_detected=bool(inf_t["accepted"]),
            active_tiles=int(inf_t.get("active_tiles", 0)),
            total_tiles=int(inf_t.get("total_tiles", 0)),
            tiled_iq_ms=round(ms_tiled, 2),
            scores={},
        )
        for k, arr in (
            ("input", obs),
            ("pure_course", x_pure),
            ("v2_course", x_v2_c),
            ("tiled_const_course", x_tc),
            ("tiled_iq_course", x_tiq_c),
            ("v2_unet", x_v2_u),
            ("tiled_iq_unet", x_tiq_u),
        ):
            pv = psnr_f(arr, clean)
            sv = ssim_f(arr, clean)
            ps[k].append(pv)
            ss[k].append(sv)
            rec["scores"][k] = dict(psnr=round(pv, 4), ssim=round(sv, 5))
        rec["delta_tiled_iq_minus_v2_course"] = round(rec["scores"]["tiled_iq_course"]["psnr"] - rec["scores"]["v2_course"]["psnr"], 4)
        rec["delta_tiled_iq_minus_v2_unet"] = round(rec["scores"]["tiled_iq_unet"]["psnr"] - rec["scores"]["v2_unet"]["psnr"], 4)
        rows.append(rec)

        if i == 5:
            example_vis = dict(sid=sid, clean=clean, obs=obs, v2=x_v2_c, tiled=x_tiq_c)

    g_c, ci_c = boot_ci([a - b for a, b in zip(ps["tiled_iq_course"], ps["v2_course"])])
    g_iq, ci_iq = boot_ci([a - b for a, b in zip(ps["tiled_iq_course"], ps["tiled_const_course"])])
    g_u, ci_u = boot_ci([a - b for a, b in zip(ps["tiled_iq_unet"], ps["v2_unet"])])
    wins_c = sum(1 for a, b in zip(ps["tiled_iq_course"], ps["v2_course"]) if a > b)
    wins_u = sum(1 for a, b in zip(ps["tiled_iq_unet"], ps["v2_unet"]) if a > b)

    worst_row = min(rows, key=lambda r: r["delta_tiled_iq_minus_v2_course"])
    res = dict(
        scenes=len(v2_scenes),
        global_v2_detected=v2_det,
        tiled_detected=tiled_det,
        means={k: dict(psnr=round(float(np.mean(ps[k])), 3), ssim=round(float(np.mean(ss[k])), 4)) for k in keys},
        wins_tiled_over_v2=dict(course=wins_c, unet=wins_u),
        timing_ms=dict(
            tiled_iq_mean=round(float(np.mean(t_tiled)), 1),
            tiled_iq_p95=round(float(np.percentile(t_tiled, 95)), 1),
        ),
        worst_case_course=dict(
            scene_id=worst_row["scene_id"],
            v2_psnr=worst_row["scores"]["v2_course"]["psnr"],
            tiled_iq_psnr=worst_row["scores"]["tiled_iq_course"]["psnr"],
            delta=worst_row["delta_tiled_iq_minus_v2_course"],
            active_tiles=worst_row["active_tiles"],
            total_tiles=worst_row["total_tiles"],
        ),
        contrasts=dict(
            tiled_iq_minus_v2_course=dict(mean=round(g_c, 3), ci95=[round(x, 3) for x in ci_c]),
            tiled_iq_minus_tiled_const_course=dict(mean=round(g_iq, 3), ci95=[round(x, 3) for x in ci_iq]),
            tiled_iq_minus_v2_unet=dict(mean=round(g_u, 3), ci95=[round(x, 3) for x in ci_u]),
        ),
    )
    print(
        f"  [R2 N=30] det: V2={v2_det}/30 -> Tiled={tiled_det}/30 | Course: V2={res['means']['v2_course']['psnr']:.2f} "
        f"-> TiledConst={res['means']['tiled_const_course']['psnr']:.2f} -> TiledIQ={res['means']['tiled_iq_course']['psnr']:.2f} "
        f"({g_c:+.3f} dB, CI {res['contrasts']['tiled_iq_minus_v2_course']['ci95']}, wins={wins_c}/30, worst={worst_row['scene_id']} {worst_row['delta_tiled_iq_minus_v2_course']:+.2f} dB) "
        f"| Tiled mean/p95={res['timing_ms']['tiled_iq_mean']:.0f}/{res['timing_ms']['tiled_iq_p95']:.0f} ms",
        flush=True,
    )
    return res, rows, example_vis


def run_regime3_controls(v2_scenes, course_d):
    """Regime 3: Classic textures (8) + Urban negative controls (6) + ALL 30 clean V2 scenes (N=44)."""
    print("[Regime 3] Running Full Negative Control & Clean-Image Safety Audit (N=44)...", flush=True)
    rows = []

    def _eval_ctrl(group: str, sid: str, clean: np.ndarray, obs: np.ndarray):
        f_v2, pk_v2, _ = estimate_demod_chromatic_cubic(obs, min_rank2_ratio=0.06, enable_demod=True)
        x_v2 = infer(course_d, tensor_features(input_array(f_v2)))

        out_t, inf_t = estimate_tiled_curved_chromatic(obs, tile=128, stride=64, min_rank2_ratio=0.10, enable_iq=True)
        x_uni, inf_p = restore_pnp_varpro(obs, course_d, min_rank2_ratio=0.06, n_iters=3, enable_tiled_fallback=True)

        diff_t = obs.astype(np.float64) - out_t.astype(np.float64)
        mae_255 = float(np.mean(np.abs(diff_t))) * 255.0
        p_v2 = psnr_f(x_v2, clean)
        p_uni = psnr_f(x_uni, clean)
        rows.append(dict(
            group=group,
            scene_id=sid,
            v2_detected=bool(pk_v2),
            tiled_detected=bool(inf_t["accepted"]),
            unified_mode=str(inf_p["mode"]),
            unified_detected=bool(inf_p["mode"] != "bypass"),
            active_tiles=int(inf_t.get("active_tiles", 0)),
            total_tiles=int(inf_t.get("total_tiles", 0)),
            tiled_mae_255=round(mae_255, 4),
            v2_psnr=round(p_v2, 4),
            unified_psnr=round(p_uni, 4),
            delta_unified_minus_v2=round(p_uni - p_v2, 4),
        ))

    for i, item in enumerate(TEXTURES):
        name, fn = item if isinstance(item, tuple) else (str(item), TEXTURES[item])
        clean = fn() if callable(fn) else center_crop_256(Path(fn), 256)
        if clean.ndim == 2:
            clean = np.repeat(clean[:, :, None], 3, axis=2)
        clean = clean.astype(np.float32)
        noise, _ = stimuli(clean.shape, 81000 + i, 0)
        obs, _ = encode(compose(clean, noise, np.zeros_like(clean), 15, False), 75, 2)
        _eval_ctrl("classic", name, clean, obs)

    v1_man = json.loads((ROOT / "data/external_benchmarks/manifest.json").read_text(encoding="utf-8"))
    for i, r in enumerate(v1_man["splits"]["urban_negative_controls"]):
        clean = center_crop_256(ROOT / r["path"], 256)
        noise, _ = stimuli(clean.shape, 82000 + i, 0)
        obs, _ = encode(compose(clean, noise, np.zeros_like(clean), 15, False), 75, 2)
        _eval_ctrl("urban", r["name"], clean, obs)

    for i, (sid, clean) in enumerate(v2_scenes):
        noise, _ = stimuli(clean.shape, 83000 + i, 0)
        obs, _ = encode(compose(clean, noise, np.zeros_like(clean), 25, False), 75, 2)
        _eval_ctrl("clean_v2", sid, clean, obs)

    classic = [r for r in rows if r["group"] == "classic"]
    urban = [r for r in rows if r["group"] == "urban"]
    clean_v2 = [r for r in rows if r["group"] == "clean_v2"]
    fp_details = [
        dict(
            group=r["group"],
            scene_id=r["scene_id"],
            unified_mode=r["unified_mode"],
            active_tiles=r["active_tiles"],
            total_tiles=r["total_tiles"],
            tiled_mae_255=r["tiled_mae_255"],
            delta_unified_minus_v2=r["delta_unified_minus_v2"],
        )
        for r in rows
        if r["unified_detected"] or r["tiled_detected"]
    ]
    res = dict(
        total_controls=len(rows),
        classic_n=len(classic),
        classic_fp_tiled=sum(int(r["tiled_detected"]) for r in classic),
        classic_fp_unified=sum(int(r["unified_detected"]) for r in classic),
        urban_n=len(urban),
        urban_fp_tiled=sum(int(r["tiled_detected"]) for r in urban),
        urban_fp_unified=sum(int(r["unified_detected"]) for r in urban),
        clean_v2_n=len(clean_v2),
        clean_v2_fp_tiled=sum(int(r["tiled_detected"]) for r in clean_v2),
        clean_v2_fp_unified=sum(int(r["unified_detected"]) for r in clean_v2),
        clean_v2_mean_delta_vs_v2=round(float(np.mean([r["delta_unified_minus_v2"] for r in clean_v2])), 4),
        clean_v2_worst_delta_vs_v2=round(float(min(r["delta_unified_minus_v2"] for r in clean_v2)), 4),
        triggered_details=fp_details,
    )
    print(
        f"  [R3 N=44] Classic FP: {res['classic_fp_unified']}/{res['classic_n']} | "
        f"Urban FP: {res['urban_fp_unified']}/{res['urban_n']} | "
        f"Clean V2 FP: {res['clean_v2_fp_unified']}/{res['clean_v2_n']} "
        f"(mean delta vs V2: {res['clean_v2_mean_delta_vs_v2']:+.4f} dB, worst: {res['clean_v2_worst_delta_vs_v2']:+.4f} dB)",
        flush=True,
    )
    return res, rows


def run_regime4_v2_cv_regression(v2_scenes, course_d):
    """Regime 4: Zero-regression check on standard V2 3rd-order variable-amplitude CV stripes (N=30)."""
    print("[Regime 4] Running N=30 Standard V2 CV Zero-Regression Check...", flush=True)
    ps_v2, ps_uni = [], []
    ss_v2, ss_uni = [], []
    rows = []

    for i, (sid, clean) in enumerate(v2_scenes):
        noise, stim = stimuli(clean.shape, 60000 + i, 0)
        stripe, _ = stim["CV"]
        obs, _ = encode(compose(clean, noise, stripe, 25, True), 75, 2)

        f_v2, pk_v2, _ = estimate_demod_chromatic_cubic(obs, min_rank2_ratio=0.06, enable_demod=True)
        x_v2 = infer(course_d, tensor_features(input_array(f_v2)))

        x_uni, inf_u = restore_pnp_varpro(obs, course_d, min_rank2_ratio=0.06, n_iters=3, enable_tiled_fallback=True)

        pv2, sv2 = psnr_f(x_v2, clean), ssim_f(x_v2, clean)
        puni, suni = psnr_f(x_uni, clean), ssim_f(x_uni, clean)
        ps_v2.append(pv2)
        ss_v2.append(sv2)
        ps_uni.append(puni)
        ss_uni.append(suni)
        rows.append(dict(
            index=i,
            scene_id=sid,
            v2_peaks=len(pk_v2),
            unified_mode=str(inf_u["mode"]),
            iters_applied=int(inf_u.get("iters_applied", 0)),
            v2_psnr=round(pv2, 4),
            v2_ssim=round(sv2, 5),
            unified_psnr=round(puni, 4),
            unified_ssim=round(suni, 5),
            delta_unified_minus_v2=round(puni - pv2, 4),
        ))

    g, ci = boot_ci([a - b for a, b in zip(ps_uni, ps_v2)])
    wins = sum(1 for a, b in zip(ps_uni, ps_v2) if a > b + 1e-6)
    losses = sum(1 for a, b in zip(ps_uni, ps_v2) if a < b - 1e-6)
    worst = min(rows, key=lambda r: r["delta_unified_minus_v2"])
    res = dict(
        scenes=len(v2_scenes),
        v2_course=dict(psnr=round(float(np.mean(ps_v2)), 3), ssim=round(float(np.mean(ss_v2)), 4)),
        unified_pnp_course=dict(psnr=round(float(np.mean(ps_uni)), 3), ssim=round(float(np.mean(ss_uni)), 4)),
        unified_minus_v2=dict(mean=round(g, 3), ci95=[round(x, 3) for x in ci]),
        wins=wins,
        losses=losses,
        ties=len(v2_scenes) - wins - losses,
        worst_delta=dict(scene_id=worst["scene_id"], delta=worst["delta_unified_minus_v2"]),
    )
    print(
        f"  [R4 Standard V2 CV N=30] V2={res['v2_course']['psnr']:.2f} -> Unified PnP={res['unified_pnp_course']['psnr']:.2f} "
        f"({g:+.3f} dB, CI {res['unified_minus_v2']['ci95']}, wins={wins}/30, worst={worst['scene_id']} {worst['delta_unified_minus_v2']:+.2f} dB)",
        flush=True,
    )
    return res, rows


def build_fig10(r1, r2, r3, vis1, vis2):
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.2,
    })
    fig = plt.figure(figsize=(15.0, 7.6), layout="constrained")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0])

    ax_bar1 = fig.add_subplot(gs[0, 0:2])
    labels1 = ["纯 CourseCNN", "全局 V2\n(实标量锁相)", "方向3 消融\n(1步 复I/Q)", "方向3 闭环\n(3步 PnP-IQ)", "UNet + 全局V2", "UNet + 方向3\n(PnP-IQ)"]
    vals1 = [
        r1["means"]["pure_course"]["psnr"],
        r1["means"]["v2_course"]["psnr"],
        r1["means"]["iq1_course"]["psnr"],
        r1["means"]["pnp3_course"]["psnr"],
        r1["means"]["v2_unet"]["psnr"],
        r1["means"]["pnp3_unet"]["psnr"],
    ]
    cols1 = ["#95a5a6", "#5c7a99", "#4a9d8f", "#1b6b56", "#6c8ebf", "#2a528a"]
    bars1 = ax_bar1.bar(np.arange(len(labels1)), vals1, color=cols1, width=0.58)
    for b in bars1:
        ax_bar1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8.3)
    ax_bar1.set_xticks(np.arange(len(labels1)))
    ax_bar1.set_xticklabels(labels1, fontsize=8.3)
    ax_bar1.set_ylim(min(vals1) - 1.5, max(vals1) + 1.0)
    ax_bar1.set_ylabel("平均 RGB PSNR (dB)")
    g1 = r1["contrasts"]["pnp3_minus_v2_course"]["mean"]
    ax_bar1.set_title(f"(a) 方向 3：中度非多项式四阶弯曲条纹 (N=30, PnP-IQ 相对 V2 {g1:+.2f} dB, {r1['wins_pnp_over_v2']['course']}/30 胜)", fontsize=9.8)
    ax_bar1.grid(axis="y", alpha=0.25)

    ax_bar2 = fig.add_subplot(gs[0, 2:4])
    labels2 = ["纯 CourseCNN", "全局 V2\n(强弯曲失效)", "方向2 分块\n(常幅 Rank-2)", "方向2+3 融合\n(分块+复I/Q)", "UNet + 全局V2", "UNet + 方向2+3"]
    vals2 = [
        r2["means"]["pure_course"]["psnr"],
        r2["means"]["v2_course"]["psnr"],
        r2["means"]["tiled_const_course"]["psnr"],
        r2["means"]["tiled_iq_course"]["psnr"],
        r2["means"]["v2_unet"]["psnr"],
        r2["means"]["tiled_iq_unet"]["psnr"],
    ]
    cols2 = ["#95a5a6", "#7f8c8d", "#4a9d8f", "#1b6b56", "#6c8ebf", "#2a528a"]
    bars2 = ax_bar2.bar(np.arange(len(labels2)), vals2, color=cols2, width=0.58)
    for b in bars2:
        ax_bar2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8.3)
    ax_bar2.set_xticks(np.arange(len(labels2)))
    ax_bar2.set_xticklabels(labels2, fontsize=8.3)
    ax_bar2.set_ylim(min(vals2) - 1.5, max(vals2) + 1.0)
    ax_bar2.set_ylabel("平均 RGB PSNR (dB)")
    g2 = r2["contrasts"]["tiled_iq_minus_v2_course"]["mean"]
    ax_bar2.set_title(f"(b) 方向 2：强非多项式弯曲莫尔纹 (N=30, 检出 {r2['global_v2_detected']}→{r2['tiled_detected']}/30, {g2:+.2f} dB, 经典误检 {r3['classic_fp_tiled']}/8)", fontsize=9.8)
    ax_bar2.grid(axis="y", alpha=0.25)

    vis_panels = [
        (vis2["obs"],   f"强弯曲非多项式莫尔纹输入\nPSNR={psnr_f(vis2['obs'], vis2['clean']):.2f} dB"),
        (vis2["v2"],    f"全局 V2（强曲率失锁 bypass）\nPSNR={psnr_f(vis2['v2'], vis2['clean']):.2f} dB"),
        (vis2["tiled"], f"方向 2+3（分块局部 Rank-2 + 复 I/Q）\nPSNR={psnr_f(vis2['tiled'], vis2['clean']):.2f} dB ({psnr_f(vis2['tiled'], vis2['clean'])-psnr_f(vis2['v2'], vis2['clean']):+.2f} dB)"),
        (vis2["clean"], f"参考真值 ({vis2['sid']})\n经典负对照 {r3['classic_fp_unified']}/{r3['classic_n']} · 洁净V2 {r3['clean_v2_fp_unified']}/{r3['clean_v2_n']}"),
    ]
    for col, (im, ttl) in enumerate(vis_panels):
        ax = fig.add_subplot(gs[1, col])
        ax.imshow(np.clip(im, 0, 1))
        ax.set_title(ttl, fontsize=9.2)
        ax.axis("off")

    out_fig = EXT / "fig10_direction23_curved_pnp.png"
    fig.savefig(out_fig, dpi=210)
    plt.close(fig)
    print(f"Saved {out_fig}", flush=True)
    return out_fig


def main():
    torch.set_num_threads(4)
    v2_scenes = load_v2_scenes()
    course_b = load_arm("B", 511)
    course_d = load_arm("D", 511)
    unet_d = load_unet_arm("D", 511)

    def _dump(name, obj):
        (OUT / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

    peak_rss_mib()  # fail fast before the long run if the memory probe is broken
    r1, rows1, vis1 = run_regime1_pnp_iq(v2_scenes, course_b, course_d, unet_d)
    _dump("regime1_pnp_iq.json", rows1)
    r2, rows2, vis2 = run_regime2_tiled_curved(v2_scenes, course_b, course_d, unet_d)
    _dump("regime2_tiled_curved.json", rows2)
    r3, rows3 = run_regime3_controls(v2_scenes, course_d)
    _dump("regime3_controls.json", rows3)
    r4, rows4 = run_regime4_v2_cv_regression(v2_scenes, course_d)
    _dump("regime4_v2_cv_regression.json", rows4)

    summary = dict(
        regime1_pnp_iq=r1,
        regime2_tiled_curved=r2,
        regime3_controls=r3,
        regime4_v2_cv_regression=r4,
        environment=dict(
            torch_threads=4,
            process_peak_rss_mib=peak_rss_mib(),
        ),
    )
    summary_p = OUT / "summary.json"
    summary_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    fig_p = build_fig10(r1, r2, r3, vis1, vis2)

    lock_sources = [
        "curved_local_varpro.py",
        "pnp_varpro.py",
        "run_direction23_study.py",
        "restore_rank2.py",
    ]
    lock_inputs = [
        "data/external_v2/manifest.json",
        "data/external_benchmarks/manifest.json",
        "results/factorial/D_511.pt",
        "results/factorial/B_511.pt",
        "results/paper_extension/unet_jpeg/D_unet_511.pt",
    ]
    lock_outputs = [
        "results/paper_extension/direction23/regime1_pnp_iq.json",
        "results/paper_extension/direction23/regime2_tiled_curved.json",
        "results/paper_extension/direction23/regime3_controls.json",
        "results/paper_extension/direction23/regime4_v2_cv_regression.json",
        "results/paper_extension/direction23/summary.json",
        "results/paper_extension/fig10_direction23_curved_pnp.png",
    ]
    protocol = dict(
        version="direction23_v1_locked",
        torch_threads=4,
        seeds=dict(backbone=511, regime1_noise_base=96000, regime1_stripe_base=20261210,
                   regime2_noise_base=97000, regime2_stripe_base=20261220,
                   regime3_bases=[81000, 82000, 83000], regime4_v2_base=60000),
        code_sha256={rel: sha256_file(ROOT / rel) for rel in lock_sources},
        input_sha256={rel: sha256_file(ROOT / rel) for rel in lock_inputs},
        output_sha256={rel: sha256_file(ROOT / rel) for rel in lock_outputs},
    )
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Direction 2 & 3 full 30-scene + 44-control + V2-CV regression study complete (Peak RSS {summary['environment']['process_peak_rss_mib']} MiB).", flush=True)


if __name__ == "__main__":
    main()
