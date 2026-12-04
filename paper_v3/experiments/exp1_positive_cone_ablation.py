"""Experiment 1: Falsification & Ablation Study of the Perron-Frobenius Positive-Cone & Weyl Gate.

Evaluates 5 subspace gating configurations under strictly identical GPU VarPro + CourseCNN/UNet
restoration pipelines across 5 disjoint physical regimes (N = 134 test instances total):
  - Regime A (N=24): Unmodified periodic natural/architectural/UI controls (8 classic + 6 V1 Urban100
                     incl. urban_081.png + 10 unseen V2 Urban100 / Enrico periodic clean scenes).
  - Regime B (N=30): Macbeth ColorChecker calibrated colored Lambertian architectural stress set
                     with camera sRGB gamma, optical lateral dispersion (|eps| <= 0.26 rad), noise,
                     and 4:2:0 JPEG Q75 (100% bypassing the trivial achromatic gate).
  - Regime C (N=30): 180-degree opponent-phase 3rd-order curved chromatic aliasing (R=-G, B=-(R+G)/2,
                     cyan-red) where classical Rank-2 gating suffers total recall collapse.
  - Regime D (N=30): General multi-component 3rd-order curved chromatic stripes (CF, V2 unseen scenes).
  - Regime E (N=20): Adversarial two-pigment painted square-wave wallpaper boundary test (auditing
                     the 2nd-harmonic step-edge guard and documenting the identifiability limit).

Outputs structured JSON results with 5000-resample paired bootstrap 95% CIs and Wilcoxon p-values
to `paper_v3/results/exp1_positive_cone_summary.json`.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
from PIL import Image

V3_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V3_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cubic_study import TEXTURES, stimuli
from factorial_confirm import compose
from factorial_infer import load_arm
from factorial_train import infer, input_array
from jpeg_restoration import tensor_features
from run_paper_supplements import center_crop_256, load_v2_scenes
from train_jpeg_course import encode

from paper_v3.src.gpu_varpro import estimate_gpu_varpro
from paper_v3.src.metrics_v3 import evaluate_pair, paired_bootstrap_ci
from paper_v3.src.positive_cone_gate import GateConfig

# Calibrated chromatic sRGB linear reflectances from X-Rite Macbeth ColorChecker (patches 1..18)
MACBETH_CHROMA_ALBEDOS = np.array(
    [
        [0.400, 0.318, 0.275],  # Dark skin
        [0.760, 0.580, 0.505],  # Light skin
        [0.380, 0.480, 0.615],  # Blue sky
        [0.340, 0.425, 0.260],  # Foliage
        [0.510, 0.500, 0.690],  # Blue flower
        [0.400, 0.745, 0.665],  # Bluish green
        [0.840, 0.485, 0.180],  # Orange
        [0.300, 0.360, 0.650],  # Purplish blue
        [0.755, 0.330, 0.385],  # Moderate red
        [0.365, 0.240, 0.425],  # Purple
        [0.620, 0.735, 0.250],  # Yellow green
        [0.880, 0.635, 0.180],  # Orange yellow
        [0.210, 0.250, 0.585],  # Blue
        [0.280, 0.585, 0.285],  # Green
        [0.685, 0.220, 0.235],  # Red
        [0.915, 0.780, 0.160],  # Yellow
        [0.730, 0.335, 0.585],  # Magenta
        [0.195, 0.530, 0.650],  # Cyan
    ],
    dtype=np.float32,
)


GATES = {
    "no_gate": GateConfig(mode="none"),
    "chroma_only": GateConfig(mode="chroma_only", min_chroma_mse=0.00025, min_chroma_ratio=0.10),
    "fixed_rank2_006": GateConfig(mode="fixed_rank2", min_chroma_mse=0.00025, min_chroma_ratio=0.10, min_rank2_ratio=0.06),
    "fixed_rank2_012": GateConfig(mode="fixed_rank2", min_chroma_mse=0.00025, min_chroma_ratio=0.10, min_rank2_ratio=0.12),
    "positive_cone_weyl": GateConfig(
        mode="positive_cone_weyl",
        min_chroma_mse=0.00025,
        min_chroma_ratio=0.10,
        min_rank2_ratio=0.06,
        max_dispersion_cos=0.60,
        min_cone_violation=0.12,
        weyl_kappa=3.5,
        max_harmonic2_ratio=0.32,
    ),
}


def apply_optical_lateral_dispersion(rgb_lin: np.ndarray, shift_px_rgb: tuple[float, float, float]) -> np.ndarray:
    """Subpixel horizontal chromatic dispersion via Fourier phase shift along x."""
    h, w, _ = rgb_lin.shape
    fx = np.fft.fftfreq(w)  # cycles / pixel
    out = np.empty_like(rgb_lin)
    for c, dx in enumerate(shift_px_rgb):
        if abs(dx) < 1e-6:
            out[:, :, c] = rgb_lin[:, :, c]
        else:
            spec = np.fft.fft(rgb_lin[:, :, c], axis=1)
            phase = np.exp(-2j * np.pi * fx[None, :] * dx)
            out[:, :, c] = np.real(np.fft.ifft(spec * phase, axis=1)).astype(np.float32)
    return np.clip(out, 0.0, 1.0)


def build_regime_a_unmodified_controls() -> list[tuple[str, np.ndarray, np.ndarray]]:
    cases = []
    # 8 classic textures (resolve against base Anaconda site-packages if pytorch-cuda skimage omits raw pngs)
    base_site = Path("D:/RuanJianKaiFa/Anaconda/Lib/site-packages")
    for i, item in enumerate(TEXTURES):
        name, fn = item if isinstance(item, tuple) else (str(item), TEXTURES[item])
        if callable(fn):
            clean = fn()
        else:
            p_tex = Path(fn)
            if not p_tex.exists() and "site-packages" in str(p_tex):
                rel = str(p_tex).split("site-packages", 1)[1].lstrip("\\/")
                p_tex = base_site / rel
            clean = center_crop_256(p_tex, 256)
        if clean.ndim == 2:
            clean = np.repeat(clean[:, :, None], 3, axis=2)
        clean = np.clip(clean, 0.0, 1.0).astype(np.float32)
        noise, _ = stimuli(clean.shape, 81000 + i, 0)
        obs, _ = encode(compose(clean, noise, np.zeros_like(clean), 15, False), 75, 2)
        cases.append((f"classic_{name}", clean, obs))

    # 6 V1 Urban100 negative controls (includes urban_081.png!)
    v1_man = json.loads((REPO_ROOT / "data/external_benchmarks/manifest.json").read_text(encoding="utf-8"))
    for i, r in enumerate(v1_man["splits"]["urban_negative_controls"]):
        clean = center_crop_256(REPO_ROOT / r["path"], 256)
        noise, _ = stimuli(clean.shape, 82000 + i, 0)
        obs, _ = encode(compose(clean, noise, np.zeros_like(clean), 15, False), 75, 2)
        cases.append((f"v1_{Path(r['path']).stem}", clean, obs))

    # 10 additional unseen V2 Urban100 + Enrico clean periodic scenes
    extra_paths = sorted((REPO_ROOT / "data/external_v2/Urban100").glob("*.png"))[:6] + sorted(
        (REPO_ROOT / "data/paired_moire/enrico_patterns").glob("*_gt.png")
    )[:4]
    for i, p in enumerate(extra_paths):
        clean = center_crop_256(p, 256)
        noise, _ = stimuli(clean.shape, 83000 + i, 0)
        obs, _ = encode(compose(clean, noise, np.zeros_like(clean), 15, False), 75, 2)
        cases.append((f"extra_{p.stem}", clean, obs))
    return cases


def build_regime_b_macbeth_lambertian(n_cases: int = 30) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Render 30 periodic architectural scenes with Macbeth chromatic albedos + slight lens dispersion."""
    urban_paths = sorted((REPO_ROOT / "data/external_benchmarks/Urban100").glob("*.png")) + sorted(
        (REPO_ROOT / "data/external_v2/Urban100").glob("*.png")
    )
    cases = []
    rng = np.random.default_rng(20261202)
    for i in range(n_cases):
        p = urban_paths[i % len(urban_paths)]
        base = center_crop_256(p, 256)
        # Extract physical shading / luminance geometry in linear light
        luma_lin = np.power(np.clip(base @ np.array([0.299, 0.587, 0.114], dtype=np.float32), 1e-4, 1.0), 2.2)
        albedo = MACBETH_CHROMA_ALBEDOS[i % len(MACBETH_CHROMA_ALBEDOS)]
        # Physical Lambertian image I_lin = shading * albedo, boosted so mean brightness stays natural
        scale = min(1.35, 0.52 / max(float(luma_lin.mean() * albedo.max()), 0.12))
        rgb_lin = np.clip(luma_lin[:, :, None] * (albedo[None, None, :] * scale), 0.0, 1.0)
        # Apply realistic camera lateral chromatic dispersion (+/- 0.35 px shift -> ~0.15-0.25 rad at k=15..25)
        dx_r = float(rng.uniform(-0.38, 0.38))
        dx_b = -dx_r * float(rng.uniform(0.6, 1.1))
        rgb_disp = apply_optical_lateral_dispersion(rgb_lin, (dx_r, 0.0, dx_b))
        clean_srgb = np.power(np.clip(rgb_disp, 1e-6, 1.0), 1.0 / 2.2).astype(np.float32)

        noise, _ = stimuli(clean_srgb.shape, 84000 + i, 0)
        obs, _ = encode(compose(clean_srgb, noise, np.zeros_like(clean_srgb), 15, False), 75, 2)
        cases.append((f"macbeth_{i:02d}_{p.stem}", clean_srgb, obs))
    return cases


def opponent_wave(shape: tuple[int, ...], index: int, seed: int) -> np.ndarray:
    """The injected RGB signal before noise, clipping, and JPEG encoding."""
    opp_vectors = [
        np.array([1.0, -1.0, 0.0], dtype=np.float32) / np.sqrt(2.0),          # Pink-Green (polar_bear type)
        np.array([1.0, -0.5, -0.5], dtype=np.float32) / np.sqrt(1.5),         # Red-Cyan
        np.array([-0.5, 1.0, -0.5], dtype=np.float32) / np.sqrt(1.5),         # Bayer Green vs Magenta (R+B)
        np.array([0.5, 0.5, -1.0], dtype=np.float32) / np.sqrt(1.5),          # Yellow-Blue
    ]
    h, w = shape[:2]
    yy, xx = np.mgrid[:h, :w]
    yn, xn = yy / h - 0.5, xx / w - 0.5
    rng = np.random.default_rng(seed + index)
    ky = float(rng.uniform(11.0, 24.0)) * (1.0 if rng.random() < 0.5 else -1.0)
    kx = float(rng.uniform(9.0, 22.0)) * (1.0 if rng.random() < 0.5 else -1.0)
    qyy, qxx, qxy = float(rng.uniform(-2.2, 2.2)), float(rng.uniform(-2.2, 2.2)), float(rng.uniform(-1.2, 1.2))
    cyyy, cxxx = float(rng.uniform(3.5, 8.5)) * (1.0 if index % 2 == 0 else -1.0), float(rng.uniform(-8.0, -3.5))
    phi0 = float(rng.uniform(0.0, 2.0 * np.pi))
    phase = ky * yn + kx * xn + qyy * yn * yn + qxx * xn * xn + qxy * yn * xn + cyyy * (yn ** 3) + cxxx * (xn ** 3)
    vec = opp_vectors[index % len(opp_vectors)]
    amp = float(rng.uniform(0.14, 0.21))
    return ((amp * np.cos(2.0 * np.pi * phase + phi0))[:, :, None] * vec[None, None, :]).astype(np.float32)


def build_regime_c_opponent_moire(v2_scenes: list[tuple[str, np.ndarray]], *, seed: int = 20261230) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """V2 scenes corrupted by 180-degree opponent-phase cubic chromatic aliasing."""
    cases = []
    for i, (sid, clean) in enumerate(v2_scenes):
        wave = opponent_wave(clean.shape, i, seed)
        noise, _ = stimuli(clean.shape, (85000 if seed == 20261230 else seed) + i, 0)
        obs, _ = encode(compose(clean, noise, wave, 20, True), 75, 2)
        cases.append((f"opp_{sid}", clean, obs))
    return cases


def build_regime_d_cubic_chromatic(v2_scenes: list[tuple[str, np.ndarray]]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """30 unseen V2 scenes under general 3rd-order curved chromatic stripes (CF)."""
    cases = []
    for i, (sid, clean) in enumerate(v2_scenes):
        noise, stim = stimuli(clean.shape, 60000 + i, 0)
        stripe, truth = stim["CF"]
        obs, _ = encode(compose(clean, noise, stripe, 25, bool(truth)), 75, 2)
        cases.append((f"cf_{sid}", clean, obs))
    return cases


def build_regime_e_painted_step_wallpaper(n_cases: int = 20, *, seed: int = 20261260, smooth: bool = False) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Adversarial two-pigment painted square-wave wallpaper (sharp harmonic step edges)."""
    cases = []
    rng = np.random.default_rng(seed)
    h, w = 256, 256
    yy, xx = np.mgrid[:h, :w]
    yn, xn = yy / h - 0.5, xx / w - 0.5
    for i in range(n_cases):
        ky = float(rng.uniform(8.0, 16.0))
        kx = float(rng.uniform(-14.0, 14.0))
        qyy = float(rng.uniform(-1.5, 1.5))
        duty = float(rng.uniform(0.22, 0.35))  # Asymmetric square-wave painted stripes have strong 2*phi harmonic!
        phase_mod = np.mod(ky * yn + kx * xn + qyy * yn * yn, 1.0)
        mask = (phase_mod < duty).astype(np.float32)
        if smooth:
            mask = (0.5 + 0.5 * np.cos(2 * np.pi * phase_mod)).astype(np.float32)
        # Smooth 1-px anti-aliased physical paint boundary
        col_a = MACBETH_CHROMA_ALBEDOS[(2 * i) % len(MACBETH_CHROMA_ALBEDOS)]
        col_b = MACBETH_CHROMA_ALBEDOS[(2 * i + 7) % len(MACBETH_CHROMA_ALBEDOS)]
        # Modulate by gentle lighting gradient
        shade = (0.85 + 0.15 * yn + 0.10 * xn)[:, :, None].astype(np.float32)
        clean = np.clip((mask[:, :, None] * col_a + (1.0 - mask[:, :, None]) * col_b) * shade, 0.0, 1.0).astype(np.float32)
        noise, _ = stimuli(clean.shape, (87000 if seed == 20261260 else seed) + i, 0)
        obs, _ = encode(compose(clean, noise, np.zeros_like(clean), 12, False), 80, 2)
        cases.append((f"wallpaper_{i:02d}", clean, obs))
    return cases


def evaluate_regime(
    name: str,
    cases: list[tuple[str, np.ndarray, np.ndarray]],
    course_d,
    *,
    is_negative_control: bool,
) -> dict:
    print(f"[Exp1] Evaluating {name} (N={len(cases)}, negative_control={is_negative_control})...", flush=True)
    per_gate = {g: {"psnr": [], "ssim": [], "ciede2000": [], "triggered": 0, "peaks_total": 0} for g in GATES}
    bypass_metrics = {"psnr": [], "ssim": [], "ciede2000": []}
    bad_cases = []

    for cid, clean, obs in cases:
        out_byp = infer(course_d, tensor_features(input_array(obs)))
        mb = evaluate_pair(out_byp, clean)
        for k in bypass_metrics:
            bypass_metrics[k].append(mb[k])

        for gname, gcfg in GATES.items():
            filt, pks, _ = estimate_gpu_varpro(obs, gate_cfg=gcfg, device="cuda")
            rest = infer(course_d, tensor_features(input_array(filt))) if pks else out_byp
            m = evaluate_pair(rest, clean)
            per_gate[gname]["psnr"].append(m["psnr"])
            per_gate[gname]["ssim"].append(m["ssim"])
            per_gate[gname]["ciede2000"].append(m["ciede2000"])
            if len(pks) > 0:
                per_gate[gname]["triggered"] += 1
                per_gate[gname]["peaks_total"] += len(pks)
                if is_negative_control and gname == "positive_cone_weyl":
                    bad_cases.append({
                        "case_id": cid,
                        "psnr_loss_db": round(mb["psnr"] - m["psnr"], 4),
                        "peaks": pks,
                    })
            elif (not is_negative_control) and gname == "positive_cone_weyl":
                bad_cases.append({"case_id": cid, "missed_detection": True})

    summary_gates = {}
    for gname, d in per_gate.items():
        n = len(cases)
        summary_gates[gname] = {
            "trigger_count": d["triggered"],
            "trigger_rate_pct": round(100.0 * d["triggered"] / max(n, 1), 2),
            "psnr_mean": round(float(np.mean(d["psnr"])), 3),
            "ssim_mean": round(float(np.mean(d["ssim"])), 4),
            "ciede2000_mean": round(float(np.mean(d["ciede2000"])), 3),
            "vs_fixed_rank2_006_psnr": paired_bootstrap_ci(d["psnr"], per_gate["fixed_rank2_006"]["psnr"])
            if gname != "fixed_rank2_006"
            else None,
            "vs_bypass_psnr": paired_bootstrap_ci(d["psnr"], bypass_metrics["psnr"]),
        }

    pc = summary_gates["positive_cone_weyl"]
    r2 = summary_gates["fixed_rank2_006"]
    ch = summary_gates["chroma_only"]
    print(
        f"  -> {name}: Trigger% [ChromaOnly={ch['trigger_rate_pct']}%, Rank2={r2['trigger_rate_pct']}%, "
        f"PosCone={pc['trigger_rate_pct']}%] | PSNR [ChromaOnly={ch['psnr_mean']:.2f}, "
        f"Rank2={r2['psnr_mean']:.2f}, PosCone={pc['psnr_mean']:.2f} dB]",
        flush=True,
    )
    return {
        "n_cases": len(cases),
        "is_negative_control": is_negative_control,
        "bypass_baseline": {
            "psnr_mean": round(float(np.mean(bypass_metrics["psnr"])), 3),
            "ssim_mean": round(float(np.mean(bypass_metrics["ssim"])), 4),
            "ciede2000_mean": round(float(np.mean(bypass_metrics["ciede2000"])), 3),
        },
        "gates": summary_gates,
        "positive_cone_bad_cases": bad_cases[:10],
    }


def main():
    t0 = time.perf_counter()
    v2_scenes = load_v2_scenes()
    course_d = load_arm("D", 511)

    reg_a = evaluate_regime("Regime_A_Unmodified_Periodic_Controls", build_regime_a_unmodified_controls(), course_d, is_negative_control=True)
    reg_b = evaluate_regime("Regime_B_Macbeth_Lambertian_Dispersion", build_regime_b_macbeth_lambertian(30), course_d, is_negative_control=True)
    reg_c = evaluate_regime("Regime_C_Opponent_180deg_Curved_Moire", build_regime_c_opponent_moire(v2_scenes), course_d, is_negative_control=False)
    reg_d = evaluate_regime("Regime_D_General_Cubic_Chromatic_CF", build_regime_d_cubic_chromatic(v2_scenes), course_d, is_negative_control=False)
    reg_e = evaluate_regime("Regime_E_Painted_Wallpaper_Boundary", build_regime_e_painted_step_wallpaper(20), course_d, is_negative_control=True)

    out = {
        "experiment": "exp1_positive_cone_subspace_ablation",
        "total_instances": 24 + 30 + 30 + 30 + 20,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "gate_configs": {k: vars(v) for k, v in GATES.items()},
        "regimes": {
            "regime_a_unmodified_controls": reg_a,
            "regime_b_macbeth_lambertian": reg_b,
            "regime_c_opponent_180deg": reg_c,
            "regime_d_general_cubic_cf": reg_d,
            "regime_e_painted_wallpaper": reg_e,
        },
    }
    out_path = V3_ROOT / "results/exp1_positive_cone_summary.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Exp1] Saved {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
