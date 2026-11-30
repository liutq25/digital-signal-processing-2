"""V2 Confirmation & Backbone-Agnostic Universality Study on 30 brand-new unseen scenes (data/external_v2).

Tests two frozen DSP upgrades calibrated strictly on V1 dev:
  - Calibrated Rank-2 gate: min_rank2_ratio = 0.06 (vs prior 0.12)
  - Checkerboard cross-validated coherent lock-in envelope demodulation (demod_cubic_spectral.py)

Demonstrates backbone-agnostic universality across FOUR distinct denoiser families:
  1. BM3D (non-deep classical transform-domain denoiser)
  2. CourseCNN (57,539 params, flat 17x17 CNN, 3 seeds)
  3. SpectralResUNet-Matched (57,227 params, 3-scale 2D-FFT UNet, 3 seeds)
  4. DRUNet (32.6M params, pretrained deep residual UNet)
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import argparse
from importlib.metadata import version
import tempfile
from hashlib import sha256
import json
from pathlib import Path
import time
import cv2
import bm3d
import numpy as np
import torch

from benchmark_final import matching
from benchmark_refined import digest, metrics
from chromatic_cubic_spectral import estimate_chromatic_cubic
from cubic_spectral import estimate_cubic
from cubic_study import CONDITIONS, TEXTURES, stimuli
from demod_cubic_spectral import estimate_demod_chromatic_cubic
from demo_restoration import save
from factorial_confirm import compose
from factorial_infer import load_arm
from factorial_train import ROOT, SEEDS, infer, input_array
from jpeg_restoration import tensor_features
from restoration import Restorer, estimate_sigma
from run_generalization_study import resize_max_side, scene_bootstrap
from train_jpeg_course import encode, write_json
from train_spectral_unet_jpeg import load_unet_arm

OUT = ROOT / "results/paper_extension/v2_universality"
MANIFEST_V2 = ROOT / "data/external_v2/manifest.json"
MANIFEST_V1 = ROOT / "data/external_benchmarks/manifest.json"

LOCKED_RANK2 = 0.06
LOCKED_SIGMA_FRAC = 0.09


def denoise_bm3d(img: np.ndarray) -> np.ndarray:
    sig = float(np.clip(estimate_sigma(img), 0.005, 0.45))
    out = bm3d.bm3d_rgb(np.clip(img, 0.0, 1.0).astype(np.float32), sig)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def denoise_drunet(restorer: Restorer, img: np.ndarray) -> np.ndarray:
    sig = float(np.clip(estimate_sigma(img), 0.005, 0.45))
    return restorer.denoise(np.clip(img, 0.0, 1.0).astype(np.float32), sig)


def eval_scene_obs(obs, clean, models, drunet, run_heavy_backbones=True):
    """Evaluate all DSP variants and all 4 denoiser families on one JPEG observation."""
    t0 = time.perf_counter()
    old_dsp, old_peaks, _ = estimate_cubic(obs)
    t_old = time.perf_counter() - t0

    t1 = time.perf_counter()
    r2_dsp, r2_peaks, _ = estimate_chromatic_cubic(obs, min_rank2_ratio=LOCKED_RANK2)
    t_r2 = time.perf_counter() - t1

    t2 = time.perf_counter()
    demod_dsp, demod_peaks, demod_dec = estimate_demod_chromatic_cubic(
        obs, min_rank2_ratio=LOCKED_RANK2, enable_demod=True, sigma_frac=LOCKED_SIGMA_FRAC
    )
    t_demod = time.perf_counter() - t2

    t_obs = tensor_features(input_array(obs))
    t_old_f = tensor_features(input_array(old_dsp))
    t_r2_f = tensor_features(input_array(r2_dsp))
    t_dem_f = tensor_features(input_array(demod_dsp))

    scores = dict(
        input=metrics(obs, clean),
        old_dsp=metrics(old_dsp, clean),
        r2_dsp=metrics(r2_dsp, clean),
        demod_dsp=metrics(demod_dsp, clean),
    )
    preds_511 = dict(old_dsp=old_dsp, demod_dsp=demod_dsp)

    for key, group, tensor in (
        ("B_course", "B_course", t_obs),
        ("B_unet", "B_unet", t_obs),
        ("old_course", "D_course", t_old_f),
        ("r2_course", "D_course", t_r2_f),
        ("demod_course", "D_course", t_dem_f),
        ("demod_unet", "D_unet", t_dem_f),
    ):
        s_scores = {}
        for s in SEEDS:
            out = infer(models[group][s], tensor)
            s_scores[str(s)] = metrics(out, clean)
            if s == 511:
                preds_511[key] = out
        scores[key] = dict(
            psnr=float(np.mean([s_scores[str(s)]["psnr"] for s in SEEDS])),
            ssim=float(np.mean([s_scores[str(s)]["ssim"] for s in SEEDS])),
            seeds=s_scores,
        )

    if run_heavy_backbones:
        bm_raw = denoise_bm3d(obs)
        bm_demod = denoise_bm3d(demod_dsp)
        dr_raw = denoise_drunet(drunet, obs)
        dr_demod = denoise_drunet(drunet, demod_dsp)
        scores["bm3d_only"] = metrics(bm_raw, clean)
        scores["demod_bm3d"] = metrics(bm_demod, clean)
        scores["drunet_only"] = metrics(dr_raw, clean)
        scores["demod_drunet"] = metrics(dr_demod, clean)
        preds_511.update(bm3d_only=bm_raw, demod_bm3d=bm_demod, drunet_only=dr_raw, demod_drunet=dr_demod)

    return dict(
        scores=scores,
        old_peaks=old_peaks,
        r2_peaks=r2_peaks,
        demod_peaks=demod_peaks,
        demod_applied=bool(demod_dec["envelope_demod"]["applied"]),
        demod_components=int(demod_dec["envelope_demod"]["components_refined"]),
        timing=dict(old_dsp=t_old, r2_dsp=t_r2, demod_dsp=t_demod),
        removed_8bit=float(np.sqrt(np.mean((obs - demod_dsp) ** 2)) * 255.0),
    ), preds_511


def summarize_rows(rows, include_heavy=True):
    sids = sorted({r["scene_id"] for r in rows})
    methods = ["input", "B_course", "B_unet", "old_course", "r2_course", "demod_course", "demod_unet"]
    if include_heavy and all("bm3d_only" in r["scores"] for r in rows):
        methods += ["bm3d_only", "demod_bm3d", "drunet_only", "demod_drunet"]
    means = {
        m: dict(
            psnr=float(np.mean([r["scores"][m]["psnr"] for r in rows])),
            ssim=float(np.mean([r["scores"][m]["ssim"] for r in rows])),
        )
        for m in methods
    }
    pairs = [
        ("demod_minus_r2_course", "demod_course", "r2_course"),
        ("demod_minus_old_course", "demod_course", "old_course"),
        ("demod_course_minus_B_course", "demod_course", "B_course"),
        ("demod_unet_minus_B_unet", "demod_unet", "B_unet"),
    ]
    if "demod_bm3d" in means:
        pairs.append(("demod_bm3d_minus_bm3d", "demod_bm3d", "bm3d_only"))
    if "demod_drunet" in means:
        pairs.append(("demod_drunet_minus_drunet", "demod_drunet", "drunet_only"))
    contrasts = {}
    for cname, a, b in pairs:
        per_scene = [
            float(np.mean([r["scores"][a]["psnr"] - r["scores"][b]["psnr"] for r in rows if r["scene_id"] == sid]))
            for sid in sids
        ]
        contrasts[cname] = scene_bootstrap(per_scene, seed=20261126)
    det = dict(
        expected=sum(r["demod_match"]["expected"] for r in rows),
        old_matched=sum(r["old_match"]["matched"] for r in rows),
        demod_matched=sum(r["demod_match"]["matched"] for r in rows),
        demod_triggered=sum(int(r["demod_applied"]) for r in rows),
    )
    return dict(n_obs=len(rows), n_scenes=len(sids), means=means, contrasts=contrasts, detection=det)


def create_run_directory(requested=None):
    if requested is None:
        parent = OUT.parent / "reruns"
        parent.mkdir(exist_ok=True)
        return Path(tempfile.mkdtemp(prefix="v2-", dir=parent))
    path = Path(requested)
    path.mkdir(parents=True, exist_ok=False)
    return path


def main(output=None):
    run = create_run_directory(output)
    print(f"Fresh run: {run}", flush=True)
    torch.set_num_threads(8)
    man_v2 = json.loads(MANIFEST_V2.read_text(encoding="utf-8"))
    man_v1 = json.loads(MANIFEST_V1.read_text(encoding="utf-8"))

    models = dict(
        B_course={s: load_arm("B", s) for s in SEEDS},
        D_course={s: load_arm("D", s) for s in SEEDS},
        B_unet={s: load_unet_arm("B", s) for s in SEEDS},
        D_unet={s: load_unet_arm("D", s) for s in SEEDS},
    )
    drunet = Restorer(device="cpu", threads=8)

    sources = sorted(ROOT.glob("*.py")) + sorted((ROOT / "utils").glob("*.py"))
    sources += sorted((ROOT / "third_party/dpir").glob("*.py"))
    weights = list((ROOT / "results/checkpoints").glob("*.pth"))
    for folder in ("results/factorial", "results/paper_extension/unet_jpeg"):
        weights.extend((ROOT / folder).glob("*.pt"))
    inputs = [ROOT / r["path"] for r in man_v2["scenes"] + man_v1["splits"]["urban_negative_controls"]]
    protocol = dict(
        v2_manifest_sha256=digest(MANIFEST_V2), v1_manifest_sha256=digest(MANIFEST_V1),
        locked_min_rank2_ratio=LOCKED_RANK2, locked_sigma_frac=LOCKED_SIGMA_FRAC,
        code_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in sources},
        weights_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in weights},
        input_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in inputs},
        classic_texture_sha256={key:digest(Path(path)) for key,path in TEXTURES.items()},
        opencv_version=cv2.__version__,
        versions={pkg:version(pkg) for pkg in ("torch","numpy","scipy","pillow","scikit-image","bm3d")},
    )
    write_json(run / "protocol.json", protocol)
    signature = digest(run / "protocol.json")

    # 1. Re-audit all 14 texture controls (28 obs) with locked r2=0.06 + demod
    print("=== V2 Phase 1: Texture Control Audit (r2=0.06 + Demod) ===", flush=True)
    ctrl_list = [(k, Path(v), "classic") for k, v in TEXTURES.items()]
    for rec in man_v1["splits"]["urban_negative_controls"]:
        ctrl_list.append((rec["name"], ROOT / rec["path"], "Urban100"))
    ctrl_rows = []
    for idx, (name, path, grp) in enumerate(ctrl_list):
        clean = resize_max_side(path, 256)
        for sigma in (0, 25):
            rng = np.random.default_rng(np.random.SeedSequence([20261125, 100 + idx, sigma]))
            raw = clean if sigma == 0 else np.clip(clean + rng.normal(0, sigma / 255.0, clean.shape).astype("float32"), 0.0, 1.0)
            obs, _ = encode(raw, 75, 2)
            dem_dsp, dem_pks, _ = estimate_demod_chromatic_cubic(obs, min_rank2_ratio=LOCKED_RANK2, enable_demod=True)
            t_dem = tensor_features(input_array(dem_dsp))
            psnr_d = float(np.mean([metrics(infer(models["D_course"][s], t_dem), clean)["psnr"] for s in SEEDS]))
            ctrl_rows.append(dict(
                name=name, group=grp, sigma=sigma, fp=bool(len(dem_pks) > 0),
                removed_8bit=float(np.sqrt(np.mean((obs - dem_dsp) ** 2)) * 255.0),
                demod_course_psnr=psnr_d,
            ))
    tex_summary = dict(
        total=len(ctrl_rows),
        classic_fp=sum(int(r["fp"]) for r in ctrl_rows if r["group"] == "classic"),
        urban_fp=sum(int(r["fp"]) for r in ctrl_rows if r["group"] == "Urban100"),
        mean_demod_course_psnr=float(np.mean([r["demod_course_psnr"] for r in ctrl_rows])),
        rows=ctrl_rows,
    )
    print(f"V2 Texture FPs: classic={tex_summary['classic_fp']}/16, urban={tex_summary['urban_fp']}/12, mean_psnr={tex_summary['mean_demod_course_psnr']:.2f}", flush=True)

    # 2. Fresh V2 30-scene 256px Confirmation + 4-Backbone Universality (BM3D, CourseCNN, SpectralUNet, DRUNet)
    print("=== V2 Phase 2: Fresh 30-Scene 256px Confirmation + 4-Backbone Universality ===", flush=True)
    c256_dir = run / "cases_256"
    c256_dir.mkdir(parents=True, exist_ok=True)
    ex_dir = run / "examples"
    ex_dir.mkdir(parents=True, exist_ok=True)

    rows_256 = []
    for idx, rec in enumerate(man_v2["scenes"]):
        cf = c256_dir / f"scene_{idx:02d}.json"
        clean = resize_max_side(ROOT / rec["path"], 256)
        noise, stim = stimuli(clean.shape, 60000 + idx, 0)
        srows = []
        for cell in CONDITIONS:
            stripe, truth = stim[cell]
            raw = compose(clean, noise, stripe, 25, bool(truth))
            obs, stream = encode(raw, 75, 2)
            # Run BM3D + DRUNet on all 30 scenes for QF, QV, CV, none (all 5 conditions!)
            res, preds = eval_scene_obs(obs, clean, models, drunet, run_heavy_backbones=True)
            row = dict(
                scene_id=idx, name=rec["name"], dataset=rec["dataset"], cell=cell,
                input_sha256=sha256(stream).hexdigest(),
                old_match=matching(truth, res["old_peaks"]) if truth else dict(expected=0, detected=len(res["old_peaks"]), matched=0),
                demod_match=matching(truth, res["demod_peaks"]) if truth else dict(expected=0, detected=len(res["demod_peaks"]), matched=0),
                demod_applied=res["demod_applied"], demod_components=res["demod_components"],
                timing=res["timing"], scores=res["scores"],
            )
            srows.append(row)
            if idx in (0, 15) and cell == "CV":
                fdir = ex_dir / f"{rec['dataset']}_{Path(rec['name']).stem}_CV"
                fdir.mkdir(parents=True, exist_ok=True)
                (fdir / "input.jpg").write_bytes(stream)
                save(fdir / "clean.png", clean)
                for k in ("bm3d_only", "demod_bm3d", "B_course", "demod_course", "B_unet", "demod_unet", "drunet_only", "demod_drunet", "old_dsp", "demod_dsp"):
                    save(fdir / f"{k}.png", preds[k])
        write_json(cf, dict(protocol_sha256=signature, scene=rec, rows=srows))
        rows_256.extend(srows)
        cv_r = next(r for r in srows if r["cell"] == "CV")
        print(
            f"[V2-256] {idx+1:2d}/30 {rec['dataset']:8s} CV: "
            f"BM3D {cv_r['scores']['bm3d_only']['psnr']:.1f}->{cv_r['scores']['demod_bm3d']['psnr']:.1f} | "
            f"Course {cv_r['scores']['B_course']['psnr']:.1f}->{cv_r['scores']['demod_course']['psnr']:.1f} (old={cv_r['scores']['old_course']['psnr']:.1f}) | "
            f"UNet {cv_r['scores']['B_unet']['psnr']:.1f}->{cv_r['scores']['demod_unet']['psnr']:.1f} | "
            f"DRUNet {cv_r['scores']['drunet_only']['psnr']:.1f}->{cv_r['scores']['demod_drunet']['psnr']:.1f}",
            flush=True,
        )

    # 3. Fresh V2 12-Scene 512px High-Res Confirmation (6 Urban100 + 6 BSD100 x none, QF, CV)
    print("=== V2 Phase 3: Fresh 12-Scene 512px High-Res Confirmation ===", flush=True)
    hr_scenes = man_v2["scenes"][:6] + man_v2["scenes"][15:21]
    c512_dir = run / "cases_512"
    c512_dir.mkdir(parents=True, exist_ok=True)
    rows_512 = []
    for idx, rec in enumerate(hr_scenes):
        cf = c512_dir / f"scene_{idx:02d}.json"
        clean = resize_max_side(ROOT / rec["path"], 512)
        noise, stim = stimuli(clean.shape, 70000 + idx, 0)
        srows = []
        for cell in ("none", "QF", "CV"):
            stripe, truth = stim[cell]
            raw = compose(clean, noise, stripe, 25, bool(truth))
            obs, stream = encode(raw, 75, 2)
            # Run CourseCNN + SpectralUNet + DRUNet at 512px (skip BM3D at 512px to keep runtime crisp)
            res, _ = eval_scene_obs(obs, clean, models, drunet, run_heavy_backbones=False)
            dr_raw = denoise_drunet(drunet, obs)
            dr_demod = denoise_drunet(drunet, estimate_demod_chromatic_cubic(obs, min_rank2_ratio=LOCKED_RANK2, enable_demod=True)[0])
            res["scores"]["drunet_only"] = metrics(dr_raw, clean)
            res["scores"]["demod_drunet"] = metrics(dr_demod, clean)
            srows.append(dict(
                scene_id=idx, name=rec["name"], dataset=rec["dataset"], cell=cell,
                input_sha256=sha256(stream).hexdigest(),
                old_match=matching(truth, res["old_peaks"]) if truth else dict(expected=0, detected=len(res["old_peaks"]), matched=0),
                demod_match=matching(truth, res["demod_peaks"]) if truth else dict(expected=0, detected=len(res["demod_peaks"]), matched=0),
                demod_applied=res["demod_applied"], demod_components=res["demod_components"],
                timing=res["timing"], scores=res["scores"],
            ))
        write_json(cf, dict(protocol_sha256=signature, scene=rec, rows=srows))
        rows_512.extend(srows)
        cv_r = next(r for r in srows if r["cell"] == "CV")
        print(
            f"[V2-512] {idx+1:2d}/12 {rec['dataset']:8s} CV: "
            f"Bc={cv_r['scores']['B_course']['psnr']:.2f} Old={cv_r['scores']['old_course']['psnr']:.2f} "
            f"R2={cv_r['scores']['r2_course']['psnr']:.2f} Demod={cv_r['scores']['demod_course']['psnr']:.2f} | "
            f"DRUNet {cv_r['scores']['drunet_only']['psnr']:.2f}->{cv_r['scores']['demod_drunet']['psnr']:.2f}",
            flush=True,
        )

    def pack_groups(rows, conds):
        g = {
            "all_striped": summarize_rows([r for r in rows if r["cell"] != "none"]),
            "none": summarize_rows([r for r in rows if r["cell"] == "none"]),
        }
        if "QV" in conds and "CV" in conds:
            g["variable_amp"] = summarize_rows([r for r in rows if r["cell"] in ("QV", "CV")])
            g["constant_amp"] = summarize_rows([r for r in rows if r["cell"] in ("QF", "CF")])
            g["cubic"] = summarize_rows([r for r in rows if r["cell"] in ("CF", "CV")])
        for c in conds:
            g[f"cell_{c}"] = summarize_rows([r for r in rows if r["cell"] == c])
        return g

    summary = dict(
        protocol_sha256=signature,
        texture_controls=tex_summary,
        v2_256=pack_groups(rows_256, CONDITIONS),
        v2_512=pack_groups(rows_512, ("none", "QF", "CV")),
    )
    write_json(run / "summary.json", summary)
    print("\n=== V2 UNIVERSALITY & LOCK-IN DEMODULATION SUMMARY ===", flush=True)
    for label, blk in (
        ("256 all_striped", summary["v2_256"]["all_striped"]),
        ("256 variable_amp (QV+CV)", summary["v2_256"]["variable_amp"]),
        ("256 cell_CV", summary["v2_256"]["cell_CV"]),
        ("512 cell_CV", summary["v2_512"]["cell_CV"]),
    ):
        m = blk["means"]
        c = blk["contrasts"]
        print(f"{label:24s}: old={m['old_course']['psnr']:.2f} r2={m['r2_course']['psnr']:.2f} demod={m['demod_course']['psnr']:.2f} "
              f"(demod-old={c['demod_minus_old_course']['mean']:+.2f}, demod-r2={c['demod_minus_r2_course']['mean']:+.2f}) | "
              f"BM3D={m.get('bm3d_only',{}).get('psnr',0):.2f}->{m.get('demod_bm3d',{}).get('psnr',0):.2f} | "
              f"DRUNet={m.get('drunet_only',{}).get('psnr',0):.2f}->{m.get('demod_drunet',{}).get('psnr',0):.2f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New run directory (must not already exist)")
    main(parser.parse_args().out)
