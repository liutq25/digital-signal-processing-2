"""Multi-domain (Urban100/BSD100/Set14) & high-res (512px) generalization + texture control audit.

Compares:
  - B_course           : Pure CourseCNN (57,539 params, flat 17x17 RF), 3 seeds
  - B_unet             : Pure SpectralResUNet-Matched (57,227 params, 3-scale + 2D-FFT), 3 seeds
  - old_cubic_course   : Prior cubic_spectral + D_course, 3 seeds
  - rank2_cubic_course : New Rank-2 chromatic-gated cubic DSP + D_course, 3 seeds
  - rank2_cubic_unet   : New Rank-2 chromatic-gated cubic DSP + D_unet, 3 seeds

All scenes are strictly unseen (SHA-256 + dHash deduplicated in data/external_benchmarks/manifest.json).
"""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

from hashlib import sha256
import json
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image
import torch

from benchmark_final import matching
from benchmark_refined import digest, metrics
from chromatic_cubic_spectral import estimate_chromatic_cubic
from cubic_spectral import estimate_cubic
from cubic_study import CONDITIONS, TEXTURES, stimuli
from demo_restoration import read, save
from factorial_confirm import compose
from factorial_infer import load_arm
from factorial_train import ROOT, SEEDS, infer, input_array
from jpeg_restoration import tensor_features
from train_jpeg_course import encode, write_json
from train_spectral_unet_jpeg import OUT as UNET_DIR, load_unet_arm

OUT = ROOT / "results/paper_extension/generalization"
MANIFEST_PATH = ROOT / "data/external_benchmarks/manifest.json"


def resize_max_side(path: Path, max_side: int):
    clean = read(path)
    scale = min(1.0, max_side / max(clean.shape[:2]))
    return cv2.resize(clean, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else clean


def scene_bootstrap(values, seed=20261125, draws=10000):
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(draws, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(
        mean=float(arr.mean()),
        median=float(np.median(arr)),
        ci95=[float(lo), float(hi)],
        min=float(arr.min()),
        max=float(arr.max()),
        positive=int(np.sum(arr > 0)),
        n=int(len(arr)),
    )


def eval_models_on_obs(obs, clean, models):
    """Run all 5 model pipelines (3 seeds each) on one JPEG observation."""
    t0 = time.perf_counter()
    old_dsp, old_peaks, old_dec = estimate_cubic(obs)
    t_old_dsp = time.perf_counter() - t0

    t1 = time.perf_counter()
    new_dsp, new_peaks, new_dec = estimate_chromatic_cubic(obs)
    t_new_dsp = time.perf_counter() - t1

    t_obs = tensor_features(input_array(obs))
    t_old = tensor_features(input_array(old_dsp))
    t_new = tensor_features(input_array(new_dsp))

    scores = dict(
        input=metrics(obs, clean),
        old_dsp=metrics(old_dsp, clean),
        rank2_dsp=metrics(new_dsp, clean),
    )
    preds_511 = dict(old_dsp=old_dsp, rank2_dsp=new_dsp)

    for key, net_group, tensor in (
        ("B_course", "B_course", t_obs),
        ("B_unet", "B_unet", t_obs),
        ("old_cubic_course", "D_course", t_old),
        ("rank2_cubic_course", "D_course", t_new),
        ("rank2_cubic_unet", "D_unet", t_new),
    ):
        seed_scores = {}
        t_inf = 0.0
        for s in SEEDS:
            ts = time.perf_counter()
            out = infer(models[net_group][s], tensor)
            t_inf += time.perf_counter() - ts
            seed_scores[str(s)] = metrics(out, clean)
            if s == 511:
                preds_511[key] = out
        scores[key] = dict(
            psnr=float(np.mean([seed_scores[str(s)]["psnr"] for s in SEEDS])),
            ssim=float(np.mean([seed_scores[str(s)]["ssim"] for s in SEEDS])),
            seeds=seed_scores,
            mean_cnn_seconds=t_inf / len(SEEDS),
        )

    return dict(
        scores=scores,
        old_dsp_seconds=t_old_dsp,
        rank2_dsp_seconds=t_new_dsp,
        old_peaks=old_peaks,
        rank2_peaks=new_peaks,
        old_selected=old_dec.get("selected"),
        rank2_selected=new_dec.get("selected"),
        rank2_gate=new_dec.get("quadratic_gate"),
        old_removed_8bit=float(np.sqrt(np.mean((obs - old_dsp) ** 2)) * 255.0),
        rank2_removed_8bit=float(np.sqrt(np.mean((obs - new_dsp) ** 2)) * 255.0),
    ), preds_511


def run_texture_controls(manifest, models):
    """Evaluate 14 natural texture negative controls (8 classic + 6 unseen Urban100) x 2 sigmas."""
    ctrl_list = [(k, Path(v), "classic") for k, v in TEXTURES.items()]
    for rec in manifest["splits"]["urban_negative_controls"]:
        ctrl_list.append((rec["name"], ROOT / rec["path"], "Urban100"))

    rows = []
    ex_dir = OUT / "examples/textures"
    ex_dir.mkdir(parents=True, exist_ok=True)

    for idx, (name, path, group) in enumerate(ctrl_list):
        clean = resize_max_side(path, 256)
        for sigma in (0, 25):
            rng = np.random.default_rng(np.random.SeedSequence([20261125, 100 + idx, sigma]))
            raw = clean if sigma == 0 else np.clip(clean + rng.normal(0, sigma / 255.0, clean.shape).astype("float32"), 0.0, 1.0)
            obs, stream = encode(raw, 75, 2)
            res, preds = eval_models_on_obs(obs, clean, models)
            row = dict(
                name=name,
                group=group,
                sigma=sigma,
                input_sha256=sha256(stream).hexdigest(),
                old_fp=bool(len(res["old_peaks"]) > 0),
                rank2_fp=bool(len(res["rank2_peaks"]) > 0),
                old_n_peaks=len(res["old_peaks"]),
                rank2_n_peaks=len(res["rank2_peaks"]),
                old_removed_8bit=res["old_removed_8bit"],
                rank2_removed_8bit=res["rank2_removed_8bit"],
                old_selected=res["old_selected"],
                rank2_selected=res["rank2_selected"],
                scores=res["scores"],
            )
            rows.append(row)
            if sigma == 25 and (row["old_fp"] or group == "Urban100" and idx == 8):
                folder = ex_dir / Path(name).stem
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "input.jpg").write_bytes(stream)
                save(folder / "clean.png", clean)
                save(folder / "old_cubic_course.png", preds["old_cubic_course"])
                save(folder / "rank2_cubic_course.png", preds["rank2_cubic_course"])
                save(folder / "rank2_cubic_unet.png", preds["rank2_cubic_unet"])
            print(
                f"CTRL {name:14s} s={sigma:2d} | old_fp={int(row['old_fp'])} ({row['old_removed_8bit']:5.2f}) "
                f"rank2_fp={int(row['rank2_fp'])} ({row['rank2_removed_8bit']:5.2f}) | "
                f"old={row['scores']['old_cubic_course']['psnr']:.2f} rank2={row['scores']['rank2_cubic_course']['psnr']:.2f} "
                f"unet={row['scores']['rank2_cubic_unet']['psnr']:.2f}",
                flush=True,
            )

    summary = dict(
        total_observations=len(rows),
        old_fp_count=sum(int(r["old_fp"]) for r in rows),
        rank2_fp_count=sum(int(r["rank2_fp"]) for r in rows),
        classic_old_fp=sum(int(r["old_fp"]) for r in rows if r["group"] == "classic"),
        classic_rank2_fp=sum(int(r["rank2_fp"]) for r in rows if r["group"] == "classic"),
        urban_old_fp=sum(int(r["old_fp"]) for r in rows if r["group"] == "Urban100"),
        urban_rank2_fp=sum(int(r["rank2_fp"]) for r in rows if r["group"] == "Urban100"),
        mean_psnr={
            k: float(np.mean([r["scores"][k]["psnr"] for r in rows]))
            for k in ("input", "B_course", "B_unet", "old_cubic_course", "rank2_cubic_course", "rank2_cubic_unet")
        },
        rows=rows,
    )
    write_json(OUT / "texture_controls.json", summary)
    return summary


def run_resolution_suite(scenes, max_side, conds, tag, models):
    """Evaluate unseen multi-domain scenes at fixed resolution (256 or 512)."""
    cases_dir = OUT / f"cases_{tag}"
    cases_dir.mkdir(parents=True, exist_ok=True)
    ex_dir = OUT / f"examples/{tag}"
    ex_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for idx, rec in enumerate(scenes):
        cache_file = cases_dir / f"scene_{idx:02d}.json"
        if cache_file.exists():
            all_rows.extend(json.loads(cache_file.read_text(encoding="utf-8"))["rows"])
            continue
        clean = resize_max_side(ROOT / rec["path"], max_side)
        noise, stim = stimuli(clean.shape, 30000 + max_side * 10 + idx, 0)
        scene_rows = []
        for cell in conds:
            stripe, truth = stim[cell]
            raw = compose(clean, noise, stripe, 25, bool(truth))
            obs, stream = encode(raw, 75, 2)
            res, preds = eval_models_on_obs(obs, clean, models)
            old_m = matching(truth, res["old_peaks"]) if truth else dict(expected=0, detected=len(res["old_peaks"]), matched=0)
            new_m = matching(truth, res["rank2_peaks"]) if truth else dict(expected=0, detected=len(res["rank2_peaks"]), matched=0)
            row = dict(
                scene_id=idx,
                name=rec["name"],
                dataset=rec["dataset"],
                shape=list(clean.shape),
                cell=cell,
                input_sha256=sha256(stream).hexdigest(),
                old_match=old_m,
                rank2_match=new_m,
                old_selected=res["old_selected"],
                rank2_selected=res["rank2_selected"],
                old_dsp_seconds=res["old_dsp_seconds"],
                rank2_dsp_seconds=res["rank2_dsp_seconds"],
                scores=res["scores"],
            )
            scene_rows.append(row)
            # Save representative visual examples (one per domain on CV)
            if idx in (0, 12, 24) and cell in ("CV", "QF"):
                folder = ex_dir / f"{rec['dataset']}_{Path(rec['name']).stem}_{cell}"
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "input.jpg").write_bytes(stream)
                save(folder / "clean.png", clean)
                for k in ("B_course", "B_unet", "old_cubic_course", "rank2_cubic_course", "rank2_cubic_unet"):
                    save(folder / f"{k}.png", preds[k])
        write_json(cache_file, dict(scene=rec, max_side=max_side, rows=scene_rows))
        all_rows.extend(scene_rows)
        cv_row = next((r for r in scene_rows if r["cell"] == "CV"), scene_rows[-1])
        print(
            f"[{tag}] {idx+1:2d}/{len(scenes)} {rec['dataset']:8s} {rec['name']:14s} CV: "
            f"Bc={cv_row['scores']['B_course']['psnr']:.2f} Bu={cv_row['scores']['B_unet']['psnr']:.2f} "
            f"OldD={cv_row['scores']['old_cubic_course']['psnr']:.2f} "
            f"R2Dc={cv_row['scores']['rank2_cubic_course']['psnr']:.2f} "
            f"R2Du={cv_row['scores']['rank2_cubic_unet']['psnr']:.2f} "
            f"match={cv_row['rank2_match']['matched']}/{cv_row['rank2_match']['expected']}",
            flush=True,
        )

    methods = ("input", "B_course", "B_unet", "old_cubic_course", "rank2_cubic_course", "rank2_cubic_unet")

    def summarize_subset(sub_rows):
        sids = sorted({r["scene_id"] for r in sub_rows})
        means = {}
        for m in methods:
            means[m] = dict(
                psnr=float(np.mean([r["scores"][m]["psnr"] for r in sub_rows])),
                ssim=float(np.mean([r["scores"][m]["ssim"] for r in sub_rows])),
            )
        contrasts = {}
        for cname, a, b in (
            ("rank2_unet_minus_B_unet", "rank2_cubic_unet", "B_unet"),
            ("rank2_course_minus_B_course", "rank2_cubic_course", "B_course"),
            ("rank2_unet_minus_rank2_course", "rank2_cubic_unet", "rank2_cubic_course"),
            ("B_unet_minus_B_course", "B_unet", "B_course"),
            ("rank2_course_minus_old_course", "rank2_cubic_course", "old_cubic_course"),
        ):
            per_scene = [
                float(np.mean([r["scores"][a]["psnr"] - r["scores"][b]["psnr"] for r in sub_rows if r["scene_id"] == sid]))
                for sid in sids
            ]
            contrasts[cname] = scene_bootstrap(per_scene)
        det = dict(
            expected=sum(r["rank2_match"]["expected"] for r in sub_rows),
            old_matched=sum(r["old_match"]["matched"] for r in sub_rows),
            rank2_matched=sum(r["rank2_match"]["matched"] for r in sub_rows),
            old_detected=sum(r["old_match"]["detected"] for r in sub_rows),
            rank2_detected=sum(r["rank2_match"]["detected"] for r in sub_rows),
        )
        return dict(n_obs=len(sub_rows), n_scenes=len(sids), means=means, contrasts=contrasts, detection=det)

    groups = {
        "all_striped": summarize_subset([r for r in all_rows if r["cell"] != "none"]),
        "none": summarize_subset([r for r in all_rows if r["cell"] == "none"]),
    }
    if "CF" in conds and "CV" in conds:
        groups["cubic"] = summarize_subset([r for r in all_rows if r["cell"] in ("CF", "CV")])
        groups["quadratic"] = summarize_subset([r for r in all_rows if r["cell"] in ("QF", "QV")])
    for cell in conds:
        groups[f"cell_{cell}"] = summarize_subset([r for r in all_rows if r["cell"] == cell])
    by_domain = {}
    for ds in sorted({r["dataset"] for r in all_rows}):
        by_domain[ds] = summarize_subset([r for r in all_rows if r["dataset"] == ds and r["cell"] != "none"])

    timing = dict(
        mean_old_dsp_s=float(np.mean([r["old_dsp_seconds"] for r in all_rows])),
        mean_rank2_dsp_s=float(np.mean([r["rank2_dsp_seconds"] for r in all_rows])),
        mean_B_course_s=float(np.mean([r["scores"]["B_course"]["mean_cnn_seconds"] for r in all_rows])),
        mean_B_unet_s=float(np.mean([r["scores"]["B_unet"]["mean_cnn_seconds"] for r in all_rows])),
    )
    return dict(tag=tag, max_side=max_side, conditions=list(conds), groups=groups, by_domain=by_domain, timing=timing)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    unet_manifest = json.loads((UNET_DIR / "frozen_weights.json").read_text(encoding="utf-8"))

    models = dict(
        B_course={s: load_arm("B", s) for s in SEEDS},
        D_course={s: load_arm("D", s) for s in SEEDS},
        B_unet={s: load_unet_arm("B", s) for s in SEEDS},
        D_unet={s: load_unet_arm("D", s) for s in SEEDS},
    )

    confirm_scenes = manifest["splits"]["confirm"]
    # High-res 512px subset: 5 Urban100 + 5 BSD100 + 5 Set14 = 15 diverse unseen scenes
    hr_scenes = (
        [r for r in confirm_scenes if r["dataset"] == "Urban100"][:5]
        + [r for r in confirm_scenes if r["dataset"] == "BSD100"][:5]
        + [r for r in confirm_scenes if r["dataset"] == "Set14"][:5]
    )

    protocol = dict(
        manifest_sha256=digest(MANIFEST_PATH),
        unet_weights_sha256=digest(UNET_DIR / "frozen_weights.json"),
        code_sha256={
            "chromatic_cubic_spectral.py": digest(ROOT / "chromatic_cubic_spectral.py"),
            "spectral_unet.py": digest(ROOT / "spectral_unet.py"),
            "run_generalization_study.py": digest(Path(__file__)),
        },
        confirm_count_256=len(confirm_scenes),
        confirm_count_512=len(hr_scenes),
        texture_control_count=len(TEXTURES) + len(manifest["splits"]["urban_negative_controls"]),
    )
    write_json(OUT / "protocol.json", protocol)

    print("=== Phase 1: Texture Negative Control Audit (14 scenes x 2 sigmas) ===", flush=True)
    tex_summary = run_texture_controls(manifest, models)

    print("=== Phase 2: Multi-Domain 256px Confirmation (30 unseen scenes x 5 conditions) ===", flush=True)
    res_256 = run_resolution_suite(confirm_scenes, 256, CONDITIONS, "256", models)

    print("=== Phase 3: High-Resolution 512px Confirmation (15 unseen scenes x 3 conditions) ===", flush=True)
    res_512 = run_resolution_suite(hr_scenes, 512, ("none", "QF", "CV"), "512", models)

    summary = dict(
        protocol_sha256=digest(OUT / "protocol.json"),
        unet_parameters=unet_manifest["parameters"],
        course_parameters=57539,
        texture_controls=tex_summary,
        multi_domain_256=res_256,
        high_res_512=res_512,
    )
    write_json(OUT / "summary.json", summary)
    print("\n=== GENERALIZATION SUMMARY ===", flush=True)
    print("Texture FPs: old=", tex_summary["old_fp_count"], "/", tex_summary["total_observations"],
          "-> rank2=", tex_summary["rank2_fp_count"], "/", tex_summary["total_observations"], flush=True)
    for tag, block in (("256px cubic", res_256["groups"]["cubic"]), ("256px all_striped", res_256["groups"]["all_striped"]), ("512px cell_CV", res_512["groups"]["cell_CV"])):
        m = block["means"]
        c = block["contrasts"]
        print(f"{tag:18s}: B_c={m['B_course']['psnr']:.2f} B_u={m['B_unet']['psnr']:.2f} "
              f"OldD_c={m['old_cubic_course']['psnr']:.2f} R2D_c={m['rank2_cubic_course']['psnr']:.2f} "
              f"R2D_u={m['rank2_cubic_unet']['psnr']:.2f} | "
              f"DSP gain over B_unet={c['rank2_unet_minus_B_unet']['mean']:+.2f} CI={c['rank2_unet_minus_B_unet']['ci95']}", flush=True)


if __name__ == "__main__":
    main()
