"""Run with python -m paper_v3.experiments.exp3_local_texture from repository root."""
import json

from paper_v3.experiments import exp1_positive_cone_ablation as exp
from paper_v3.src.metrics_v3 import compute_psnr
from evaluate_paired_moire import read_pair, render_srgb
from PIL import Image
import numpy as np


def embedded_cases(scenes, texture_seed=59407, placements=None):
    walls = exp.build_regime_e_painted_step_wallpaper(len(scenes), seed=texture_seed, smooth=True)
    for i, ((name, scene), (_, wall, obs)) in enumerate(zip(scenes, walls)):
        size = (128, 192)[i % 2]
        y, x = (16, 32) if i % 3 else (48, 8)
        if placements is not None:
            y, x, size = placements[i]
        roi = (y, x, size)
        patch = scene.copy()
        region = np.s_[y:y + size, x:x + size]
        patch[region] = wall[region]
        noise, _ = exp.stimuli(scene.shape, texture_seed + i, 0)
        patched_obs, _ = exp.encode(exp.compose(patch, noise, np.zeros_like(scene), 12, False), 80, 2)
        yield name, scene, wall, obs, patch, patched_obs, roi


def cases():
    scenes = exp.load_v2_scenes()
    embedded = []
    for name, _, wall, obs, patch, patched_obs, roi in embedded_cases(scenes):
        yield "full_smooth", name, wall, obs, roi
        yield "embedded_smooth", name, patch, patched_obs, roi
        embedded.append((name, patch))
    for group, inputs in (("opponent", scenes), ("embedded_with_opponent", embedded)):
        for i, (name, clean, obs) in enumerate(exp.build_regime_c_opponent_moire(inputs, seed=59410)):
            y, x = (16, 32) if i % 3 else (48, 8)
            yield group, name, clean, obs, (y, x, (128, 192)[i % 2])
    yield from real_cases()


def real_cases():
    manifest = exp.REPO_ROOT / "data/paired_moire/uhdm/manifest.json"
    for name, pair in json.loads(manifest.read_bytes())["pairs"].items():
        obs, profile, truth, _ = read_pair(pair)
        h, w = obs.shape[:2]
        y, x = (h - 256) // 2, (w - 256) // 2
        region = np.s_[y:y + 256, x:x + 256]
        pixels = Image.fromarray(np.rint(obs[region] * 255).astype(np.uint8))
        yield "uhdm_center", name, truth[region], np.asarray(render_srgb(pixels, profile), np.float32) / 255, None


def run():
    model = exp.load_arm("D", 511)
    groups = {}
    modes = ("fixed_rank2", "rank2_or_opponent", "local_rank2_or_opponent")
    for group, name, clean, obs, roi in cases():
        def score(image):
            metrics = exp.evaluate_pair(image, clean)
            if roi:
                y, x, size = roi
                r = np.s_[y:y + size, x:x + size]
                metrics["roi_psnr"] = compute_psnr(image[r], clean[r])
            return metrics

        bypass = exp.infer(model, exp.tensor_features(exp.input_array(obs)))
        row = {"scene": name, "roi_y_x_size": roi, "input": score(obs), "cnn": score(bypass)}
        for mode in modes:
            filtered, peaks, detail = exp.estimate_gpu_varpro(obs, gate_cfg=exp.GateConfig(mode=mode))
            restored = exp.infer(model, exp.tensor_features(exp.input_array(filtered))) if peaks else bypass
            row[mode] = {**score(restored), "peaks": len(peaks), "checks": detail.get("local_checks", [])}
        groups.setdefault(group, []).append(row)
    result = {}
    for group, rows in groups.items():
        summary = {}
        for baseline in ("input", "cnn", *modes[:-1]):
            summary[baseline] = {}
            for metric in ("psnr", "roi_psnr"):
                if metric in rows[0][baseline]:
                    summary[baseline][metric] = exp.paired_bootstrap_ci(
                        [r[modes[-1]][metric] for r in rows], [r[baseline][metric] for r in rows])
        result[group] = {"summary_local_minus_baseline": summary, "rows": rows}
        print(group, len(rows), summary["rank2_or_opponent"]["psnr"], flush=True)
    path = exp.V3_ROOT / "results/exp3_local_texture.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    run()
