"""Fixed-candidate amplitude ablation. Run as python -m paper_v3.experiments.exp4_regional_amplitude."""
from __future__ import annotations

import json
from dataclasses import dataclass

from paper_v3.experiments import exp1_positive_cone_ablation as exp
from paper_v3.experiments.exp3_local_texture import embedded_cases, real_cases
from paper_v3.src.regional_amplitude import (
    AMPLITUDE_MODES, GRID, MIN_RELATIVE_GAIN, MIN_SUPPORTED_TILES, fit_tile_gains, subtract_components,
)
from fetch_paired_moire import digest, write_json
from pnp_varpro import _phases_from_peaks

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass
class Case:
    group: str
    scene: str
    clean: np.ndarray
    observed: np.ndarray
    roi: tuple[int, int, int] | None = None
    # Evaluation only: decoded counterfactual with identical noise and no injected wave.
    no_stripe: np.ndarray | None = None
    injected: np.ndarray | None = None
    contains_wall: bool = False


def roi_mask(shape, roi):
    y, x, size = roi
    mask = np.zeros(shape[:2], dtype=bool)
    mask[y:y + size, x:x + size] = True
    return mask


def synthetic_cases(scenes, split, texture_seed, stripe_seed, placements=None):
    for i, item in enumerate(embedded_cases(scenes, texture_seed, placements)):
        name, scene, wall, wall_obs, patch, patch_obs, roi = item
        yield Case("full_smooth", name, wall, wall_obs, roi, wall_obs, contains_wall=True)
        yield Case("embedded_smooth", name, patch, patch_obs, roi, patch_obs, contains_wall=True)
        wave = exp.opponent_wave(scene.shape, i, stripe_seed)
        noise, _ = exp.stimuli(scene.shape, stripe_seed + i, 0)
        striped = [("opponent", scene, wave), ("embedded_with_opponent", patch, wave)]
        if split == "transfer":
            envelope = gaussian_filter(roi_mask(scene.shape, roi).astype(np.float32), 3)
            striped.append(("localized_opponent", scene, wave * envelope[:, :, None]))
        for group, clean, signal in striped:
            obs, _ = exp.encode(exp.compose(clean, noise, signal, 20, True), 75, 2)
            counterfactual, _ = exp.encode(exp.compose(clean, noise, signal, 20, False), 75, 2)
            yield Case(group, name, clean, obs, roi, counterfactual, signal, group == "embedded_with_opponent")


def phase_r2(phase, target, mask=None):
    """Fraction of centered RGB variance explained by the fitted phase alone."""
    angles = phase.ravel() if mask is None else phase[mask]
    rgb = (target.reshape(-1, 3) if mask is None else target[mask]).astype(np.float64)
    rgb -= rgb.mean(axis=0)
    basis = np.column_stack((np.cos(angles), np.sin(angles)))
    basis -= basis.mean(axis=0)
    projection = basis @ np.linalg.lstsq(basis, rgb, rcond=None)[0]
    return float(np.sum(projection ** 2) / max(np.sum(rgb ** 2), 1e-12))


def regional_mse(image, reference, mask):
    squared = np.mean((image.astype(np.float64) - reference) ** 2, axis=-1)
    values = {"full": squared.mean()}
    if mask is not None:
        values.update(inside=squared[mask].mean(), outside=squared[~mask].mean())
    return values


def score(image, clean, mask):
    return {k: float(-10 * np.log10(max(v, 1e-12))) for k, v in regional_mse(image, clean, mask).items()}


def measure(case, model):
    obs = case.observed
    fixed, peaks, info = exp.estimate_gpu_varpro(
        obs, gate_cfg=exp.GateConfig(mode="local_rank2_or_opponent"), return_components=True
    )
    waves = info["component_waves"]
    gains = fit_tile_gains(obs, waves)
    mask = roi_mask(obs.shape, case.roi) if case.roi is not None else None

    def denoise(rgb):
        return exp.infer(model, exp.tensor_features(exp.input_array(rgb)))

    bypass = denoise(obs)
    row = {"scene": case.scene, "roi_y_x_size": case.roi, "components": [],
           "input": score(obs, case.clean, mask), "cnn": score(bypass, case.clean, mask), "modes": {}}
    for j, (peak, phase) in enumerate(zip(peaks, _phases_from_peaks(obs.shape, peaks))):
        component = {"fit": peak, "tile_gains": gains[:, :, j].round(5).tolist(),
                     "support": int((gains[:, :, j] >= MIN_RELATIVE_GAIN).sum())}
        if case.contains_wall:
            component["wall_phase_r2_inside"] = phase_r2(phase, case.clean, mask)
        if case.injected is not None:
            support = mask if case.group == "localized_opponent" else None
            component["injected_phase_r2"] = phase_r2(phase, case.injected, support)
        row["components"].append(component)
    def measure_output(filtered, applied):
        restored = denoise(filtered) if any(applied) else bypass
        record = {"applied": applied, "psnr": score(restored, case.clean, mask)}
        if case.no_stripe is not None:
            mse = regional_mse(filtered, case.no_stripe, mask)
            record["counterfactual_rmse_255"] = {k: float(255 * np.sqrt(v)) for k, v in mse.items()}
        return record

    for mode in AMPLITUDE_MODES:
        filtered, applied = subtract_components(obs, waves, gains, mode)
        if mode == "global":
            np.testing.assert_allclose(filtered, fixed, rtol=0, atol=3e-6)
            filtered = fixed  # benchmark the actual existing inference output
        row["modes"][mode] = measure_output(filtered, applied)
    if case.injected is not None:
        # Retrospective diagnostic: labels can only veto a component already applied
        # by the blind supported-regional method. Keep its fitted gains and frequencies.
        blind = row["modes"]["supported_regional"]
        matches = [j for j, (keep, c) in enumerate(zip(blind["applied"], row["components"]))
                   if keep and c["injected_phase_r2"] >= 0.80]
        applied = [j in matches for j in range(len(peaks))]
        if applied == blind["applied"]:
            row["frequency_oracle"] = blind
        else:
            filtered, _ = subtract_components(obs, [waves[j] for j in matches], gains[:, :, matches], "regional")
            row["frequency_oracle"] = measure_output(filtered, applied)
    return row


def summarize(rows):
    output = {}
    for mode in AMPLITUDE_MODES:
        item = {"triggered": sum(any(r["modes"][mode]["applied"]) for r in rows)}
        for ref in ("cnn", "global", "supported_global"):
            paired = {}
            for region in rows[0]["cnn"]:
                a = [r["modes"][mode]["psnr"][region] for r in rows]
                b = [(r["cnn"] if ref == "cnn" else r["modes"][ref]["psnr"])[region] for r in rows]
                delta = np.subtract(a, b)
                paired[region] = {**exp.paired_bootstrap_ci(a, b), "worst": float(delta.min()),
                                  "q10": float(np.quantile(delta, 0.10))}
            item["vs_" + ref] = paired
        output[mode] = item
    if "frequency_oracle" in rows[0]:
        oracle = [r["frequency_oracle"]["psnr"]["full"] for r in rows]
        blind = [r["modes"]["supported_regional"]["psnr"]["full"] for r in rows]
        output["frequency_oracle"] = {
            "vs_cnn": exp.paired_bootstrap_ci(oracle, [r["cnn"]["full"] for r in rows]),
            "vs_supported_regional": exp.paired_bootstrap_ci(oracle, blind),
        }
    return output


def transfer_scenes():
    data = exp.REPO_ROOT / "data"
    dev = json.loads((data / "external_v2/manifest.json").read_bytes())["scenes"]
    confirm = json.loads((data / "external_benchmarks/manifest.json").read_bytes())["splits"]["confirm"]
    hashes = {r["sha256"] for r in confirm}
    if len(hashes) != 30 or hashes.intersection(r["sha256"] for r in dev):
        raise ValueError("Transfer scenes must be unique and disjoint from replay scenes")
    scenes, placements = [], []
    rng = np.random.default_rng(74101)
    for i, r in enumerate(confirm):
        path = exp.REPO_ROOT / r["path"]
        if digest(path) != r["sha256"]:
            raise ValueError(f"Unexpected content for {path}")
        scenes.append((r["name"], exp.center_crop_256(path, 256)))
        size = (128, 160, 192)[i % 3]
        y, x = rng.integers(0, 257 - size, size=2)
        placements.append((int(y), int(x), size))
    return synthetic_cases(scenes, "transfer", 74102, 74202, placements)


def main():
    folder = exp.V3_ROOT / "results"
    weight_file = exp.REPO_ROOT / "results/factorial/D_511.pt"
    checksum = digest(weight_file)
    frozen = json.loads(weight_file.with_name("frozen_weights.json").read_bytes())["weights"]
    if frozen[weight_file.name] != checksum:
        raise ValueError("Unexpected CNN weights")
    model = exp.load_arm("D", 511)
    previous = json.loads((folder / "exp3_local_texture.json").read_bytes())
    old_scores = {(g, r["scene"]): r for g, data in previous.items() for r in data["rows"]}
    scenes = exp.load_v2_scenes()
    groups = {}
    splits = {
        "replay": synthetic_cases(scenes, "replay", 59407, 59410),
        "transfer": transfer_scenes(),
        "general_cubic": (Case("general_cubic", name, target, obs) for name, target, obs
                          in exp.build_regime_d_cubic_chromatic(scenes)),
        "real": (Case(group, name, target, obs) for group, name, target, obs, _ in real_cases()),
    }
    for split, cases in splits.items():
        for case in cases:
            row = measure(case, model)
            if split in ("replay", "real"):
                key = "opp_" + case.scene if case.group in ("opponent", "embedded_with_opponent") else case.scene
                old = old_scores[case.group, key]
                prior = old["local_rank2_or_opponent"]
                delta = row["modes"]["global"]["psnr"]["full"] - prior["psnr"]
                if abs(delta) > 0.001 or len(row["components"]) != prior["peaks"]:
                    raise AssertionError(f"Prior inference changed for {case.group}/{key}: {delta:+.5f} dB")
            group_key = f"{split}/{case.group}"
            groups.setdefault(group_key, []).append(row)
            if len(groups[group_key]) == 30:
                print(f"Measured {group_key}: 30 scenes", flush=True)
    output = {
        "protocol": {"cnn": weight_file.name, "cnn_sha256": checksum, "gate": "local_rank2_or_opponent",
                     "tile_grid": GRID, "min_relative_gain": MIN_RELATIVE_GAIN,
                     "min_supported_tiles": MIN_SUPPORTED_TILES,
                     "diagnostic_only": "Veto applied peaks explaining less than 80% of injected RGB variance. Same regional gains.",
                     "transfer_manifest": "data/external_benchmarks/manifest.json#splits.confirm",
                     "transfer_seeds_placement_texture_stripe": [74101, 74102, 74202],
                     "cases": sum(map(len, groups.values()))},
        "groups": {g: {"summary": summarize(rows), "rows": rows} for g, rows in groups.items()},
    }
    path = folder / "exp4_regional_amplitude.json"
    write_json(path, output)


if __name__ == "__main__":
    main()
