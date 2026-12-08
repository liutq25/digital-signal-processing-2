"""Measure paired image-quality changes and residual simulated stripe amplitude."""
import argparse
from pathlib import Path
from statistics import fmean

import numpy as np

from fetch_paired_moire import digest, write_json
from paper_v3.experiments.stripe_gallery_render import OUT, ROOT, folder_for, pixels, verify
from paper_v3.src import metrics_v3


REPORT = ROOT / "paper_v3/results/stripe_gallery/metrics"
TOLERANCE = 1e-8
METRICS = dict(psnr=1, ssim=1, ciede2000=-1, grad_l1=-1)
GROUPS = {
    "synthetic_all": "仿真总体",
    "regular": "等距彩条",
    "flicker": "卷帘频闪",
    "moire": "类莫尔纹",
    "gaussian": "高斯噪声",
    "gaussian_iid": "独立高斯",
    "gaussian_correlated": "方向相关高斯",
    "real_all": "实拍总体",
    "real": "Bricker 实拍",
    "rifle": "RIFLE 实拍",
}


def stripe_basis(key, params, reference):
    """Known spatial basis for synthetic stripes, with both phase quadratures."""
    h, w = reference.shape[:2]
    yy, xx = np.indices((h, w), dtype=np.float64)
    if key == "flicker":
        coord = yy / h if params["axis"] == "horizontal" else xx / w
        phase = 2 * np.pi * params["cycles"] * coord
        return {"flicker": np.stack([np.cos(phase), np.sin(phase), np.cos(2 * phase), np.sin(2 * phase)], axis=-1)}

    x, y = (xx - (w - 1) / 2) / w, (yy - (h - 1) / 2) / h
    cosine, sine = np.cos(params["angle_radians"]), np.sin(params["angle_radians"])
    carrier = (x * cosine + y * sine) * params["cycles"]
    envelope = np.ones_like(x)
    if key == "moire":
        rng = np.random.default_rng(params["seed"])
        # Replay the archived generator draws up to its two curvature coefficients.
        for name, low, high in (("angle_radians", .30, 1.05), ("cycles", 13, 22), ("phase", 0, 2 * np.pi)):
            if rng.uniform(low, high) != params[name]:
                raise ValueError(f"Seed does not reproduce the recorded {name}")
        carrier += rng.uniform(6, 13) * (x**3 - y**3) + rng.uniform(1, 5) * x * y
        envelope = .78 * (.85 + .27 * np.cos(2 * np.pi * y))
    phase = 2 * np.pi * carrier
    bases = {"main": envelope[..., None] * np.stack([np.cos(phase), np.sin(phase)], axis=-1)}
    if key == "moire":
        secondary = 2 * np.pi * params["secondary_cycles"] * (y * cosine - x * sine + .7 * x * y)
        bases["secondary"] = np.stack([np.cos(secondary), np.sin(secondary)], axis=-1)
    return bases


def stripe_ratios(key, params, images, reference):
    bases = stripe_basis(key, params, reference)
    basis_matrix = np.concatenate(list(bases.values()), axis=-1).reshape(reference.shape[0] * reference.shape[1], -1)
    errors = np.stack([im - reference for im in images.values()], axis=-1).reshape(-1, 3, len(images))
    reference = reference.reshape(-1, 3)
    powers = {label: np.zeros(len(images)) for label in bases}
    for channel in range(3):
        basis = basis_matrix * reference[:, channel, None] if key == "flicker" else basis_matrix
        centered = basis - basis.mean(axis=0)
        error = errors[:, channel, :].astype(np.float64)
        coef, _, rank, _ = np.linalg.lstsq(centered, error - error.mean(axis=0), rcond=None)
        if rank != centered.shape[1]:
            raise ValueError("Rank-deficient synthetic stripe basis")
        start = 0
        for label, component in bases.items():
            stop = start + component.shape[-1]
            pattern = centered[:, start:stop] @ coef[start:stop, :]
            powers[label] += np.mean(pattern**2, axis=0)
            start = stop
    scores = {}
    input_index = tuple(images).index("input")
    for label, power in powers.items():
        amplitude = np.sqrt(power / 3)
        input_amplitude = amplitude[input_index]
        if input_amplitude < 1e-6:
            raise ValueError("Expected measurable stripe amplitude in the input")
        scores[label] = {
            variant: {"rms": float(rms), "pct_of_input": float(100 * rms / input_amplitude)}
            for variant, rms in zip(images, amplitude, strict=True)
        }
    return scores


def measure(key, row):
    folder = folder_for(key, row)
    reference = pixels(folder / "reference.png").astype(np.float32) / 255
    variants = ("input", "output", "cnn") if "cnn" in row["psnr"] else ("input", "output")
    uint8_images = {variant: pixels(folder / f"{variant}.png") for variant in variants}
    images = {variant: im.astype(np.float32) / 255 for variant, im in uint8_images.items()}
    scores = {}
    for variant, im in images.items():
        identical = next((old for old in scores if np.array_equal(uint8_images[variant], uint8_images[old])), None)
        if identical is not None:
            scores[variant] = scores[identical].copy()
            continue
        scores[variant] = dict(
            psnr=row["psnr"][variant],
            ssim=metrics_v3.compute_ssim(im, reference),
            ciede2000=metrics_v3.compute_ciede2000(im, reference),
            grad_l1=metrics_v3.compute_gradient_l1(im, reference),
        )
    record = dict(group=key, case=row["case"], scores=scores)
    if key == "gaussian":
        record["subgroup"] = "gaussian_correlated" if row["parameters"]["correlation_sigma_xy"] else "gaussian_iid"
    if "accepted" in row["diagnostic"]:
        record["applied"] = row["diagnostic"]["accepted"]
    if key in ("regular", "moire", "flicker"):
        record["stripe"] = stripe_ratios(key, row["parameters"], images, reference)
    return record


def deltas(rows, metric, baseline):
    """Improvement is positive regardless of the direction of the raw metric."""
    return np.array([METRICS[metric] * (row["scores"]["output"][metric] - row["scores"][baseline][metric])
                     for row in rows if baseline in row["scores"]])


def grouped(rows):
    return {
        key: [row for row in rows if row["group"] == key or row.get("subgroup") == key
              or (key == "synthetic_all" and row["group"] in ("regular", "flicker", "moire", "gaussian"))
              or (key == "real_all" and row["group"] in ("real", "rifle"))]
        for key in GROUPS
    }


def describe(values):
    size = len(values)
    return dict(n=size, mean=float(np.mean(values)), median=float(np.median(values)),
                min=float(np.min(values)), max=float(np.max(values)),
                iqr=np.percentile(values, [25, 75]).tolist())


def compare(rows, baseline):
    data = {}
    eligible = [r["scores"] for r in rows if baseline in r["scores"]]
    if not eligible:
        return data
    for metric in METRICS:
        change = deltas(rows, metric, baseline)
        wins = int(np.count_nonzero(change > TOLERANCE))
        losses = int(np.count_nonzero(change < -TOLERANCE))
        data[metric] = dict(**describe(change), baseline_mean=fmean(s[baseline][metric] for s in eligible),
                            output_mean=fmean(s["output"][metric] for s in eligible),
                            better=wins, same=len(change) - wins - losses, worse=losses)
    return data


def summarize(rows):
    by_group = {}
    for key, subset in grouped(rows).items():
        by_group[key] = dict(n=len(subset), vs_input=compare(subset, "input"), vs_cnn=compare(subset, "cnn"))
        if key == "flicker":
            by_group[key]["applied_only"] = compare([row for row in subset if row["applied"]], "input")
            by_group[key]["applied_count"] = sum(row["applied"] for row in subset)
        if key in ("regular", "flicker", "moire"):
            by_group[key]["stripe_residual_pct"] = {
                label: {variant: describe([r["stripe"][label][variant]["pct_of_input"] for r in subset])
                        for variant in scores}
                for label, scores in subset[0]["stripe"].items()
            }
    return by_group


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    args = parser.parse_args()
    real, groups = verify()
    rows = []
    for key, subset in (real | groups).items():
        rows.extend(measure(key, row) for row in subset)
        print(f"{key}: {len(subset)} rows measured", flush=True)
    provenance = {key: digest(OUT / key / "results.json") for key in ("real", "rifle", "synthetic")}
    write_json(args.report_dir / "per_case.json", dict(gallery_result_sha256=provenance, rows=rows))
    write_json(args.report_dir / "summary.json", dict(gallery_result_sha256=provenance,
                                           positive_is_better=True, tolerance=TOLERANCE, groups=summarize(rows)))
