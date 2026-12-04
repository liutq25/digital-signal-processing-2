"""Freeze and score a scene-paired confirmation of the component-wise periodic estimator."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from paper_v3.experiments import exp1_positive_cone_ablation as exp
from paper_v3.experiments import exp6_rank_confirmation as rank
from paper_v3.experiments.exp4_regional_amplitude import score
from paper_v3.experiments.exp5_context_study import load_cnn, summarize
from paper_v3.src.adaptive_varpro import FROZEN_CONTEXT
from paper_v3.src.classical_baselines import wavelet_fft_destripe
from paper_v3.src.component_varpro import estimate_components
from paper_v3.src.contextual_varpro import estimate_contextual_varpro
from paper_v3.src.setup_workspace import compute_dhash
from fetch_paired_moire import digest, pin, write_json
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


ROOT = exp.REPO_ROOT
OUT = exp.V3_ROOT / "results/exp7"
V3_RESULTS = OUT.parent
SEED = 782951
QUOTAS = {"ants": 13, "bees": 35}
NEGATIVES = ("plain", "full_texture", "embedded_texture", "companion_only")
CRITERIA = {
    "protection": "Worst full-image PSNR difference from CNN >= -1 dB in each negative group.",
    "mixed": "Lower two-sided 95% paired bound on full-image PSNR gain over CNN > 0.",
    "local": "Lower paired bound on masked PSNR gain over CNN > 0 and mean full-image gain > 0.",
    "CF": "Lower paired bound on full-image PSNR difference from Exp4 > -0.20 dB.",
    "CV": "Lower paired bound on full-image PSNR difference from Exp4 > -0.20 dB.",
    "companion": "With a rank-two artifact on a printed panel, lower bound on panel PSNR gain over CNN > 0 "
                 "and upper bound on extra absolute print-amplitude error vs CNN < 0.10 of true amplitude.",
}


def load_json(path):
    return json.loads(path.read_bytes())


def choose_sources(folder):
    hashes, prints = set(), set()

    def remember(path, expected=None):
        value = digest(path)
        if expected is not None and value != expected:
            raise ValueError(f"Historical source changed: {path}")
        if value not in hashes:
            with Image.open(path) as im:
                prints.add(int(compute_dhash(im), 16))
            hashes.add(value)

    for rows in load_json(V3_RESULTS / "dataset_manifest.json")["splits"].values():
        for row in rows:
            remember(ROOT / (row.get("abs_path") or row["rel_path"]), row["sha256"])
    for study in ("factorial", "stripe_ablation", "cubic"):
        for row in load_json(ROOT / f"results/{study}/protocol.json")["scenes"]:
            remember(folder / "val" / row["path"], row["sha256"])
    for split in load_json(V3_RESULTS / "exp5/protocol.json")["sources"].values():
        for path, expected in split.items():
            remember(ROOT / path, expected)
    for row in load_json(V3_RESULTS / "exp6/protocol.json")["sources"]:
        remember(folder / "val" / row["path"], row["sha256"])
    for i in range(40):
        remember(ROOT / f"data/test_clean/{i:04}.png")

    counts = {"historical_hashes": len(hashes), "historical_dhashes": len(prints)}
    photos = []
    for category, quota in QUOTAS.items():
        candidates = [p for split in ("train", "val") for p in (folder / split / category).glob("*.jpg")]
        candidates.sort(key=lambda p: sha256(("exp7/" + p.relative_to(folder).as_posix()).encode()).digest())
        selected = []
        for path in candidates:
            value = digest(path)
            if value in hashes:
                continue
            with Image.open(path) as im:
                if min(im.size) < 160:
                    continue
                fingerprint = int(compute_dhash(im), 16)
            nearest = min((fingerprint ^ old).bit_count() for old in prints)
            if nearest <= 6:
                continue
            selected.append(dict(path=path.relative_to(folder).as_posix(), category=category, sha256=value,
                                 dhash=f"{fingerprint:016x}", nearest_dhash_at_selection=nearest))
            hashes.add(value)
            prints.add(fingerprint)
            if len(selected) == quota:
                break
        if len(selected) != quota:
            raise ValueError(f"Only {len(selected)} eligible {category} photos")
        photos.extend(selected)
    photos.sort(key=lambda row: sha256(("exp7/draw-order/" + row["path"]).encode()).digest())
    return photos, counts


def companion_cases(clean, index):
    """The same native printed panel with and without an independent chromatic rank-two field."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, index, 73]))
    y, x = np.mgrid[:256, :256] / 256 - 0.5
    pos = (x, -x, y, -y)[index % 4]
    mask = pos < rng.uniform(-0.05, 0.25)
    envelope = gaussian_filter(mask.astype(np.float32), 2.0)[..., None]
    color = rng.uniform(0.32, 0.68, 3)
    unprinted = (color * (1 + rng.uniform(-0.2, 0.2)*y + rng.uniform(-0.2, 0.2)*x)[..., None]).astype(np.float32)
    wall = (unprinted + rank.wave_field(y, x, rng)).clip(0, 1)
    target = clean*(1-envelope) + wall*envelope
    native = (wall - unprinted)*envelope
    angle = rng.uniform(0, 2*np.pi)
    u, v = x*np.cos(angle) + y*np.sin(angle), y*np.cos(angle) - x*np.sin(angle)
    phase = 2*np.pi*(rng.uniform(14, 27)*u + rng.uniform(-5, 5)*u**3 + rng.uniform(-2, 2)*u*v)
    offsets = rng.uniform(0, 2*np.pi) + np.arange(3)*2*np.pi/3
    artifact = (rng.uniform(0.09, 0.15)*np.cos(phase[..., None] + offsets)).astype(np.float32)
    noise = rng.normal(size=clean.shape).astype(np.float32)
    sigma, quality = int(rng.choice([12, 18, 25])), int(rng.choice([70, 80, 90]))
    for name, signal in (("companion_only", np.zeros_like(artifact)), ("rank2_mixed", artifact)):
        observed, _ = exp.encode(exp.compose(target, noise, signal, sigma, True), quality, 2)
        yield name, target, observed, mask, (native, artifact) if name == "rank2_mixed" else None


def print_and_artifact_error(prediction, target, mask, waves):
    # Regress the RGB error on both known signals inside the panel, after removing RGB offsets.
    def centered(frame):
        pixels = frame[mask].astype(np.float64)
        return (pixels - pixels.mean(axis=0)).ravel()
    design = np.stack([centered(wave) for wave in waves], axis=1)
    coeff, _, rank_fit, _ = np.linalg.lstsq(design, centered(prediction - target), rcond=None)
    if rank_fit != 2:
        raise ValueError("The diagnostic requires two independent signal templates")
    return {"absolute_print_error": abs(float(coeff[0])), "artifact_residual": float(coeff[1])}


def protocol(folder):
    sources, audit = choose_sources(folder)
    files = [
        Path(__file__).resolve().relative_to(ROOT).as_posix(),
        *("paper_v3/src/" + name + ".py" for name in (
            "component_varpro", "contextual_varpro", "adaptive_varpro", "gpu_varpro", "positive_cone_gate",
            "regional_amplitude", "metrics_v3", "classical_baselines", "setup_workspace")),
        *("paper_v3/experiments/" + name + ".py" for name in (
            "exp1_positive_cone_ablation", "exp4_regional_amplitude", "exp5_context_study", "exp6_rank_confirmation")),
        "cubic_study.py", "stripe_ablation.py", "factorial_confirm.py", "factorial_train.py", "train_jpeg_course.py",
        "run_paper_supplements.py", "jpeg_restoration.py", "tiny_cnn.py", "results/checkpoints/course_cnn.pth",
        "results/factorial/D_511.pt", "paper_v3/results/exp6/wavelet_selection.json",
    ]
    return {"seed": SEED, "sources": sources, "category_counts": dict(Counter(r["category"] for r in sources)),
            "deduplication": {**audit, "excluded_dhash_distance_at_most": 6}, "criteria": CRITERIA,
            "sampling": "One center crop per photo, paired across ten conditions. Each condition analyzed separately. "
                        "5000 scene bootstrap draws, percentile two-sided 95% CI, seed 20261201. All criteria must pass.",
            "weights": "Frozen CourseCNN D_511 for all methods.",
            "wavelet": load_json(V3_RESULTS / "exp6/wavelet_selection.json")["choice"],
            "files": {p: digest(ROOT / p) for p in files}}


def measure(model, group, target, obs, mask, waves, wavelet, example):
    filtered, peaks, info = estimate_components(obs, compare=True)
    previous = info["previous_output"]
    if info["whole_image_rank_rule"]:
        whole_image = previous
    elif info["branch"] == "context":
        whole_image = filtered
    else:
        whole_image = estimate_contextual_varpro(obs, config=FROZEN_CONTEXT)[0]
    ratio, strength = wavelet
    damped = obs + strength*(wavelet_fft_destripe(obs, ratio_thresh=ratio) - obs)
    frames = {"cnn": obs, "previous": previous, "exp6": whole_image, "components": filtered, "wavelet": damped}
    outputs, cache = {}, {}
    for label, frame in frames.items():
        key = sha256(frame.tobytes()).digest()
        if key not in cache:
            cache[key] = exp.infer(model, exp.tensor_features(exp.input_array(frame)))
        outputs[label] = cache[key]
    row = {"branch": info["branch"], "applied": len(peaks), "reference_candidates": info["reference_candidates"],
           "reference_kept": info.get("reference_kept"), "scores": {k: score(v, target, mask) for k,v in outputs.items()}}
    if waves is not None:
        row["signal_errors"] = {k: print_and_artifact_error(v, target, mask, waves) for k,v in outputs.items()}
    if example and group == "rank2_mixed":
        folder = OUT / "example"
        folder.mkdir(exist_ok=True)
        for name, image in (("observed", obs), ("target", target)):
            Image.fromarray(np.rint(image*255).astype(np.uint8)).save(folder / f"{name}.png")
        row["restored_rgb8_sha256"] = sha256(np.rint(outputs["components"]*255).astype(np.uint8).tobytes()).hexdigest()
    return row


def run(folder, spec):
    model = load_cnn()
    wavelet = tuple(map(float, spec["wavelet"].split("/")))
    groups = {}
    for i, source in enumerate(spec["sources"]):
        path = folder / source["path"]
        if digest(path) != source["sha256"]:
            raise ValueError(f"Source changed: {path}")
        clean = exp.center_crop_256(path, 256)
        cells = [(*case, None) for case in rank.cases(clean, SEED + i)]
        cells.extend(companion_cases(clean, i))
        for group, target, obs, mask, waves in cells:
            row = measure(model, group, target, obs, mask, waves, wavelet, i == 0)
            groups.setdefault(group, []).append({"scene": source["path"], **row})
        if (i+1) % 6 == 0:
            print(f"Finished {i+1}/{len(spec['sources'])} photos", flush=True)
    result = {}
    for group, rows in groups.items():
        summary = summarize(rows)["components"]
        for label in ("exp6", "wavelet"):
            summary["full_vs_" + label] = exp.paired_bootstrap_ci(
                [r["scores"]["components"]["full"] for r in rows], [r["scores"][label]["full"] for r in rows])
        result[group] = {"summary": summary, "rows": rows}
    metrics = {k: v["summary"] for k,v in result.items()}
    hard_rows = groups["rank2_mixed"]
    for metric in ("absolute_print_error", "artifact_residual"):
        metrics["rank2_mixed"][metric + "_vs_cnn"] = exp.paired_bootstrap_ci(
            [r["signal_errors"]["components"][metric] for r in hard_rows],
            [r["signal_errors"]["cnn"][metric] for r in hard_rows])
    passed = {
        "protection": all(metrics[g]["full_vs_cnn"]["worst"] >= -1 for g in NEGATIVES),
        "mixed": metrics["mixed"]["full_vs_cnn"]["ci95"][0] > 0,
        "local": metrics["local"]["inside_vs_cnn"]["ci95"][0] > 0 and metrics["local"]["full_vs_cnn"]["mean"] > 0,
        **{g: metrics[g]["full_vs_previous"]["ci95"][0] > -0.20 for g in ("CF", "CV")},
        "companion": (metrics["rank2_mixed"]["inside_vs_cnn"]["ci95"][0] > 0
                      and metrics["rank2_mixed"]["absolute_print_error_vs_cnn"]["ci95"][1] < 0.10),
    }
    write_json(OUT / "confirmation.json", {"protocol_sha256": digest(OUT / "protocol.json"),
                                            "passed": passed, "groups": result})
    print(passed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--data", type=Path, default=Path("D:/hymenoptera_data"))
    args = parser.parse_args()
    spec = protocol(args.data)
    if args.action == "run" and not (OUT / "protocol.json").is_file():
        parser.error("Freeze the protocol first")
    pin(OUT / "protocol.json", spec)
    if args.action == "freeze":
        print("Frozen photos", spec["category_counts"], spec["deduplication"])
    else:
        run(args.data, spec)
