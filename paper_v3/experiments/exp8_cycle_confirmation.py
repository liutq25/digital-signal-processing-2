"""Freeze a two-domain test for cross-cycle prediction after the Exp7 negative-control failure."""
import argparse
from hashlib import sha256
from pathlib import Path

from paper_v3.experiments import exp7_component_confirmation as previous
from paper_v3.experiments.exp7_component_confirmation import (
    ROOT, V3_RESULTS, companion_cases, digest, exp, load_cnn, load_json, pin, print_and_artifact_error, rank,
    score, wavelet_fft_destripe, write_json,
)
from paper_v3.src.cycle_validation import MIN_CYCLE_SCORE, estimate_validated_components
from prepare_paper_datasets import dhash64
from PIL import Image
import numpy as np


OUT = V3_RESULTS / "exp8"
SEED = 931720
N_PER_DOMAIN = 24
NEGATIVES = (*previous.NEGATIVES, "unmodified")
# One view per named subject. Include actual cloth, brick and carpet among the negative controls.
TEXTURES = ("images/imdata/fabric.png", "images/imdata/threads.png",
            "vision/visiondata/bricks.jpg", "vision/visiondata/carpet.jpg")
NAMED_SAMPLES = {
    "images/imdata": ("autumn.tif", "baby.jpg", "board.tif", "canoe.tif", "coloredChips.png", "flamingos.jpg",
                      "foggyroad.jpg", "football.jpg", "forest.tif", "gantrycrane.png", "greens.jpg", "hallway.jpg",
                      "hotcoffee.tif", "indiancorn.jpg", "kids.tif", "kobi.png", "llama.jpg", "onion.png",
                      "parkavenue.jpg", "peacock.jpg", "pears.png", "pillsetc.png", "sevilla.jpg", "sherlock.jpg",
                      "strawberries.jpg", "trailer.jpg", "wagon.jpg", "yellowlily.jpg"),
    "vision/visiondata": ("boats.png", "clutteredDesk.jpg", "coffeeMachine.jpg", "elephant.jpg", "keypad.jpg",
                          "posters.jpg", "stapleRemover.jpg", "yellowstone_left.png"),
}


def choose_sources(insects, toolbox):
    old_hashes, old_prints = set(), set()

    def exclude(path):
        hashed = digest(path)
        if hashed not in old_hashes:
            old_hashes.add(hashed)
            old_prints.add(dhash64(path))

    for items in load_json(V3_RESULTS / "dataset_manifest.json")["splits"].values():
        for row in items:
            exclude(ROOT / (row.get("abs_path") or row["rel_path"]))
    for path in (insects / "val").rglob("*.jpg"):
        exclude(path)
    for row in load_json(previous.OUT / "protocol.json")["sources"]:
        exclude(insects / row["path"])
    for name in ("external_benchmarks", "external_v2", "final_kodak", "test_clean"):
        for path in (ROOT / "data" / name).rglob("*.png"):
            exclude(path)
    for path in ROOT.glob("*.png"):
        exclude(path)

    def order(path):
        return sha256(("exp8/photos/" + path).encode()).digest()

    bee_pool = sorted((p.relative_to(insects).as_posix() for p in (insects / "train/bees").glob("*.jpg")), key=order)
    mixed_pool = sorted((f"{d}/{p}" for d, names in NAMED_SAMPLES.items() for p in names), key=order)
    selected = {}
    historical_counts = {"sha256": len(old_hashes), "dhash": len(old_prints)}
    for domain, folder, candidates in (("bees", insects, bee_pool), ("toolbox", toolbox, [*TEXTURES, *mixed_pool])):
        pool = []
        for name in candidates:
            path = folder / name
            value, fp = digest(path), dhash64(path)
            if value in old_hashes or min((fp ^ v).bit_count() for v in old_prints) <= 6:
                continue
            with Image.open(path) as im:
                if min(im.size) < 160:
                    continue
            pool.append({"domain": domain, "path": name, "sha256": value, "dhash": f"{fp:016x}"})
            old_hashes.add(value)
            old_prints.add(fp)
            if len(pool) == N_PER_DOMAIN:
                break
        if len(pool) != N_PER_DOMAIN:
            raise ValueError(f"Only {len(pool)} eligible sources in {domain}")
        selected[domain] = pool
    return [p for pair in zip(selected["bees"], selected["toolbox"], strict=True) for p in pair], historical_counts


def study_protocol(insects, toolbox):
    rows, historical = choose_sources(insects, toolbox)
    parent = load_json(previous.OUT / "protocol.json")
    current_files = {name: digest(ROOT / name) for name in parent["files"]}
    if current_files != parent["files"]:
        raise ValueError("A frozen Exp7 dependency has changed")
    rules = {**previous.CRITERIA, "protection": previous.CRITERIA["protection"] + " Include unmodified inputs."}
    return {"sources": rows, "excluded_historical_identities": historical, "seed": SEED, "criteria": rules,
            "cycle_score_minimum": MIN_CYCLE_SCORE, "domains": {"bees": N_PER_DOMAIN, "toolbox": N_PER_DOMAIN},
            "design": "48 unique identities, both domains equally represented, 11 conditions per photo. "
                      "Two-sided 95% bootstrap percentile intervals, 5000 draws with seed 20261201, "
                      "resample photos within each domain, equal domain weights. All six rules must pass. "
                      "One confirmatory evaluation of the revision prompted by Exp7. Report all prior attempts.",
            "exp7_protocol_sha256": digest(previous.OUT / "protocol.json"),
            "inference_sha256": digest(exp.V3_ROOT / "src/cycle_validation.py"),
            "phase_code_sha256": digest(ROOT / "pnp_varpro.py"),
            "code": digest(Path(__file__)), "wavelet": parent["wavelet"]}


def paired(rows, label, ref, region="full", field="scores"):
    domains = sorted({r["domain"] for r in rows})
    data = [[r[field][label][region] - r[field][ref][region] for r in rows if r["domain"] == d] for d in domains]
    if len(set(map(len, data))) != 1 or not data:
        raise ValueError("Expected balanced domains")
    rng = np.random.default_rng(20261201)
    means = [np.asarray(a)[rng.integers(0, len(a), (5000, len(a)))].mean(1) for a in data]
    delta = np.asarray(data)
    return {"mean": float(delta.mean()), "ci95": np.percentile(np.mean(means, axis=0), [2.5, 97.5]).tolist(),
            "worst": float(delta.min()), "loss_gt_1db": int((delta < -1).sum()), "wins": int((delta > 1e-8).sum()),
            "domain_means": dict(zip(domains, delta.mean(1).tolist(), strict=True))}


def study_cases(clean, i):
    for case in rank.cases(clean, SEED+i):
        yield *case, None
    yield from companion_cases(clean, SEED+i)
    yield "unmodified", clean, clean, None, None


def measure(model, observed, target, mask, waves, ratio, strength):
    filtered, peaks, info = estimate_validated_components(observed, compare=True)
    damped = observed + strength*(wavelet_fft_destripe(observed, ratio_thresh=ratio) - observed)
    frames = {"cnn": observed, "previous": info["previous_output"], "exp7": info["exp7_output"],
              "cycles": filtered, "wavelet": damped}
    outputs, scores = {}, {}
    for label, frame in frames.items():
        key = sha256(frame.tobytes()).digest()
        if key not in outputs:
            outputs[key] = exp.infer(model, exp.tensor_features(exp.input_array(frame)))
        scores[label] = outputs[key]
    row = {"scores": {k: score(v, target, mask) for k,v in scores.items()}, "branch": info["branch"],
           "applied": len(peaks), "cycle_scores": info.get("cross_cycle_scores", [])}
    if waves is not None:
        row["signal_errors"] = {k: print_and_artifact_error(v, target, mask, waves) for k,v in scores.items()}
    return row, scores["cycles"]


def run(spec, folders):
    model = load_cnn()
    ratio, strength = map(float, spec["wavelet"].split("/"))
    groups = {}
    for i, source in enumerate(spec["sources"]):
        path = folders[source["domain"]] / source["path"]
        if digest(path) != source["sha256"]:
            raise ValueError(f"Changed input: {path}")
        clean = exp.center_crop_256(path, 256)
        for g,target,obs,mask,waves in study_cases(clean, i):
            row, restored = measure(model, obs, target, mask, waves, ratio, strength)
            if i == 0 and g == "local":
                sample = OUT / "example"
                sample.mkdir(exist_ok=True)
                for name, frame in (("observed", obs), ("target", target)):
                    Image.fromarray(np.rint(frame*255).astype(np.uint8)).save(sample / f"{name}.png")
                row["restored_rgb8_sha256"] = sha256(np.rint(restored*255).astype(np.uint8).tobytes()).hexdigest()
            groups.setdefault(g, []).append({"scene": source["path"], "domain": source["domain"], **row})
        if (i+1) % 8 == 0:
            print(f"Finished {i+1}/{len(spec['sources'])} photos", flush=True)
    report = {}
    for g, rows in groups.items():
        summary = {f"{region}_vs_{ref}": paired(rows, "cycles", ref, region)
                   for ref in ("cnn", "previous", "exp7", "wavelet") for region in rows[0]["scores"]["cnn"]}
        if g == "rank2_mixed":
            for metric in ("absolute_print_error", "artifact_residual"):
                summary[metric] = paired(rows, "cycles", "cnn", metric, "signal_errors")
        report[g] = {"summary": summary, "rows": rows}
    m = {g: result["summary"] for g, result in report.items()}
    passed = {"protection": all(m[g]["full_vs_cnn"]["worst"] >= -1 for g in NEGATIVES),
              "mixed": m["mixed"]["full_vs_cnn"]["ci95"][0] > 0,
              "local": m["local"]["inside_vs_cnn"]["ci95"][0] > 0 and m["local"]["full_vs_cnn"]["mean"] > 0,
              **{g: m[g]["full_vs_previous"]["ci95"][0] > -0.20 for g in ("CF", "CV")},
              "companion": (m["rank2_mixed"]["inside_vs_cnn"]["ci95"][0] > 0
                            and m["rank2_mixed"]["absolute_print_error"]["ci95"][1] < 0.10)}
    write_json(OUT / "confirmation.json", {"protocol_sha256": digest(OUT / "protocol.json"),
                                           "passed": passed, "groups": report})
    print(passed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--insects", type=Path, default=Path("D:/hymenoptera_data"))
    parser.add_argument("--toolbox", type=Path, default=Path("D:/MATLAB/toolbox"))
    args = parser.parse_args()
    spec = study_protocol(args.insects, args.toolbox)
    if args.action == "run" and not (OUT / "protocol.json").exists():
        parser.error("Freeze the protocol first")
    pin(OUT / "protocol.json", spec)
    if args.action == "freeze":
        print("Frozen domains", spec["domains"], "excluded", spec["excluded_historical_identities"])
    else:
        run(spec, {"bees": args.insects, "toolbox": args.toolbox})
