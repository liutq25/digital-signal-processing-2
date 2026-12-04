"""Single frozen natural-photo confirmation of the structured rank-two estimator."""
import argparse
from hashlib import sha256
from pathlib import Path

from paper_v3.experiments import exp8_cycle_confirmation as old
from paper_v3.experiments import exp9_data as data
from paper_v3.src.cycle_validation import estimate_validated_components
from paper_v3.src.structured_rank2 import estimate_structured_rank2
from PIL import Image
import numpy as np


NEGATIVES = (*old.NEGATIVES, "rank2_print", "rank2_panel")
CUBIC = ("CF", "CV", "flat_CF", "flat_CV")
OFFSET = 65536


def freeze(archive):
    rows, historical = data.select_sources(archive)
    files = dict(old.load_json(old.previous.OUT / "protocol.json")["files"])
    for path in (Path(__file__), Path(data.__file__), Path(old.__file__), old.exp.V3_ROOT / "src/cycle_validation.py",
                 old.exp.V3_ROOT / "src/structured_rank2.py", old.ROOT / "pnp_varpro.py"):
        files[path.resolve().relative_to(old.ROOT).as_posix()] = old.digest(path)
    rules = {**old.previous.CRITERIA,
             "protection": "Worst full-image PSNR difference vs CNN >= -1 dB in each of seven negative groups.",
             "flat_CF": "Lower bound of full PSNR difference vs Exp4 > -0.20 dB on contrast-compressed CF.",
             "flat_CV": "Lower bound of full PSNR difference vs Exp4 > -0.20 dB on contrast-compressed CV."}
    return {"sources": rows, "archive_sha256": data.ARCHIVE_SHA, "archive_url": data.URL,
            "excluded_historical_identities": historical, "seed": data.SEED, "draw_index_offset": OFFSET,
            "criteria": rules, "sample": "24 images from each BSDS500 train and test directory, wholly held out "
                    "from this project's training and development. Archive splits are strata, not training splits here.",
            "statistics": "One observation per photo and condition. Paired means and two-sided percentile "
                          "95% intervals from 5000 within-stratum photo resamples, seed 20261201. "
                          "Eight criteria assessed together. No interim evaluation or selection on BSDS.",
            "prior_confirmations": {s: old.digest(old.V3_RESULTS / s / "confirmation.json") for s in ("exp6", "exp7", "exp8")},
            "wavelet": old.load_json(old.OUT / "protocol.json")["wavelet"], "files": files}


def run(spec):
    for path, checksum in spec["files"].items():
        if old.digest(old.ROOT / path) != checksum:
            raise ValueError(f"Frozen dependency changed: {path}")
    model = old.load_cnn()
    ratio, strength = map(float, spec["wavelet"].split("/"))
    groups = {}
    for i, src in enumerate(spec["sources"]):
        path = data.DATA / src["path"]
        if old.digest(path) != src["sha256"]:
            raise ValueError(f"Changed BSDS source: {path}")
        clean = old.exp.center_crop_256(path, 256)
        for g, target, obs, mask, waves in data.cases(clean, spec["draw_index_offset"]+i):
            frame, kept, info = estimate_structured_rank2(obs, compare=True)
            inputs = {"cnn": obs, "previous": info["previous_output"], "structured": frame,
                      "wavelet": obs + strength*(old.wavelet_fft_destripe(obs, ratio_thresh=ratio)-obs)}
            if g in (*CUBIC, "rank2_mixed", "rank2_panel", "rank2_print"):
                inputs["exp8"] = estimate_validated_components(obs)[0]
            scores, predictions, cache = {}, {}, {}
            for method, value in inputs.items():
                key = sha256(value.tobytes()).digest()
                if key not in cache:
                    cache[key] = old.exp.infer(model, old.exp.tensor_features(old.exp.input_array(value)))
                predictions[method] = cache[key]
                scores[method] = old.score(cache[key], target, mask)
            row = {"domain": src["domain"], "scene": src["path"], "applied": len(kept), "branch": info["branch"],
                   "scores": scores}
            if waves is not None:
                row["signal_errors"] = {m: old.print_and_artifact_error(v, target, mask, waves)
                                        for m,v in predictions.items()}
            if i == 0 and g == "local":
                folder = data.OUT / "example"
                folder.mkdir(exist_ok=True)
                for label, img in (("observed", obs), ("target", target), ("cnn", predictions["cnn"])):
                    Image.fromarray(np.rint(img*255).astype(np.uint8)).save(folder / f"{label}.png")
                row["restored_rgb8_sha256"] = sha256(np.rint(predictions["structured"]*255).astype(np.uint8).tobytes()).hexdigest()
            groups.setdefault(g, []).append(row)
        if (i+1) % 8 == 0:
            print(f"Finished {i+1}/{len(spec['sources'])} BSDS photos", flush=True)
    report = {}
    for g, rows in groups.items():
        metrics = {f"{region}_vs_{ref}": old.paired(rows, "structured", ref, region)
                   for ref in rows[0]["scores"] if ref != "structured" for region in rows[0]["scores"]["cnn"]}
        if g == "rank2_mixed":
            for k in ("absolute_print_error", "artifact_residual"):
                metric = old.paired(rows, "structured", "cnn", k, "signal_errors")
                metrics[k] = {name: metric[name] for name in ("mean", "ci95", "domain_means")}
        report[g] = {"summary": metrics, "rows": rows}
    m = {g: block["summary"] for g,block in report.items()}
    passed = {"protection": all(m[g]["full_vs_cnn"]["worst"] >= -1 for g in NEGATIVES),
              "mixed": m["mixed"]["full_vs_cnn"]["ci95"][0] > 0,
              "local": m["local"]["inside_vs_cnn"]["ci95"][0] > 0 and m["local"]["full_vs_cnn"]["mean"] > 0,
              **{g: m[g]["full_vs_previous"]["ci95"][0] > -0.20 for g in CUBIC},
              "companion": (m["rank2_mixed"]["inside_vs_cnn"]["ci95"][0] > 0
                            and m["rank2_mixed"]["absolute_print_error"]["ci95"][1] < 0.10)}
    old.write_json(data.OUT / "confirmation.json", {"protocol_sha256": old.digest(data.OUT / "protocol.json"),
                                                   "passed": passed, "groups": report})
    print(passed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--archive", type=Path, help="Official BSR_bsds500.tgz file for initial selection")
    args = parser.parse_args()
    protocol = data.OUT / "protocol.json"
    if args.action == "freeze":
        if args.archive is None:
            parser.error("Supply --archive for selection")
        spec = freeze(args.archive)
        old.pin(protocol, spec)
        print("Frozen source count", len(spec["sources"]), "assigned draws from", spec["draw_index_offset"])
    else:
        run(old.load_json(protocol))
