"""Device-protective calibration on the original grid, with one untouched reserve evaluation."""
import argparse
import json
from pathlib import Path

from paper_v3.experiments import exp11_screen_transfer as study
from paper_v3.src.real_screen import use_cnn
from fetch_paired_moire import digest, pin, write_json


OUT = study.OUT
LOCK = OUT/"guarded_design.json"


def freeze():
    development = json.loads(study.DEVELOPMENT.read_bytes())
    # The original rule selected the already tested always-on pilot. Restrict the same
    # development grid to settings that also protect each device's observed texture and RGB.
    eligible = [r for r in development["sweep"] if r["feasible"] and all(
        value >= 0 for metric in ("full", "texture") for group in r[metric].values() for value in group.values())]
    best = max(eligible, key=lambda row: round(row["objective"], 9))
    if development["cutoff"] != 0 or best["cutoff"] in (0, None):
        raise ValueError("The amendment needs an all-on original and a distinct conditional candidate")
    paths = (Path(__file__).resolve(), study.DESIGN, study.DEVELOPMENT)
    spec = dict(files={p.relative_to(study.ROOT).as_posix(): digest(p) for p in paths},
                initial_cutoff=development["cutoff"], cutoff=best["cutoff"],
                selected_on="Development sweep inspected before reserve selection, download, and scoring. "
                            "Post-development amendment retains the original grid, both architectures, all "
                            "five outcome thresholds and all reserved IDs. Require nonnegative point gains "
                            "for full and texture PSNR in every development device group, then maximize the "
                            "original objective. The all-on tone pilot remains a comparator.",
                reserve_scoring="Run the frozen extraction and inference once to record input, filter, "
                                "tone-CNN, filter+tone-CNN, Exp9 and UHDM-ESDNet. Route between the two "
                                "pixel predictions using only the pre-output observation statistic. Select each "
                                "crop's branch before aggregating its metrics. Same routing for matched control.",
                criteria=json.loads(study.DESIGN.read_bytes())["success"])
    pin(LOCK, spec)
    print("Locked device-protective cutoff", best["cutoff"], "prior to reserved acquisition", flush=True)


def evaluate():
    design = study.verify(LOCK)
    study.verify(study.DESIGN)
    geometry = study.verify(study.PROTOCOL)
    source = OUT/"confirmation.json"
    records = json.loads(source.read_bytes())
    if records["protocol_sha256"] != digest(study.PROTOCOL) or geometry["cutoff"] != 0:
        raise ValueError("Reserve measurements do not contain the prespecified always-on and filtered branches")
    rows = records["rows"]
    for cap in rows:
        for view in cap["views"]:
            if not view["route"]["applied_cnn"]:
                raise ValueError("Missing unconditional CNN-only comparator")
            active = use_cnn(view["route"]["chroma_detail_8bit"], design["cutoff"])
            scores = view["scores"]
            view["route"]["applied_cnn"] = active
            scores["adaptive"] = scores["tone_exp9"] if active else scores["filter"]
            if not active:
                scores["matched"] = scores["input"]
    summary = {}
    for name in ("dcid", "vdmoire"):
        selected = [r for r in rows if r["dataset"] == name]
        block = {metric: study.summarize(selected, metric) for metric in study.study.METRICS}
        block["aligned_psnr"] = study.summarize(selected, "psnr", aligned=True)
        if name == "vdmoire":
            block["prefix_psnr"] = study.summarize([{**r, "family": r["id"][:4]} for r in selected], "psnr")
        summary[name] = block
    d, v = summary["dcid"]["psnr"]["vs"], summary["vdmoire"]["psnr"]["vs"]
    passed = dict(dcid_quality=d["input"]["ci95"][0] > 0.20,
                  video_quality=v["input"]["mean"] >= 0 and v["input"]["ci95"][0] > -0.10,
                  texture=all(s["texture_psnr"] and s["texture_psnr"]["vs"]["input"]["ci95"][0] > -0.20
                              and set(s["texture_psnr"]["families_by_group"]) == set(s["psnr"]["families_by_group"])
                              and min(s["texture_psnr"]["families_by_group"].values()) >= 8 for s in summary.values()),
                  periodic=d["matched"]["ci95"][0] > 0 and v["matched"]["ci95"][0] > -0.10,
                  ssim=all(s["ssim"]["vs"]["input"]["ci95"][0] > -0.01 for s in summary.values()))
    write_json(OUT/"guarded_confirmation.json", dict(design_sha256=digest(LOCK), measurements_sha256=digest(source),
               protocol_sha256=digest(study.PROTOCOL), cutoff=design["cutoff"], passed=passed,
               summary=summary, rows=rows))
    print(passed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate"))
    if parser.parse_args().action == "freeze":
        freeze()
    else:
        evaluate()
