"""Integrity and provenance audit for the paper-extension experiments (E1, E2, E3)."""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from benchmark_refined import digest
from restoration import ROOT

EXT = ROOT / "results/paper_extension"
MANIFEST = ROOT / "data/external_benchmarks/manifest.json"


def require(cond: bool, msg: str):
    if not cond:
        raise AssertionError(msg)


def audit_fixed_replay(archive, manifest):
    from run_generalization_study import scene_bootstrap
    replay = json.loads((EXT / "fixed_weight_replay.json").read_bytes())
    require(replay["evaluator_sha256"] == digest(ROOT / "evaluate_fixed_weights.py"), "Fixed-weight evaluator changed")
    require(replay["manifest_sha256"] == digest(ROOT / "data/external_v2/manifest.json"), "Fixed-weight manifest changed")
    seeds = {"511", "733", "947"}
    cells = {"none", "CF", "CV", "QF", "QV"}
    models = {"course_B", "course_D", "unet_B", "unet_D"}
    require(replay["scenes"] == len(manifest["scenes"]) and
            {str(seed) for seed in replay["seeds"]} == seeds, "Wrong fixed-weight replay design")
    anchors = {"course_B_raw":"B_course", "course_D_dsp":"demod_course",
               "unet_B_raw":"B_unet", "unet_D_dsp":"demod_unet"}
    pairs = {(r["scene"], r["cell"]): r for r in replay["rows"]}
    require(len(pairs) == len(replay["rows"]) == len(manifest["scenes"]) * len(cells), "Wrong replay size")
    weight_names = set()
    for kind, directory in (("course", "results/factorial"), ("unet", "results/paper_extension/unet_jpeg")):
        for arm in ("B", "D"):
            for seed in seeds:
                name = f"{arm}_{'unet_' if kind == 'unet' else ''}{seed}.pt"
                weight_names.add(name)
                require(replay["weight_sha256"][name] == digest(ROOT / directory / name), f"Replay weight changed: {name}")
    require(set(replay["weight_sha256"]) == weight_names, "Wrong replay weight set")
    for idx, scene in enumerate(manifest["scenes"]):
        packet = json.loads((archive / f"cases_256/scene_{idx:02d}.json").read_bytes())
        require({r["cell"] for r in packet["rows"]} == cells, "Missing historical condition")
        for original in packet["rows"]:
            row = pairs[idx, original["cell"]]
            require(row["jpeg_sha256"] == original["input_sha256"] and row["source"] == scene["name"], "Different replay input")
            require(set(row["psnr"]) == {f"{m}_{s}" for m in models for s in ("dsp", "raw")} and
                    all(set(scores) == seeds for scores in row["psnr"].values()), "Incomplete replay scores")
            for key, historical in anchors.items():
                expected = {s: original["scores"][historical]["seeds"][s]["psnr"] for s in seeds}
                require(expected == row["psnr"][key], f"Historical score mismatch: {idx}/{row['cell']}/{key}")
    for group, conditions in (("striped", sorted(cells - {"none"})), ("no_stripe", ["none"])):
        require(set(replay["contrasts_db"][group]) == models, f"Incomplete contrasts: {group}")
        for model, stats in replay["contrasts_db"][group].items():
            by_scene = []
            for idx in range(len(manifest["scenes"])):
                scores = [pairs[idx, cell]["psnr"] for cell in conditions]
                gaps = [s[model + "_dsp"][k] - s[model + "_raw"][k] for s in scores for k in sorted(seeds)]
                by_scene.append(sum(gaps) / len(gaps))
            require(scene_bootstrap(by_scene) == stats, f"Incorrect contrast: {group}/{model}")
    return len(pairs)


def check_experiments():
    checks = 0
    # 1. External dataset manifest & zero overlap
    require(MANIFEST.is_file(), "Missing external benchmark manifest")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    all_recs = [r for split in manifest["splits"].values() for r in split]
    seen_sha = set()
    for r in all_recs:
        p = ROOT / r["path"]
        require(p.is_file(), f"Missing benchmark image {r['path']}")
        h = digest(p)
        require(h == r["sha256"], f"Changed benchmark image {r['path']}")
        require(h not in seen_sha, f"Duplicate benchmark image {r['path']}")
        seen_sha.add(h)
        checks += 1

    # Verify disjointness from prior test_clean and final_kodak
    prior_sha = set()
    for folder in (ROOT / "data/test_clean", ROOT / "data/final_kodak"):
        if folder.exists():
            for p in folder.glob("*"):
                if p.is_file():
                    prior_sha.add(digest(p))
    require(not (seen_sha & prior_sha), "External benchmark overlaps prior datasets")
    checks += 1

    # 2. Experiment E1: SpectralResUNet-Matched JPEG weights
    unet_dir = EXT / "unet_jpeg"
    fw = json.loads((unet_dir / "frozen_weights.json").read_text(encoding="utf-8"))
    require(fw["parameters"] == 57227, f"Unexpected matched UNet params: {fw['parameters']}")
    for name, sha in fw["weights"].items():
        require(digest(unet_dir / name) == sha, f"Changed JPEG UNet weight {name}")
        checks += 1
    for name, sha in fw["code_sha256"].items():
        require(digest(ROOT / name) == sha, f"Changed E1 code {name}")
        checks += 1

    # 3. Experiment E2: Multi-domain 256/512 generalization & texture controls
    gen_dir = EXT / "generalization"
    gen_proto = json.loads((gen_dir / "protocol.json").read_text(encoding="utf-8"))
    gen_sum = json.loads((gen_dir / "summary.json").read_text(encoding="utf-8"))
    require(gen_sum["protocol_sha256"] == digest(gen_dir / "protocol.json"), "Generalization protocol hash mismatch")
    require(gen_proto["manifest_sha256"] == digest(MANIFEST), "Manifest hash mismatch in generalization protocol")
    for name, sha in gen_proto["code_sha256"].items():
        require(digest(ROOT / name) == sha, f"Changed E2 code {name}")
        checks += 1
    require(len(list((gen_dir / "cases_256").glob("scene_*.json"))) == 30, "Incomplete 256px scenes")
    require(len(list((gen_dir / "cases_512").glob("scene_*.json"))) == 15, "Incomplete 512px scenes")
    require(gen_sum["texture_controls"]["classic_rank2_fp"] == 0, "Expected 0 classic texture FPs for Rank2Cubic")
    checks += 5

    # 4. Experiment E3: UHDM Real Moire SpectralResUNet
    moire_dir = EXT / "unet_moire"
    m_sum = json.loads((moire_dir / "summary.json").read_text(encoding="utf-8"))
    for name, sha in m_sum["weights"].items():
        require(digest(moire_dir / "weights" / name) == sha, f"Changed Moire UNet weight {name}")
        checks += 1
    for name, sha in m_sum["code_sha256"].items():
        require(digest(ROOT / name) == sha, f"Changed E3 code {name}")
        checks += 1
    require(m_sum["test"]["n"] == 36, "Expected 36 fresh UHDM test scenes")
    require(len(list((moire_dir / "test").glob("*.json"))) == 36, "Incomplete UHDM UNet test records")
    checks += 2

    # 4b. Experiment V2: Disjoint 30-scene Universality & Lock-in Demodulation + DualResSpectralNet
    v2_man_p = ROOT / "data/external_v2/manifest.json"
    v2_man = json.loads(v2_man_p.read_text(encoding="utf-8"))
    v2_sha = set()
    for r in v2_man["scenes"]:
        p = ROOT / r["path"]
        require(p.is_file(), f"Missing V2 image {r['path']}")
        h = digest(p)
        require(h == r["sha256"], f"Changed V2 image {r['path']}")
        require(h not in seen_sha and h not in prior_sha and h not in v2_sha, f"V2 leakage: {r['path']}")
        v2_sha.add(h)
        checks += 1
    v2_dir = EXT / "v2_universality"
    v2_proto = json.loads((v2_dir / "protocol.json").read_text(encoding="utf-8"))
    v2_sum = json.loads((v2_dir / "summary.json").read_text(encoding="utf-8"))
    require(v2_sum["protocol_sha256"] == digest(v2_dir / "protocol.json"), "V2 protocol mismatch")
    require(v2_proto["v2_manifest_sha256"] == digest(v2_man_p), "V2 manifest hash mismatch")
    for name, sha in v2_proto["code_sha256"].items():
        source = v2_dir / (name + ".txt") if name == "run_v2_universality_study.py" else ROOT / name
        require(digest(source) == sha, f"Changed archived V2 code {name}")
        checks += 1
    require(v2_sum["texture_controls"]["classic_fp"] == 0, "V2 classic texture FP must be 0")
    checks += 3
    checks += audit_fixed_replay(v2_dir, v2_man)

    dual_dir = EXT / "dualres_moire"
    d_sum = json.loads((dual_dir / "summary.json").read_text(encoding="utf-8"))
    for name, sha in d_sum["weights"].items():
        require(digest(dual_dir / "weights" / name) == sha, f"Changed DualRes weight {name}")
        checks += 1
    for name, sha in d_sum["code_sha256"].items():
        require(digest(ROOT / name) == sha, f"Changed DualRes code {name}")
        checks += 1
    require(d_sum["test"]["n"] == 36, "Expected 36 DualRes UHDM test scenes")
    checks += 1

    report = dict(
        passed=True,
        checks=checks,
        external_unique_scenes=len(seen_sha),
        unet_jpeg_params=fw["parameters"],
        unet_moire_params=m_sum["parameters"],
        classic_texture_fp_old=gen_sum["texture_controls"]["classic_old_fp"],
        classic_texture_fp_rank2=gen_sum["texture_controls"]["classic_rank2_fp"],
        hr512_rank2_course_gain_db=round(gen_sum["high_res_512"]["groups"]["all_striped"]["contrasts"]["rank2_course_minus_B_course"]["mean"], 3),
        hr512_rank2_unet_gain_db=round(gen_sum["high_res_512"]["groups"]["all_striped"]["contrasts"]["rank2_unet_minus_B_unet"]["mean"], 3),
        uhdm_unet_raw_psnr=round(m_sum["test"]["means"]["unet_real_raw"]["psnr"], 3),
        uhdm_unet_fft_psnr=round(m_sum["test"]["means"]["unet_real_fft"]["psnr"], 3),
        uhdm_course_fft_psnr=round(m_sum["test"]["means"]["course_real_fft"]["psnr"], 3),
    )
    return report


def audit_report(folder, check):
    destination = folder / "audit.json"
    def publish(record):
        with NamedTemporaryFile(dir=folder, delete=False) as tmp:
            path = Path(tmp.name)
        try:
            path.write_text(json.dumps(record, indent=2), encoding="utf-8")
            path.replace(destination)
        finally:
            path.unlink(missing_ok=True)

    try:
        report = check()
        html = (folder / "index.html").read_text(encoding="utf-8")
        for ref in re.findall(r'''(?:href|src)=["']([^"']+)["']''', html):
            if ref.startswith(("http://", "https://", "#")):
                continue
            target = (folder / ref.split("#")[0]).resolve()
            require(target == destination.resolve() or target.exists(), f"Broken HTML link: {ref}")
            report["checks"] += 1
    except Exception as exc:
        publish(dict(passed=False, error=str(exc)))
        raise
    publish(report)
    return report


def main():
    report = audit_report(EXT, check_experiments)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
