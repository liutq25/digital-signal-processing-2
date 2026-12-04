"""Calibrate one observation-only decision, then evaluate once on the Exp10 reserves."""
import argparse
from itertools import combinations
import json
from pathlib import Path

from PIL import Image
import cv2
import numpy as np

from paper_v3.experiments import exp10_dcid as study
from paper_v3.experiments import exp10_vdmoire as video
from paper_v3.experiments import exp11_sources as sources
from paper_v3.src import real_screen
from fetch_paired_moire import digest, pin, write_json
from restore_photo import preserve_tone
import torch


ROOT, OUT = sources.ROOT, sources.OUT
DESIGN = OUT/"design.json"
DEVELOPMENT = OUT/"development.json"
PROTOCOL = OUT/"protocol.json"
GRID = (None, 24, 16, 12, 8, 6, 4, 3, 2, 1, 0)
METHODS = ("input", "filter", "exp9", "tone_exp9", "matched", "adaptive", "esd")
COMPARISONS = ("input", "matched", "filter", "exp9", "tone_exp9", "esd")


def lock_design():
    files = {}
    for folder in (study.PROTOCOL, video.PROTOCOL):
        files.update(json.loads(folder.read_bytes())["files"])
    exp10 = study.data.OUT
    paths = (Path(__file__).resolve(), Path(real_screen.__file__), Path(sources.__file__), study.PROTOCOL,
             video.PROTOCOL, exp10/"confirmation.json", exp10/"vdmoire_confirmation.json",
             exp10/"tone_pilot_protocol.json", exp10/"tone_pilot.json")
    for path in paths:
        files[path.relative_to(ROOT).as_posix()] = digest(path)
    design = dict(files=files, grid=list(GRID), feature="Winsorized RMS of fine chromatic detail in the half "
                  "of observed pixels with weaker smoothed luminance gradients, in 8-bit levels.",
                  choice="Among cutoffs with mean adaptive-minus-raw PSNR >= -0.10 dB in every training group "
                         "and mean reference-texture PSNR difference >= -0.10 dB in each dataset, maximize the "
                         "equal-dataset average PSNR gain, equal groups within each dataset. Ties at 1e-9 dB "
                         "favor the larger cutoff, including never apply. If infeasible choose never apply.",
                  folds="Leave each DCID phone out in turn, and the entire matched VDMoire dataset out as "
                        "another fold. Report all four folds. Final cutoff is fitted once to all development rows.",
                  reserve="16 new numeric IDs per previously untouched DCID *_3 folder, excluding all DCID "
                          "development IDs globally. All 19 previously reserved VDMoire sequences on both "
                          "setups, fixed frame 00030. Match crops across the setups. Exclude source families "
                          "that match a development reference before inference; no replacement.",
                  checks="For each dataset report capture/family/group paired means and 5000 resamples. "
                         "Equal device-group weighting. Report measured texture on the reference mask, "
                         "selective CNN fraction, alignment-qualified subset and VDMoire prefix sensitivity.",
                  success={"dcid_quality": "DCID lower 95% bound vs raw input >+0.20 dB.",
                           "video_quality": "VDMoire lower 95% bound vs raw input >-0.10 dB and mean >=0 dB.",
                           "texture": "Both datasets lower reference-texture PSNR bound vs raw >-0.20 dB "
                                      "and >=8 eligible families per group.",
                           "periodic": "DCID lower PSNR bound vs same routing and CNN without the periodic "
                                       "filter >0; VDMoire lower bound >-0.10 dB.",
                           "ssim": "Both lower SSIM bounds vs raw >-0.01."},
                  reporting="All five gates must pass for a joint success claim. Single native 256px crops, "
                            "no full-frame or video-temporal claim. No second tuning pass on the reserve.")
    pin(DESIGN, design)


def verify(path):
    spec = json.loads(path.read_bytes())
    for rel, expected in spec["files"].items():
        if digest(ROOT/rel) != expected:
            raise ValueError(f"Changed frozen dependency: {rel}")
    return spec


def dev_sources(name):
    if name == "dcid":
        records = json.loads(study.data.SELECTION.read_bytes())["samples"]
        return [{"files": {k: {**f, "path": str(study.data.DATA/f["path"])} for k, f in r["files"].items()}}
                for r in records]
    records = json.loads(video.data.FILES.read_bytes())["records"]
    return [{"files": {role: {**r["files"][key], "path": str(ROOT/r["files"][key]["path"])}
                       for role, key in (("m", "source"), ("gt", "target"))}} for r in records]


def dataset_score(rows, cutoff, metric):
    per_group = {}
    for row in rows:
        scores = []
        for v in row["views"]:
            selected = v["tone"] if real_screen.use_cnn(v["detail"], cutoff) else v["filter"]
            if v["input"][metric] is not None:
                scores.append(selected[metric] - v["input"][metric])
        if scores:
            per_group.setdefault(row["group"], {}).setdefault(row["family"], []).append(np.mean(scores))
    return {g: float(np.mean([np.mean(items) for items in values.values()])) for g, values in per_group.items()}


def fit(rows):
    subsets = {name: [r for r in rows if r["dataset"] == name] for name in sorted({r["dataset"] for r in rows})}
    best, value, sweep = None, -np.inf, []
    for cutoff in GRID:
        full = {name: dataset_score(group, cutoff, "psnr") for name, group in subsets.items()}
        texture = {name: dataset_score(group, cutoff, "texture_psnr") for name, group in subsets.items()}
        feasible = (min(d for groups in full.values() for d in groups.values()) >= -0.10
                    and all(np.mean(list(g.values())) >= -0.10 for g in texture.values()))
        objective = float(np.mean([np.mean(list(g.values())) for g in full.values()]))
        sweep.append(dict(cutoff=cutoff, feasible=bool(feasible), objective=objective, full=full, texture=texture))
        if feasible and objective > value + 1e-9:
            best, value = cutoff, objective
    return best, sweep


def calibrate():
    verify(DESIGN)
    pilot = json.loads((study.data.OUT/"tone_pilot.json").read_bytes())["datasets"]
    development = []
    for name, protocol, result_path in (("dcid", study.PROTOCOL, "confirmation.json"),
                                        ("vdmoire", video.PROTOCOL, "vdmoire_confirmation.json")):
        baseline = json.loads((study.data.OUT/result_path).read_bytes())["rows"]
        captures = json.loads(protocol.read_bytes())["captures"]
        inputs = dev_sources(name)
        for cap, original, new, row in zip(captures, baseline, pilot[name]["rows"], inputs, strict=True):
            if cap["identity"] != original["identity"] or cap["identity"] != new["identity"]:
                raise ValueError("Unpaired development record")
            frames = study.decoded_crops(row, cap)["m"]
            views = []
            for v, toned in zip(original["views"], new["views"], strict=True):
                views.append(dict(detail=real_screen.chroma_detail_8bit(frames[v["label"]]), input=v["scores"]["input"],
                                  filter=v["scores"]["filter"], tone=toned["tone_exp9"]))
            fold = cap["group"].split("_")[0] if name == "dcid" else "video"
            development.append(dict(dataset=name, identity=cap["identity"], group=cap["group"],
                                    family=cap["family"], fold=fold, views=views))
    folds = {}
    for label in sorted({r["fold"] for r in development}):
        train = [r for r in development if r["fold"] != label]
        test = [r for r in development if r["fold"] == label]
        cutoff, _ = fit(train)
        folds[label] = dict(cutoff=cutoff, gains=dataset_score(test, cutoff, "psnr"))
    cutoff, sweep = fit(development)
    pin(DEVELOPMENT, dict(design_sha256=digest(DESIGN), cutoff=cutoff, folds=folds, sweep=sweep))
    print("Frozen cutoff", cutoff, "leave-out gains", folds, flush=True)


def freeze():
    verify(DESIGN)
    if json.loads(DEVELOPMENT.read_bytes())["design_sha256"] != digest(DESIGN):
        raise ValueError("Calibration predates this design")
    if json.loads(sources.SELECTION.read_bytes())["development_lock_sha256"] != digest(DEVELOPMENT):
        raise ValueError("Reserved IDs were not locked to the chosen cutoff")
    selected = json.loads(sources.MANIFEST.read_bytes())
    if selected["selection_sha256"] != digest(sources.SELECTION):
        raise ValueError("Source files do not match selection")
    detector = cv2.ORB_create(nfeatures=450)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    caps, matches, excluded = [], [], []
    for name, base in (("dcid", study.PROTOCOL), ("vdmoire", video.PROTOCOL)):
        old_keys = {}
        for row, cap in zip(dev_sources(name), json.loads(base.read_bytes())["captures"], strict=True):
            with Image.open(row["files"]["gt"]["path"]) as im:
                old_keys[cap["identity"]] = study.scene_signature(im, detector)
        new_keys, families = {}, {}
        group_rows = [r for r in selected["rows"] if r["dataset"] == name]
        if len(group_rows) != {"dcid": 48, "vdmoire": 38}[name]:
            raise ValueError("Wrong reserve sample count")
        for row in group_rows:
            identity = row["identity"]
            for role, f in row["files"].items():
                path = ROOT/f["path"]
                if digest(path) != f["sha256"]:
                    raise ValueError(f"Unverified capture: {identity}/{role}")
                with Image.open(path) as im:
                    if im.mode != "RGB" or im.getexif().get(274, 1) != 1:
                        raise ValueError(f"Unexpected image representation in {identity}")
                    if role == "gt":
                        size = im.size
                        new_keys[identity] = study.scene_signature(im, detector)
            with Image.open(ROOT/row["files"]["m"]["path"]) as im:
                if im.size != size:
                    raise ValueError(f"Unmatched geometry: {identity}")
            family = row["id"] if name == "vdmoire" else identity
            families[identity] = family
            caps.append(dict(dataset=name, identity=identity, group=row["group"], size=list(size),
                             boxes=study.crop_boxes(*size, family), files=row["files"], id=row["id"]))
        overlap = set()
        for identity, sig in new_keys.items():
            for dev_id, dev_sig in old_keys.items():
                match = study.similar_scene(sig, dev_sig, matcher)
                if match:
                    matches.append(dict(dataset=name, reserve=identity, development=dev_id, reason=match))
                    overlap.add(identity)
        for a, b in combinations(new_keys, 2):
            if families[a] != families[b] and study.similar_scene(new_keys[a], new_keys[b], matcher):
                previous = families[b]
                families = {k: families[a] if v == previous else v for k, v in families.items()}
        bad_families = {families[k] for k in overlap}
        for cap in (c for c in caps if c["dataset"] == name):
            cap["family"] = families[cap["identity"]]
            if cap["family"] in bad_families:
                excluded.append([name, cap["identity"]])
    files = {path.relative_to(ROOT).as_posix(): digest(path) for path in (DESIGN, DEVELOPMENT, sources.SELECTION, sources.MANIFEST)}
    pin(PROTOCOL, dict(files=files, sources=caps, excluded=excluded, matches_to_development=matches,
                       cutoff=json.loads(DEVELOPMENT.read_bytes())["cutoff"]))
    print("Frozen", len(caps), "reserved captures,", len(excluded), "content-overlap exclusions", flush=True)


def summarize(rows, metric, aligned=False):
    groups = {}
    counts = {}
    for cap in rows:
        good = [v for v in cap["views"] if (not aligned or v["alignment"]["usable"])
                and v["scores"]["input"][metric] is not None]
        if good:
            center = np.mean([[v["scores"][m][metric] for m in METHODS] for v in good], axis=0)
            groups.setdefault(cap["group"], {}).setdefault(cap["family"], []).append(center)
            counts[cap["group"]] = counts.get(cap["group"], 0) + 1
    if not groups:
        return None
    families = sorted({f for group in groups.values() for f in group})
    arr = np.zeros((len(groups), len(families), len(METHODS)))
    observed = np.zeros(arr.shape[:2])
    for i, group in enumerate(groups.values()):
        for family, values in group.items():
            j = families.index(family)
            arr[i, j] = np.mean(values, axis=0)
            observed[i, j] = 1
    group_means = arr.sum(axis=1)/observed.sum(axis=1)[:, None]
    centers = group_means.mean(axis=0)
    rng = np.random.default_rng(study.SEED)
    samples, available = [], 0
    while available < 5000:
        weights = rng.multinomial(len(families), np.repeat(1/len(families), len(families)), size=512)
        den = weights @ observed.T
        valid = np.all(den > 0, axis=1)
        samples.append((np.einsum("nf,gfm->ngm", weights[valid], arr)/den[valid, :, None]).mean(axis=1))
        available += valid.sum()
    samples = np.concatenate(samples)[:5000]
    differences = {}
    for base in COMPARISONS:
        a, b = METHODS.index("adaptive"), METHODS.index(base)
        differences[base] = dict(mean=float(centers[a]-centers[b]),
                                 ci95=np.quantile(samples[:, a]-samples[:, b], [0.025, 0.975]).tolist())
    return dict(means=dict(zip(METHODS, centers.tolist())), vs=differences, captures_by_group=counts,
                families_by_group={g: len(f) for g, f in groups.items()}, families=len(families),
                group_means={g: dict(zip(METHODS, values.tolist())) for g, values in zip(groups, group_means)})


@torch.inference_mode()
def run():
    verify(DESIGN)
    spec = verify(PROTOCOL)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cnn, esd = study.old.load_cnn(), study.load_esdnet(device)
    rows = []
    for i, cap in enumerate(spec["sources"], start=1):
        if [cap["dataset"], cap["identity"]] in spec["excluded"]:
            continue
        files = {k: {**f, "path": str(ROOT/f["path"])} for k, f in cap["files"].items()}
        images = study.decoded_crops({"files": files}, cap)
        views = []
        for label in cap["boxes"]:
            obs, ref = images["m"][label], images["gt"][label]
            base, peaks, _ = study.predictions(obs, cnn, esd, device)
            output, route = real_screen.restore_crop(obs, base["filter"], lambda rgb: study.course(cnn, rgb), spec["cutoff"])
            toned = preserve_tone(base["filter"], base["exp9"])
            matched = preserve_tone(obs, base["cnn"]) if route["applied_cnn"] else obs
            outputs = dict(input=obs, filter=base["filter"], exp9=base["exp9"], esd=base["esd"],
                           tone_exp9=toned, adaptive=output, matched=matched)
            masks = study.reference_masks(ref)
            views.append(dict(label=label, route=route, periodic_components=len(peaks), alignment=study.alignment(obs, ref),
                              scores={m: study.measure(v, ref, masks) for m, v in outputs.items()}))
        rows.append(dict(dataset=cap["dataset"], identity=cap["identity"], group=cap["group"],
                         family=cap["family"], id=cap["id"], views=views))
        if i % 12 == 0:
            print(f"Processed {i}/{len(spec['sources'])} reserve captures", flush=True)
    summary = {}
    for name in ("dcid", "vdmoire"):
        subset = [r for r in rows if r["dataset"] == name]
        summary[name] = {metric: summarize(subset, metric) for metric in study.METRICS}
        summary[name]["aligned_psnr"] = summarize(subset, "psnr", aligned=True)
        if name == "vdmoire":
            summary[name]["prefix_psnr"] = summarize([{**r, "family": r["id"][:4]} for r in subset], "psnr")
    d, v = summary["dcid"]["psnr"]["vs"], summary["vdmoire"]["psnr"]["vs"]
    passed = dict(dcid_quality=d["input"]["ci95"][0] > 0.20,
                  video_quality=v["input"]["mean"] >= 0 and v["input"]["ci95"][0] > -0.10,
                  texture=all(s["texture_psnr"] and s["texture_psnr"]["vs"]["input"]["ci95"][0] > -0.20
                              and set(s["texture_psnr"]["families_by_group"]) == set(s["psnr"]["families_by_group"])
                              and min(s["texture_psnr"]["families_by_group"].values()) >= 8 for s in summary.values()),
                  periodic=d["matched"]["ci95"][0] > 0 and v["matched"]["ci95"][0] > -0.10,
                  ssim=all(s["ssim"]["vs"]["input"]["ci95"][0] > -0.01 for s in summary.values()))
    write_json(OUT/"confirmation.json", dict(protocol_sha256=digest(PROTOCOL), device=device,
               torch=str(torch.__version__), passed=passed, summary=summary, rows=rows))
    print(passed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("design", "calibrate", "freeze", "run"))
    cv2.setNumThreads(1)
    {"design": lock_design, "calibrate": calibrate, "freeze": freeze, "run": run}[parser.parse_args().action]()
