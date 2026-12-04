"""Test the frozen estimator on the same video IDs from two explicitly named setups."""
import argparse
from itertools import combinations
import json
from pathlib import Path

from PIL import Image
import cv2
import torch

from paper_v3.experiments import exp10_dcid as study
from paper_v3.experiments import exp10_vdmoire_data as data
from fetch_paired_moire import digest, pin, write_json


PROTOCOL = data.OUT / "vdmoire_protocol.json"


def freeze():
    selection = json.loads(data.SELECTION.read_bytes())
    sources = json.loads(data.FILES.read_bytes())
    if sources["selection_sha256"] != digest(data.SELECTION):
        raise ValueError("VDMoiré files do not match the selected release members")
    expected = {(g, s) for g in data.ARCHIVES for s in selection["sequences"]}
    records = sources["records"]
    if (len(expected) != 48 or len(records) != len(expected)
            or {(r["group"], r["sequence"]) for r in records} != expected):
        raise ValueError("Incomplete two-device pairing")
    detector = cv2.ORB_create(nfeatures=450)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    captures, signatures = [], {}
    for row in records:
        identity = row["group"] + "/" + row["sequence"]
        sizes = []
        for role, file in row["files"].items():
            path = data.ROOT / file["path"]
            if digest(path) != file["sha256"]:
                raise ValueError(f"Changed video frame: {path}")
            with Image.open(path) as im:
                if im.mode != "RGB" or im.getexif().get(274, 1) != 1:
                    raise ValueError(f"Unsupported color or orientation: {identity}")
                sizes.append(im.size)
                if role == "target":
                    signatures[identity] = study.scene_signature(im, detector)
        if len(set(sizes)) != 1:
            raise ValueError(f"Frame geometry differs: {identity}")
        captures.append(dict(identity=identity, sequence=row["sequence"], group=row["group"],
                             size=list(sizes[0]), boxes=study.crop_boxes(*sizes[0], row["sequence"])))
    families = {s: s for s in selection["sequences"]}
    matches, repeated = {}, []
    for a, b in combinations(signatures, 2):
        g1, s1 = a.split("/")
        g2, s2 = b.split("/")
        similarity = study.similar_scene(signatures[a], signatures[b], matcher)
        if s1 == s2:
            matches[s1] = similarity
        elif similarity:
            repeated.append([a, b, similarity])
            previous = families[s2]
            families = {s: families[s1] if f == previous else f for s, f in families.items()}
    for capture in captures:
        capture["family"] = families[capture["sequence"]]
    files = dict(json.loads(study.PROTOCOL.read_bytes())["files"])
    for path in (study.PROTOCOL, data.SELECTION, data.FILES, Path(data.__file__), Path(__file__),
                 data.ROOT / "fetch_paired_moire.py"):
        files[path.resolve().relative_to(data.ROOT).as_posix()] = digest(path)
    spec = dict(files=files, edition="VDMoire Data_v2", source=selection["source"],
                loader="https://github.com/CVMI-Lab/VideoDemoireing/blob/main/data/load_video_temporal.py",
                devices={g: {"camera": a[2], "display": a[3]} for g, a in data.ARCHIVES.items()},
                selection="Choose the first 24 shared test sequence IDs by SHA256(exp10/vdmoire/v2/id), "
                          "frame 00030 on both setups, center + same ID-indexed offset in native coordinates. "
                          "Use test/source as input, test/target as reference. Retain remaining IDs for later.",
                reserved=selection["reserved"], matched_reference_checks=matches, other_reference_matches=repeated,
                aggregation="Average crops within capture, aggregate reference families within setup, weight both "
                            "setups equally. Bootstrap sequence families jointly across devices. Same metrics, "
                            "registration sensitivity, one-pass baselines and confidence levels as DCID. "
                            "Also repeat full PSNR treating each four-character filename prefix as one family "
                            "to check sensitivity to a possible shared source movie across different clip IDs.",
                criteria=dict(cnn_gain="Pooled mean vs CNN >=0.20 dB and lower 95% bound >0.",
                              all_groups="Positive mean vs CNN on both named setups.",
                              texture="Pooled lower texture PSNR bound vs CNN >-0.20 dB, with at least eight "
                                      "eligible sequences per setup.",
                              input_gain="Pooled lower full PSNR bound vs raw input >0.",
                              specialist="Pooled lower full PSNR bound vs ESDNet >0."), captures=captures)
    pin(PROTOCOL, spec)
    print(f"Locked {len(captures)} frames, {len(set(families.values()))} sequence families, "
          f"{sum(bool(m) for m in matches.values())}/24 reference matches across devices", flush=True)


@torch.inference_mode()
def run():
    spec = json.loads(PROTOCOL.read_bytes())
    for path, expected in spec["files"].items():
        if digest(data.ROOT / path) != expected:
            raise ValueError(f"Frozen dependency changed: {path}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cnn, esd = study.old.load_cnn(), study.load_esdnet(device)
    sources = json.loads(data.FILES.read_bytes())
    rows = []
    for i, (capture, row) in enumerate(zip(spec["captures"], sources["records"], strict=True), start=1):
        if (row["group"], row["sequence"]) != (capture["group"], capture["sequence"]):
            raise ValueError("Unpaired index in VDMoiré")
        mapped = {alias: {**record, "path": str(data.ROOT / record["path"])}
                  for alias, record in (("m", row["files"]["source"]), ("gt", row["files"]["target"]))}
        frames = study.decoded_crops({"files": mapped}, capture)
        views = []
        for label in capture["boxes"]:
            obs, ref = frames["m"][label], frames["gt"][label]
            outputs, peaks, info = study.predictions(obs, cnn, esd, device)
            masks = study.reference_masks(ref)
            views.append(dict(label=label, applied=len(peaks), branch=info["branch"], alignment=study.alignment(obs, ref),
                              texture_pixels=int(masks[1].sum()), flat_pixels=int(masks[2].sum()),
                              scores={m: study.measure(v, ref, masks) for m, v in outputs.items()}))
        rows.append(dict(identity=capture["identity"], group=capture["group"], sequence=capture["sequence"],
                         family=capture["family"], views=views))
        if i % 12 == 0:
            print(f"Evaluated {i}/{len(spec['captures'])} frames", flush=True)
    means = study.capture_means(rows)
    overall = {m: study.pooled(means, m) for m in study.METRICS}
    groups = {g: {m: study.pooled([v for v in means if v[0] == g], m) for m in study.METRICS} for g in data.ARCHIVES}
    diff = overall["psnr"]["differences"]
    gain = diff["exp9_vs_cnn"]
    passed = dict(cnn_gain=gain["mean"] >= 0.20 and gain["ci95"][0] > 0,
                  all_groups=all(g["psnr"]["differences"]["exp9_vs_cnn"]["mean"] > 0 for g in groups.values()),
                  texture=bool(overall["texture_psnr"] and all(g["texture_psnr"] and g["texture_psnr"]["captures"] >= 8
                                                               for g in groups.values())
                               and overall["texture_psnr"]["differences"]["exp9_vs_cnn"]["ci95"][0] > -0.20),
                  input_gain=diff["exp9_vs_input"]["ci95"][0] > 0, specialist=diff["exp9_vs_esd"]["ci95"][0] > 0)
    write_json(data.OUT / "vdmoire_confirmation.json", dict(protocol_sha256=digest(PROTOCOL), device=device,
               torch=str(torch.__version__), passed=passed, overall=overall, groups=groups,
               prefix_sensitivity_psnr=study.pooled(study.capture_means(
                   [{**r, "family": r["sequence"][:4]} for r in rows]), "psnr"),
               alignment_subset_psnr=study.pooled(study.capture_means(rows, aligned=True), "psnr"), rows=rows))
    print(passed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.action == "freeze":
        freeze()
    else:
        run()
