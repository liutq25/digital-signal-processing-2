"""Matched periodic-prefilter pilot on historical Exp10 development captures."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image  # Load imaging DLLs before the neural-network dependencies on Windows.
import numpy as np
import torch

from fetch_paired_moire import digest, pin, write_json
from paper_v3.experiments import exp14_chroma_projection as projection
from paper_v3.experiments.exp12_validate import check_finite, require
from paper_v3.src.structured_rank2 import estimate_structured_rank2


audit = projection.audit
OUT = audit.ROOT / "paper_v3/results/exp16"
PROTOCOL = OUT / "protocol.json"
HISTORICAL = projection.OUT / "projection.json"
METHODS = ("input", "filter", "raw", "filtered_raw", "candidate", "filtered_candidate")
PAIRS = (("filter", "input"), ("filtered_raw", "raw"), ("filtered_candidate", "candidate"))


def rank(key):
    return sha256(("exp16/development/" + key).encode()).digest()


def freeze():
    projection.verify()
    old = json.loads(audit.PROTOCOL.read_bytes())["captures"]
    pool = [cap for cap in old if cap["split"] == "exp10"]
    groups = defaultdict(list)
    video = defaultdict(list)
    for cap in pool:
        if cap["dataset"] == "dcid":
            groups[cap["group"]].append(cap)
        else:
            video[cap["family"]].append(cap)
    selected = []
    for group in sorted(groups):
        used = set()
        for cap in sorted(groups[group], key=lambda cap: rank(cap["identity"])):
            if cap["family"] not in used:
                selected.append(cap)
                used.add(cap["family"])
            if len(used) == 4:
                break
        require(len(used) == 4, "Missing four DCID families in a development group")
    for family in sorted(video, key=rank)[:8]:
        require(sorted(c["group"] for c in video[family]) == ["iphone", "tcl"], "Unpaired video family")
        selected.extend(sorted(video[family], key=lambda c: c["group"]))
    require(len(selected) == 40 and len(groups) == 6, "Development set allocation differs")
    files = [Path(__file__).resolve(), audit.PROTOCOL, HISTORICAL, projection.PROTOCOL]
    pin(PROTOCOL, dict(
        purpose="Exploratory paired ablation on already evaluated scenes, chosen after Exp15. No Exp15 images.",
        sample="Four distinct reference families per Exp10 DCID group by hash of identity, "
               "eight Exp10 video sequences by hash of family with both cameras. One fixed center box.",
        intervention="Run the original periodic estimator on the full native 512 context. "
                     "Feed either that output or the original to the same frozen ESDNet. "
                     "Both chroma projections anchor their residual and final output to the original observation. "
                     "Also compare the two raw network outputs and the isolated filter with the original.",
        statistics="Exp12 equal-group, paired-family 5000 draws for all registered metrics. "
                   "Report every capture, activity, worst losses and subgroup sizes. "
                   "Primary contrast filtered_candidate minus candidate. No model or parameter selection.",
        files={p.relative_to(audit.ROOT).as_posix(): digest(p) for p in files}, captures=selected))


def score_capture(cap, model, device, historical):
    obs, ref = audit.decode(cap)
    box = cap["boxes"]["center"]
    x0, y0, x1, y1 = box
    outer, _ = audit.context.surrounding_crop(obs, box)
    filtered, peaks, _ = estimate_structured_rank2(outer, device=device)
    changed = not np.array_equal(filtered, outer)
    raw = audit.context.predict_esdnet(model, outer)
    filtered_raw = audit.context.predict_esdnet(model, filtered) if changed else raw
    candidate, _ = projection.chroma_prediction(outer, raw)
    filtered_candidate, _ = projection.chroma_prediction(outer, filtered_raw)
    clean = ref[y0:y1, x0:x1]
    masks = audit.dcid.reference_masks(clean)
    outputs = (outer, filtered, raw, filtered_raw, candidate, filtered_candidate)
    scores = {name: audit.measure(im[128:384, 128:384], clean, masks)
              for name, im in zip(METHODS, outputs, strict=True)}
    replay = 0.0
    count = 0
    for current, archived in (("input", "input"), ("raw", "esd512"), ("candidate", "esd_chroma")):
        for metric, value in scores[current].items():
            before = historical[archived][metric]
            require((value is None) == (before is None), "Historical mask differs")
            if value is not None:
                replay = max(replay, abs(value-before))
                count += 1
    require(replay <= 1e-6, "No-filter branch failed historical replay")
    if not changed:
        require(all(scores[a] == scores[b] for a, b in PAIRS), "Bypass changed a score")
    return dict(dataset=cap["dataset"], group=cap["group"], identity=cap["identity"], family=cap["family"],
                context_changed=changed, kept_components=len(peaks), replay_error=replay, replay_values=count,
                views=[dict(label="center", scores=scores, alignment=audit.dcid.alignment(obs[y0:y1, x0:x1], clean))])


def run():
    projection.verify()
    spec = json.loads(PROTOCOL.read_bytes())
    for path, expected in spec["files"].items():
        require(digest(audit.ROOT / path) == expected, "Pilot dependency changed: " + path)
    protocol_hash = digest(PROTOCOL)
    old = {(r["dataset"], r["identity"]): next(v["scores"] for v in r["views"] if v["label"] == "center")
           for r in json.loads(HISTORICAL.read_bytes())["rows"]}
    torch.set_num_threads(2)
    audit.cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = audit.dcid.load_esdnet(device)
    rows = []
    for cap in spec["captures"]:
        key = (cap["dataset"], cap["identity"])
        cache = OUT / "captures" / key[0] / (key[1].replace("/", "_") + ".json")
        if cache.exists():
            entry = json.loads(cache.read_bytes())
            require(entry["protocol_sha256"] == protocol_hash, "Pilot cache protocol differs")
            row = entry["record"]
        else:
            row = score_capture(cap, model, device, old[key])
            check_finite(row)
            write_json(cache, dict(protocol_sha256=protocol_hash, record=row))
        require((row["dataset"], row["identity"]) == key and row["family"] == cap["family"]
                and row["group"] == cap["group"], "Pilot cache identity differs")
        rows.append(row)
        if len(rows) % 5 == 0:
            print(f"Matched periodic ablation {len(rows)}/{len(spec['captures'])}", flush=True)
    summary = {}
    for domain in ("dcid", "vdmoire"):
        chosen = [r for r in rows if r["dataset"] == domain]
        stats = {metric: audit.pooled(chosen, metric, METHODS, PAIRS) for metric in audit.METRICS}
        deltas = {r["identity"]: r["views"][0]["scores"]["filtered_candidate"]["psnr"]
                  - r["views"][0]["scores"]["candidate"]["psnr"] for r in chosen}
        summary[domain] = dict(statistics=stats, captures=len(chosen),
            group_counts=dict(Counter(r["group"] for r in chosen)),
            families=len({r["family"] for r in chosen}), changed_contexts=sum(r["context_changed"] for r in chosen),
            component_counts=dict(Counter(r["kept_components"] for r in chosen)), deltas=deltas,
            gains_gt_020=sum(v > 0.20 for v in deltas.values()), losses_gt_020=sum(v < -0.20 for v in deltas.values()))
    result = dict(protocol_sha256=protocol_hash, device=device, rows=rows, summary=summary,
                  historical_replay_values=sum(r["replay_values"] for r in rows),
                  max_historical_replay_error=max(r["replay_error"] for r in rows))
    check_finite(result)
    write_json(OUT / "ablation.json", result)
    for domain, s in summary.items():
        print(domain, s["changed_contexts"], s["statistics"]["psnr"]["differences"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    if parser.parse_args().action == "freeze":
        freeze()
    else:
        run()
