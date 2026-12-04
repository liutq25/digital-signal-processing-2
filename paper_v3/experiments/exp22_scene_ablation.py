"""Repeat the Exp16 periodic-filter intervention on both published Exp15 views."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean

from paper_v3.experiments import exp15_new_scenes as scenes
from paper_v3.experiments import exp16_periodic_ablation as pilot
from paper_v3.experiments.exp12_validate import check_finite, require
from fetch_paired_moire import digest, pin, write_json


OUT = scenes.ROOT / "paper_v3/results/exp22"
PROTOCOL = OUT / "protocol.json"
ARCHIVE = scenes.OUT / "confirmation.json"
CONTROL_NAMES = {"input": "input", "esd512": "esd512", "esd_chroma": "candidate512"}
DOMAIN_COUNTS = {"dcid": 53, "uhdm": 23}


def inputs():
    spec = scenes.verify()
    old = json.loads(ARCHIVE.read_bytes())
    require(old["protocol_sha256"] == digest(scenes.PROTOCOL), "Exp15 results and selection differ")
    excluded = set(spec["excluded"])
    captures = [c for c in spec["captures"] if c["dataset"] + "/" + c["identity"] not in excluded]
    require(Counter(c["dataset"] for c in captures) == DOMAIN_COUNTS, "Unexpected sample counts")
    archived = {(r["dataset"], r["identity"]): r for r in old["rows"]}
    keys = {(c["dataset"], c["identity"]) for c in captures}
    require(len(keys) == len(captures) == len(old["rows"]) and keys == archived.keys(), "Scene set differs")
    for c in captures:
        record = archived[c["dataset"], c["identity"]]
        require(all(record[k] == c[k] for k in ("family", "group")), "Grouping differs")
        require(set(c["boxes"]) == {"center", "offset"} and
                sorted(v["label"] for v in record["views"]) == ["center", "offset"], "Views differ")
    return captures, archived


def freeze():
    inputs()
    root = scenes.ROOT
    paths = [Path(__file__).resolve(), Path(pilot.__file__), scenes.PROTOCOL, ARCHIVE,
             pilot.PROTOCOL, root / "third_party/esdnet/uhdm_checkpoint.pth"]
    paths.extend(sorted((root / "paper_v3/src").glob("*.py")))
    pin(PROTOCOL, dict(
        scope="Retrospective ablation on the 76 previously evaluated Exp15 captures. No parameter search.",
        sample="All 53 DCID and 23 UHDM captures remaining under the original exclusions. Both fixed views.",
        intervention="Reuse Exp16 score_capture on each registered 512 context and its inner 256 score box. "
                     "The chroma projection in both branches uses the original observation as its anchor.",
        primary="Filtered candidate minus candidate PSNR. Compare each domain interval to +0.20 dB, "
                "used here as a practical benchmark adopted from Exp15. Report even if all deltas are zero.",
        secondary="Standalone filter minus input and filtered raw ESDNet minus raw ESDNet. Report all Exp12 "
                  "metrics, changed contexts and captures, and extreme per-capture PSNR changes.",
        statistics="Exp12 pooled: mean within capture then family, equal group weights, 5000 paired family "
                   "bootstrap draws per domain. Aligned-only PSNR as sensitivity analysis.",
        checks="Decode and check source hashes. Recompute no-filter controls for both views against Exp15 "
               "to 1e-6. Verify unchanged inputs have identical paired scores.",
        files={p.relative_to(root).as_posix(): digest(p) for p in paths}))


def evaluate(cap, archived, model, device):
    views = []
    for old_view in archived["views"]:
        label = old_view["label"]
        box = cap["boxes"][label]
        # The frozen Exp16 routine scores the box under the 'center' key.
        one_box = {**cap, "boxes": {"center": box}}
        controls = {name: old_view["scores"][source] for name, source in CONTROL_NAMES.items()}
        record = pilot.score_capture(one_box, model, device, controls)
        view, = record["views"]
        require(view["alignment"] == old_view["alignment"], "Alignment differs for " + cap["identity"])
        view.update(label=label, box_xyxy=box)
        for key in ("context_changed", "kept_components", "replay_values", "replay_error"):
            view[key] = record[key]
        views.append(view)
    return {**{k: cap[k] for k in ("dataset", "identity", "family", "group")}, "views": views}


def summarize(rows):
    stats = {metric: pilot.audit.pooled(rows, metric, pilot.METHODS, pilot.PAIRS)
             for metric in pilot.audit.METRICS}
    stats["aligned_psnr"] = pilot.audit.pooled(rows, "psnr", pilot.METHODS, pilot.PAIRS, aligned=True)
    contrasts = {}
    for on, off in pilot.PAIRS:
        name = on + "_vs_" + off
        deltas = {r["identity"]: fmean(v["scores"][on]["psnr"] - v["scores"][off]["psnr"]
                                      for v in r["views"]) for r in rows}
        # Exp15 has one capture per family in each group. Check before using the direct estimator.
        require(len({(r["group"], r["family"]) for r in rows}) == len(rows), "Repeated family in group")
        groups = sorted({r["group"] for r in rows})
        point = fmean(fmean(deltas[r["identity"]] for r in rows if r["group"] == g) for g in groups)
        require(abs(point - stats["psnr"]["differences"][name]["mean"]) < 1e-10, "PSNR mean differs")
        ranked = sorted(deltas.items(), key=lambda pair: (pair[1], pair[0]))
        contrasts[name] = dict(worst=ranked[0], best=ranked[-1], gains_gt_020=sum(v > 0.20 for v in deltas.values()),
                               losses_gt_020=sum(v < -0.20 for v in deltas.values()))
    views = [v for r in rows for v in r["views"]]
    return dict(captures=len(rows), regions=len(views), changed_contexts=sum(v["context_changed"] for v in views),
                changed_captures=sum(any(v["context_changed"] for v in r["views"]) for r in rows),
                replay_values=sum(v["replay_values"] for v in views), max_replay_error=max(v["replay_error"] for v in views),
                contrasts=contrasts, statistics=stats)


def run(output):
    spec = json.loads(PROTOCOL.read_bytes())
    scenes.check_files(spec)
    captures, archived = inputs()
    pilot.torch.set_num_threads(2)
    pilot.audit.cv2.setNumThreads(1)
    pilot.torch.backends.cudnn.benchmark = False
    pilot.torch.backends.cudnn.deterministic = True
    device = "cuda" if pilot.torch.cuda.is_available() else "cpu"
    model = pilot.audit.dcid.load_esdnet(device)
    rows = []
    with pilot.torch.inference_mode():
        for i, cap in enumerate(captures, 1):
            rows.append(evaluate(cap, archived[cap["dataset"], cap["identity"]], model, device))
            if i % 10 == 0 or i == len(captures):
                print(f"Scored {i}/{len(captures)} captures", flush=True)
    summary = {domain: summarize([r for r in rows if r["dataset"] == domain]) for domain in DOMAIN_COUNTS}
    result = dict(protocol_sha256=digest(PROTOCOL), device=device, rows=rows, summary=summary)
    check_finite(result)
    write_json(output, result)
    for domain, info in summary.items():
        print(domain, info["changed_contexts"], info["statistics"]["psnr"]["differences"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--out", type=Path, default=OUT / "ablation.json")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        if args.out.exists() or args.out.suffix.lower() != ".json":
            parser.error("Choose a new .json output path for the run")
        run(args.out)
