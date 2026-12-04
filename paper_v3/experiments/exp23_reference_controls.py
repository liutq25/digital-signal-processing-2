"""Test the frozen periodic filter on unmodified and patterned reference images."""
import argparse
from collections import Counter
import json
from pathlib import Path

from paper_v3.experiments import exp16_periodic_ablation as pilot
from paper_v3.experiments.exp12_validate import check_finite, require
from fetch_paired_moire import digest, pin, write_json

np = pilot.np
ROOT = pilot.audit.ROOT
OUT = ROOT / "paper_v3/results/exp23"
PROTOCOL = OUT / "protocol.json"
SCENES = ROOT / "paper_v3/results/exp15/protocol.json"
PARENT = ROOT / "paper_v3/results/exp22/ablation.json"
INNER = np.s_[128:384, 128:384]


def freeze():
    earlier = ROOT / "paper_v3/results/exp22/protocol.json"
    parent = json.loads(PARENT.read_bytes())
    require(parent["protocol_sha256"] == digest(earlier), "Parent ablation changed")
    parent_hashes = json.loads(earlier.read_bytes())["files"]
    for rel, expected in parent_hashes.items():
        if rel.startswith("paper_v3/src/") or rel == SCENES.relative_to(ROOT).as_posix():
            require(digest(ROOT / rel) == expected, "Parent dependency differs: " + rel)
    files = [Path(__file__).resolve(), SCENES, PARENT, earlier, Path(pilot.audit.__file__),
             Path(pilot.audit.dcid.__file__), Path(pilot.__file__), *sorted((ROOT / "paper_v3/src").glob("*.py"))]
    pin(PROTOCOL, dict(
        purpose="Exploratory reference-image controls on all 76 previously scored Exp15 captures, both fixed views. "
                "Use released references as the preservation targets; no physical known-print claim.",
        design="Apply the frozen Exp9 standalone estimator to each 512 reference context, a global patterned "
               "version and a version with the same patterned center. Use a 24px, 45-degree wave, phase zero "
               "at context pixel (0,0), from the Exp20 RGB vectors [13,-8,-5] and [-2,10,-8] in 8-bit units. "
               "Add in sRGB float, clip to [0,1]. The local wave has full strength out to radius 96 and a "
               "cosine taper to zero at 112 around (255.5,255.5). Score a radius-80 disk on identical pixels.",
        primary="For references, count exact changes on context and inner 256 pixels and report RGB8 RMSE and "
                "high-gradient RMSE against the original. For both patterned arms, report signed retention "
                "<F(ref+wave)-F(ref),actual clipped wave>/||actual clipped wave||^2 on the disk. Primary paired "
                "difference is local minus global retention; also count retention below 0.90.",
        secondary="Report RGB8 RMS errors on disk against original reference (nuisance interpretation) and "
                  "against the pattern-bearing input (intentional texture). Report actual paired output gap. "
                  "Match reference triggers with the prior photographed contexts.",
        statistics="Per domain, average the two views per capture and then average within each release group, "
                   "with equal group weights. One unique family per capture; 5000 paired bootstrap draws "
                   "of whole captures within each group, seed 230120. Counts refer to views unless specified.",
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in files}))


def make_wave():
    y, x = np.mgrid[:512, :512]
    radius = np.hypot(x - 255.5, y - 255.5)
    phase = (2 * np.pi / (24 * np.sqrt(2))) * (x + y)
    wave = (np.cos(phase)[..., None] * [13, -8, -5] + np.sin(phase)[..., None] * [-2, 10, -8]) / 255
    taper = (1 + np.cos(np.pi * np.clip((radius - 96) / 16, 0, 1))) / 2
    return wave.astype(np.float32), taper[..., None].astype(np.float32), radius[INNER] <= 80


def rms_rgb8(delta):
    return float(255 * np.sqrt(np.mean(np.square(delta, dtype=np.float64))))


def measure_disk(clean, baseline, pattern, restored):
    # Compute signed projection on the actual perturbation after gamut clipping.
    signal = pattern.astype(np.float64) - clean
    response = restored.astype(np.float64) - baseline
    denominator = np.sum(signal * signal)
    require(denominator > 0, "The injected wave is absent from the scoring disk")
    return dict(retention=float(np.sum(response * signal) / denominator),
                clean_target_rmse=rms_rgb8(restored - clean), print_target_rmse=rms_rgb8(restored - pattern))


def evaluate(reference, box, archived, device, wave, taper, disk):
    ref, _ = pilot.audit.context.surrounding_crop(reference, box)
    clean = ref[INNER]
    x, y, x1, y1 = box
    require(np.array_equal(clean, reference[y:y1, x:x1]), "Reference crop differs")
    filtered, peaks, _ = pilot.estimate_structured_rank2(ref, device=device)
    difference = filtered[INNER] - clean
    _, textured, _ = pilot.audit.dcid.reference_masks(clean)
    row = dict(label=archived["label"], box_xyxy=box, photo_changed=archived["context_changed"],
               ref_context_changed=not np.array_equal(filtered, ref), ref_score_changed=bool(np.any(difference)),
               ref_kept=len(peaks), ref_rmse=rms_rgb8(difference), texture_pixels=int(textured.sum()),
               ref_texture_rmse=rms_rgb8(difference[textured]) if textured.sum() >= 256 else None)
    global_input = np.clip(ref + wave, 0, 1)
    local_input = np.clip(ref + wave * taper, 0, 1)
    pattern = global_input[INNER][disk]
    require(np.array_equal(pattern, local_input[INNER][disk]), "Pattern inputs differ on the disk")
    original = clean[disk]
    base = filtered[INNER][disk]
    row["input_clean_rmse"] = rms_rgb8(pattern - original)
    restored = {}
    for arm, im in (("global", global_input), ("local", local_input)):
        output, kept, _ = pilot.estimate_structured_rank2(im, device=device)
        restored[arm] = output[INNER][disk]
        row[arm] = dict(**measure_disk(original, base, pattern, restored[arm]), kept=len(kept),
                        context_changed=not np.array_equal(output, im))
    row["disk_output_gap_rmse"] = rms_rgb8(restored["local"] - restored["global"])
    return row


def summarize(rows):
    require(len({r["family"] for r in rows}) == len(rows), "Expected one capture per reference family")
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(np.mean(
            [[v["global"]["retention"], v["local"]["retention"], v["input_clean_rmse"],
              v["global"]["clean_target_rmse"], v["local"]["clean_target_rmse"],
              v["global"]["print_target_rmse"], v["local"]["print_target_rmse"],
              v["disk_output_gap_rmse"], v["ref_rmse"]] for v in r["views"]], axis=0))
    group_arrays = [np.asarray(groups[k]) for k in sorted(groups)]
    point = np.mean([a.mean(axis=0) for a in group_arrays], axis=0)
    names = ("global_retention", "local_retention", "input_clean_rmse", "global_clean_rmse", "local_clean_rmse",
             "global_print_rmse", "local_print_rmse", "disk_output_gap_rmse", "ref_rmse")
    rng = np.random.default_rng(230120)
    draws = []
    for a in group_arrays:
        contrasts = a[:, 1] - a[:, 0]
        indices = rng.integers(len(a), size=(5000, len(a)))
        draws.append(contrasts[indices].mean(axis=1))
    views = [v for r in rows for v in r["views"]]
    overlap = Counter((v["photo_changed"], v["ref_context_changed"]) for v in views)
    return dict(captures=len(rows), views=len(views), group_sizes={k:len(v) for k,v in groups.items()},
                group_weighted_means=dict(zip(names, point.tolist(), strict=True)),
                local_minus_global=dict(mean=float(point[1] - point[0]),
                                        ci95=np.quantile(np.mean(draws, axis=0), [0.025, 0.975]).tolist()),
                ref_changed_captures=sum(any(v["ref_context_changed"] for v in r["views"]) for r in rows),
                ref_changed_scoring_boxes=sum(v["ref_score_changed"] for v in views),
                ref_max_rmse=max(v["ref_rmse"] for v in views),
                matched_activations={name:overlap[flags] for name,flags in
                                     (("both",(True,True)),("photo_only",(True,False)),
                                      ("reference_only",(False,True)),("neither",(False,False)))},
                attenuated_views={a:sum(v[a]["retention"] < 0.90 for v in views) for a in ("global","local")})


def run(out):
    for rel, expected in json.loads(PROTOCOL.read_bytes())["files"].items():
        require(digest(ROOT / rel) == expected, "Dependency changed: " + rel)
    spec = json.loads(SCENES.read_bytes())
    captures = [c for c in spec["captures"] if c["dataset"] + "/" + c["identity"] not in spec["excluded"]]
    records = json.loads(PARENT.read_bytes())["rows"]
    parent = {(r["dataset"], r["identity"]):r for r in records}
    require(len(parent) == len(records) == len(captures) == 76 and
            {(c["dataset"], c["identity"]) for c in captures} == parent.keys(), "Scene set changed")
    wave, taper, disk = make_wave()
    pilot.audit.cv2.setNumThreads(1)
    pilot.torch.set_num_threads(2)
    pilot.torch.backends.cudnn.benchmark = False
    pilot.torch.backends.cudnn.deterministic = True
    device = "cuda" if pilot.torch.cuda.is_available() else "cpu"
    rows = []
    with pilot.torch.inference_mode():
        for i, cap in enumerate(captures, 1):
            photo, ref = pilot.audit.decode(cap)
            del photo
            old = parent[cap["dataset"], cap["identity"]]
            require(all(cap[k] == old[k] for k in ("family","group")) and
                    sorted(v["label"] for v in old["views"]) == sorted(cap["boxes"]) == ["center","offset"],
                    "Parent boxes or grouping differ")
            views = []
            for v in old["views"]:
                box = cap["boxes"][v["label"]]
                require(box == v["box_xyxy"], "Parent coordinates differ")
                views.append(evaluate(ref, box, v, device, wave, taper, disk))
            rows.append({**{k:cap[k] for k in ("dataset","identity","family","group")}, "views":views})
            if i % 10 == 0 or i == len(captures):
                print(f"Scored {i}/{len(captures)} reference images", flush=True)
    summary = {d:summarize([r for r in rows if r["dataset"] == d]) for d in ("dcid", "uhdm")}
    result = dict(protocol_sha256=digest(PROTOCOL), device=device, scoring_disk_pixels=int(disk.sum()),
                  rows=rows, summary=summary)
    check_finite(result)
    write_json(out, result)
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--out", type=Path, default=OUT / "controls.json")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        if args.out.exists() or args.out.suffix.lower() != ".json":
            parser.error("Choose a new .json output path")
        run(args.out)
