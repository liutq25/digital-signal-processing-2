"""Diagnostic fixed smoothing controls for the reused real-capture audit."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from paper_v3.experiments import exp12_context_audit as audit
from fetch_paired_moire import digest, pin, write_json


OUT = audit.ROOT / "paper_v3/results/exp13"
PROTOCOL = OUT / "protocol.json"
CONTROLS = ("rgb_s1", "rgb_s2", "chroma_s1", "chroma_s2")
METHODS = ("input", "tone512", "esd_tone512", *CONTROLS)
PAIRS = tuple((method, "input") for method in METHODS[1:]) + (("esd_tone512", "tone512"),) + tuple(
    (model, control) for model in ("tone512", "esd_tone512") for control in CONTROLS)


def predictions(image):
    # Arithmetic-mean chroma has zero RGB mean at every pixel; no reference is used.
    chroma = image - image.mean(axis=2, keepdims=True)
    outputs = {}
    for sigma in (1, 2):
        for name, signal in (("rgb", image), ("chroma", chroma)):
            blurred = audit.cv2.GaussianBlur(signal, (0, 0), sigma,
                                             borderType=audit.cv2.BORDER_REFLECT_101)
            # Apply the same fixed sigma-8 large-scale tone constraint as the CNN arms.
            outputs[f"{name}_s{sigma}"] = audit.preserve_tone(image, image + blurred - signal)
    return outputs


def freeze():
    baseline = audit.OUT / "audit.json"
    paths = (Path(__file__).resolve(), audit.PROTOCOL, baseline,
             audit.OUT / "official_padding.json", audit.OUT / "integrity.json")
    spec = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                files={p.relative_to(audit.ROOT).as_posix(): digest(p) for p in paths},
                purpose="Diagnostic reuse only. Test whether learned tone-preserving corrections exceed "
                        "simple fixed smoothing. No new independent confirmation or model selection.",
                data="All 206 captures and all 412 score boxes registered in Exp12, without exclusions.",
                controls="Gaussian sigma 1 and 2 pixels, applied either to RGB or arithmetic-mean chroma. "
                         "For each raw correction, subtract its Gaussian sigma-8 component, then clip RGB. "
                         "Use original 512px context and score central 256px. No optimized parameter, "
                         "per-photo oracle selection, dataset-specific threshold or reference at inference.",
                comparisons="Reused frozen tone512 and esd_tone512 scores use the same input support "
                            "and same tone constraint. Report every control and all seven metrics, "
                            "plus alignment and original-round sensitivity using the Exp12 aggregation. "
                            "These intervals are descriptive and unadjusted for multiple contrasts.",
                decision="Do not promote a new method on these consumed scenes. If learned gains can be "
                         "matched by a fixed control, treat this as evidence that restoration scores alone "
                         "do not establish a learned or periodic-specific benefit. Even superiority to all "
                         "controls requires new scenes and texture-specific evidence for confirmation.")
    pin(PROTOCOL, spec)
    print("Frozen four fixed controls on all previously evaluated captures", flush=True)


def verify():
    spec = json.loads(PROTOCOL.read_bytes())
    for rel, expected in spec["files"].items():
        if digest(audit.ROOT / rel) != expected:
            raise ValueError(f"Diagnostic dependency changed: {rel}")
    parent = json.loads(audit.PROTOCOL.read_bytes())
    for rel, expected in parent["files"].items():
        if digest(audit.ROOT / rel) != expected:
            raise ValueError(f"Frozen upstream file changed: {rel}")
    return parent


def run():
    spec = verify()
    prior = json.loads((audit.OUT / "audit.json").read_bytes())
    lookup = {(r["dataset"], r["identity"]): r for r in prior["rows"]}
    protocol_hash = digest(PROTOCOL)
    rows = []
    for cap in spec["captures"]:
        cache = OUT / "captures" / cap["dataset"] / (cap["identity"].replace("/", "_") + ".json")
        old = lookup[cap["dataset"], cap["identity"]]
        if cache.exists():
            stored = json.loads(cache.read_bytes())
            if stored["protocol_sha256"] != protocol_hash:
                raise ValueError("Wrong control cache protocol")
            row = stored["record"]
        else:
            obs, clean = audit.decode(cap)
            views = []
            for view in old["views"]:
                box = cap["boxes"][view["label"]]
                x0, y0, x1, y1 = box
                outer, _ = audit.context.surrounding_crop(obs, box)
                reference = clean[y0:y1, x0:x1]
                masks = audit.dcid.reference_masks(reference)
                scores = {m: view["scores"][m] for m in METHODS[:3]}
                scores.update({m: audit.measure(p[128:384, 128:384], reference, masks)
                               for m, p in predictions(outer).items()})
                views.append(dict(label=view["label"], alignment=view["alignment"], scores=scores))
            row = {k: old[k] for k in ("dataset", "split", "identity", "family", "group")}
            row["views"] = views
            write_json(cache, dict(protocol_sha256=protocol_hash, record=row))
        rows.append(row)
        if len(rows) % 24 == 0 or len(rows) == len(spec["captures"]):
            print(f"Fixed controls {len(rows)}/{len(spec['captures'])}", flush=True)
    summary = {}
    for domain in ("dcid", "vdmoire"):
        chosen = [r for r in rows if r["dataset"] == domain]
        stats = {m: audit.pooled(chosen, m, METHODS, PAIRS) for m in audit.METRICS}
        stats["aligned_psnr"] = audit.pooled(chosen, "psnr", METHODS, PAIRS, aligned=True)
        stats["by_prior_round"] = {
            split: audit.pooled([r for r in chosen if r["split"] == split], "psnr", METHODS, PAIRS)
            for split in ("exp10", "exp11")}
        if domain == "vdmoire":
            stats["prefix_psnr"] = audit.pooled(
                [{**r, "family": r["identity"].split("/")[1][:4]} for r in chosen],
                "psnr", METHODS, PAIRS)
        summary[domain] = stats
    write_json(OUT / "controls.json", dict(protocol_sha256=protocol_hash,
               interpretation="Diagnostic reuse; not independent evidence for a new method.",
               summary=summary, rows=rows))
    print("Completed all fixed controls", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    audit.cv2.setNumThreads(1)
    if parser.parse_args().action == "freeze":
        freeze()
    else:
        run()
