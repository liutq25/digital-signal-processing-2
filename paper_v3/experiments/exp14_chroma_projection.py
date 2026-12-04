"""Fixed chroma-only neural residual ablation on previously scored captures."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from paper_v3.experiments import exp13_simple_controls as previous
from fetch_paired_moire import digest, pin, write_json
import numpy as np
import torch


audit = previous.audit
OUT = audit.ROOT / "paper_v3/results/exp14"
PROTOCOL = OUT / "protocol.json"
NEW = ("cnn_chroma", "esd_chroma")
METHODS = (*previous.METHODS, *NEW)
PAIRS = tuple((model, base) for model in NEW for base in
              ("input", "tone512", "esd_tone512", "chroma_s1", "chroma_s2"))


def chroma_prediction(observed, predicted):
    """Project the neural residual orthogonally to (1,1,1) before tone preservation."""
    residual = predicted - observed
    chroma = residual - residual.mean(axis=2, keepdims=True)
    slow = audit.cv2.GaussianBlur(chroma, (0, 0), 8, borderType=audit.cv2.BORDER_REFLECT_101)
    correction = chroma - slow
    unclipped = observed + correction
    # Arithmetic RGB mean, not weighted photometric luminance. Gamut clipping can break the invariant.
    result = np.clip(unclipped, 0, 1)
    return result, dict(clipped_channel_fraction=float(np.mean((unclipped < 0) | (unclipped > 1))),
                        unclipped_rgb_mean_max_error=float(np.max(np.abs(correction.mean(axis=2)))),
                        final_rgb_mean_max_error=float(np.max(np.abs(result.mean(axis=2)-observed.mean(axis=2)))))


def freeze():
    paths = (Path(__file__).resolve(), previous.PROTOCOL, previous.OUT / "controls.json",
             previous.OUT / "verification.json")
    spec = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                files={p.relative_to(audit.ROOT).as_posix(): digest(p) for p in paths},
                purpose="Post-Exp13 diagnostic ablation. Test whether chroma-only learned residuals reduce "
                        "the texture damage of full RGB corrections. All images have been scored already.",
                data="All 206 captures, same native 512px contexts and 412 central 256px score boxes.",
                operation="For each frozen model residual r=prediction-observed, use P(r)=r-mean_RGB(r). "
                          "Return clip(observed+P(r)-Gaussian_sigma8(P(r)),0,1). No routing, learned "
                          "parameters, reference at inference, dataset-dependent setting or coefficient sweep.",
                interpretation="The projection preserves arithmetic RGB mean before clipping, not weighted "
                               "luminance. Report clipping and both mean errors. Compare CNN and ESDNet "
                               "separately with their full RGB tone-preserving arms and both chroma controls.",
                statistics="Same Exp12 capture/family/group means and 5000 paired draws. All seven metrics, "
                           "alignment, prior-round and video-prefix sensitivity. Unadjusted descriptive intervals.",
                screen="A candidate warrants independent confirmation only if its PSNR gain versus input "
                       "is at least 0.10 dB in each dataset with lower CI>0, texture-PSNR lower CI>=-0.05 dB, "
                       "SSIM lower CI>=-0.002, and PSNR lower CI versus chroma_s2>0 in each dataset. "
                       "These are post-Exp13 development criteria, not a held-out success claim. "
                       "Report all outcomes and do not retune within this experiment.")
    pin(PROTOCOL, spec)
    print("Frozen two chroma-only learned corrections", flush=True)


def verify():
    spec = json.loads(PROTOCOL.read_bytes())
    for rel, expected in spec["files"].items():
        if digest(audit.ROOT / rel) != expected:
            raise ValueError(f"Frozen chroma dependency changed: {rel}")
    return previous.verify()


@torch.inference_mode()
def run():
    spec = verify()
    baseline = json.loads((previous.OUT / "controls.json").read_bytes())
    lookup = {(r["dataset"], r["identity"]): r for r in baseline["rows"]}
    protocol_hash = digest(PROTOCOL)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cnn, esd = audit.dcid.old.load_cnn(), audit.dcid.load_esdnet(device)
    rows = []
    for cap in spec["captures"]:
        cache = OUT / "captures" / cap["dataset"] / (cap["identity"].replace("/", "_") + ".json")
        old = lookup[cap["dataset"], cap["identity"]]
        if cache.exists():
            stored = json.loads(cache.read_bytes())
            if stored["protocol_sha256"] != protocol_hash:
                raise ValueError("Chroma cache protocol mismatch")
            row = stored["record"]
        else:
            obs, clean = audit.decode(cap)
            views = []
            for view in old["views"]:
                x0, y0, x1, y1 = cap["boxes"][view["label"]]
                outer, _ = audit.context.surrounding_crop(obs, [x0, y0, x1, y1])
                reference = clean[y0:y1, x0:x1]
                masks = audit.dcid.reference_masks(reference)
                predictions = dict(cnn_chroma=audit.cnn_predict(cnn, outer, audit.estimate_sigma(outer)),
                                   esd_chroma=audit.context.predict_esdnet(esd, outer))
                scores, diagnostics = dict(view["scores"]), {}
                for name, output in predictions.items():
                    counterpart = "tone512" if name == "cnn_chroma" else "esd_tone512"
                    full_rgb = audit.preserve_tone(outer, output)[128:384, 128:384]
                    replay = audit.measure(full_rgb, reference, masks)
                    error = max(abs(v-view["scores"][counterpart][k]) for k, v in replay.items() if v is not None)
                    if error > 1e-6:
                        raise ValueError("Full-RGB comparator did not reproduce")
                    prediction, diagnostic = chroma_prediction(outer, output)
                    scores[name] = audit.measure(prediction[128:384, 128:384], reference, masks)
                    diagnostics[name] = dict(**diagnostic, comparator_max_score_error=error)
                views.append({**view, "scores": scores, "projection_diagnostics": diagnostics})
            row = {**old, "views": views}
            write_json(cache, dict(protocol_sha256=protocol_hash, record=row))
        rows.append(row)
        if len(rows) % 24 == 0 or len(rows) == len(spec["captures"]):
            print(f"Chroma projection {len(rows)}/{len(spec['captures'])}", flush=True)
    summary, screen = {}, {}
    for domain in ("dcid", "vdmoire"):
        chosen = [r for r in rows if r["dataset"] == domain]
        stats = {m: audit.pooled(chosen, m, METHODS, PAIRS) for m in audit.METRICS}
        stats["aligned_psnr"] = audit.pooled(chosen, "psnr", METHODS, PAIRS, aligned=True)
        stats["by_prior_round"] = {
            split: audit.pooled([r for r in chosen if r["split"] == split], "psnr", METHODS, PAIRS)
            for split in ("exp10", "exp11")}
        if domain == "vdmoire":
            stats["prefix_psnr"] = audit.pooled(
                [{**r, "family": r["identity"].split("/")[1][:4]} for r in chosen], "psnr", METHODS, PAIRS)
        summary[domain] = stats
        screen[domain] = {}
        for name in NEW:
            delta = stats["psnr"]["differences"][name + "_vs_input"]
            screen[domain][name] = dict(
                psnr=delta["mean"] >= 0.10 and delta["ci95"][0] > 0,
                texture=stats["texture_psnr"]["differences"][name + "_vs_input"]["ci95"][0] >= -0.05,
                ssim=stats["ssim"]["differences"][name + "_vs_input"]["ci95"][0] >= -0.002,
                simple_control=stats["psnr"]["differences"][name + "_vs_chroma_s2"]["ci95"][0] > 0)
    write_json(OUT / "projection.json", dict(protocol_sha256=protocol_hash, device=device,
               independent_confirmation=False, summary=summary, development_screen=screen, rows=rows))
    print(json.dumps(screen), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    audit.cv2.setNumThreads(1)
    if parser.parse_args().action == "freeze":
        freeze()
    else:
        run()
