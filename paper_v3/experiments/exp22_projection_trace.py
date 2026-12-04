"""Trace the on/off network-output difference through the frozen color projection."""
import argparse
import json
from pathlib import Path

from paper_v3.experiments import exp22_scene_ablation as study
from fetch_paired_moire import digest, pin, write_json


pilot = study.pilot
np = pilot.np
OUT = study.OUT
PARENT = OUT / "ablation.json"
PLAN = OUT / "trace_protocol.json"
STAGES = ("network_rgb", "chroma", "highpass_chroma", "final")


def trace(cap, image, reference, view, model, device):
    box = cap["boxes"][view["label"]]
    outer, _ = pilot.audit.context.surrounding_crop(image, box)
    inner = np.s_[128:384, 128:384]
    x0, y0, x1, y1 = box
    clean = reference[y0:y1, x0:x1]
    masks = pilot.audit.dcid.reference_masks(clean)
    filtered, peaks, _ = pilot.estimate_structured_rank2(outer, device=device)
    study.require(not np.array_equal(outer, filtered) and len(peaks) == view["kept_components"],
                  "Activation differs from the parent experiment")
    raw = pilot.audit.context.predict_esdnet(model, outer)
    on = pilot.audit.context.predict_esdnet(model, filtered)
    final_off, _ = pilot.projection.chroma_prediction(outer, raw)
    final_on, _ = pilot.projection.chroma_prediction(outer, on)
    outputs = {"input": outer, "filter": filtered, "raw": raw, "filtered_raw": on,
               "candidate": final_off, "filtered_candidate": final_on}
    replay = max(abs(pilot.audit.measure(value[inner], clean, masks)["psnr"] - view["scores"][k]["psnr"])
                 for k, value in outputs.items())
    study.require(replay <= 1e-6, "A replayed PSNR differs")
    delta = on - raw
    chroma = delta - delta.mean(axis=2, keepdims=True)
    cv = pilot.audit.cv2
    detail = chroma - cv.GaussianBlur(chroma, (0, 0), 8, borderType=cv.BORDER_REFLECT_101)
    stages = (delta, chroma, detail, final_on - final_off)
    # All regions have the same native area. Store 8-bit RMS per channel/sample.
    rms = {name: float(255 * np.sqrt(np.mean(arr[inner].astype(np.float64)**2)))
           for name, arr in zip(STAGES, stages, strict=True)}
    # Reapply clipping to the off-branch preclip image plus the predicted linear difference.
    residual = raw - outer
    off_chroma = residual - residual.mean(axis=2, keepdims=True)
    off_detail = off_chroma - cv.GaussianBlur(off_chroma, (0, 0), 8, borderType=cv.BORDER_REFLECT_101)
    reconstruction = np.clip(outer + off_detail + detail, 0, 1)
    error = float(np.abs(reconstruction - final_on).max())
    study.require(error < 1e-6, "Linear trace does not reconstruct the filtered branch")
    return dict(dataset=cap["dataset"], identity=cap["identity"], label=view["label"], rms_rgb8=rms,
                replay_psnr_max_error=replay, reconstruction_max_error=error)


def summarize(rows):
    rms = {k: float(np.sqrt(np.mean([r["rms_rgb8"][k]**2 for r in rows]))) for k in STAGES}
    energy = {k: (rms[k] / rms["network_rgb"])**2 for k in STAGES}
    return dict(regions=len(rows), pooled_rms_rgb8=rms, fraction_of_network_difference_energy=energy)


def main(output):
    study.scenes.check_files(json.loads(study.PROTOCOL.read_bytes()))
    files = [Path(__file__).resolve(), PARENT, study.PROTOCOL, Path(pilot.projection.__file__)]
    pin(PLAN, dict(
        scope="Post-hoc explanatory analysis of all and only Exp22 changed contexts; no fitted parameters.",
        measure="Compare on-off network RGB difference, residual after RGB mean removal, after sigma-8 "
                "Gaussian high-pass and after clipping. Score only the inner 256x256. Pool energy by "
                "summing squared differences over all pixels and channels of equally sized active views. "
                "Reference is network RGB difference energy, not error to ground truth.",
        checks="Reproduce six PSNRs in each active view to 1e-6 dB. Use linearity through both "
               "projections to reconstruct the filtered-branch clipped output to 1e-6 in [0,1].",
        files={p.relative_to(study.scenes.ROOT).as_posix(): digest(p) for p in files}))
    parent = json.loads(PARENT.read_bytes())
    study.require(parent["protocol_sha256"] == digest(study.PROTOCOL), "Parent protocol differs")
    caps, _ = study.inputs()
    records = {(r["dataset"], r["identity"]): r for r in parent["rows"]}
    pilot.audit.cv2.setNumThreads(1)
    pilot.torch.set_num_threads(2)
    pilot.torch.backends.cudnn.benchmark = False
    pilot.torch.backends.cudnn.deterministic = True
    device = "cuda" if pilot.torch.cuda.is_available() else "cpu"
    model = pilot.audit.dcid.load_esdnet(device)
    rows = []
    with pilot.torch.inference_mode():
        for cap in caps:
            record = records[cap["dataset"], cap["identity"]]
            active = [v for v in record["views"] if v["context_changed"]]
            if active:
                image, reference = pilot.audit.decode(cap)
                for view in active:
                    rows.append(trace(cap, image, reference, view, model, device))
    summary = {}
    for domain in study.DOMAIN_COUNTS:
        chosen = [r for r in rows if r["dataset"] == domain]
        study.require(len(chosen) == parent["summary"][domain]["changed_contexts"], "Active sample differs")
        summary[domain] = summarize(chosen)
    result = dict(protocol_sha256=digest(PLAN), device=device, rows=rows, summary=summary)
    study.check_finite(result)
    write_json(output, result)
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "projection_trace.json")
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix.lower() != ".json":
        parser.error("Choose a new .json output path")
    main(args.out)
