"""Check both crop inference paths and count missed CNN improvements on frozen measurements."""
from hashlib import sha256
import json

from PIL import Image
import cv2
import numpy as np

from paper_v3.experiments import exp11_screen_transfer as experiment
from fetch_paired_moire import digest, write_json
import torch


def main():
    root, out, study = experiment.ROOT, experiment.OUT, experiment.study
    measurements = out/"guarded_confirmation.json"
    result = json.loads(measurements.read_bytes())
    protocol = experiment.verify(experiment.PROTOCOL)
    if result["protocol_sha256"] != digest(experiment.PROTOCOL):
        raise ValueError("Measurement protocol mismatch")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    checks = []
    for group, identity, active in (("example", "iphone_3/0038", True), ("bypass_example", "iphone_3/0042", False)):
        cap = next(r for r in protocol["sources"] if r["dataset"] == "dcid" and r["identity"] == identity)
        row = next(r for r in result["rows"] if r["dataset"] == "dcid" and r["identity"] == identity)
        view = next(v for v in row["views"] if v["label"] == "center")
        record = json.loads((out/group/"inference.json").read_bytes())
        files = {k: {**f, "path": str(root/f["path"])} for k, f in cap["files"].items()}
        crops = study.decoded_crops({"files": files}, cap)
        obs, ref = crops["m"]["center"], crops["gt"]["center"]
        pre, components, _ = study.estimate_structured_rank2(obs, device=record["device"])
        prediction = experiment.preserve_tone(pre, study.course(study.old.load_cnn(), pre)) if active else pre
        pixel_hash = sha256(np.rint(prediction*255).astype(np.uint8).tobytes()).hexdigest()
        with Image.open(out/group/"restored.png") as im:
            written = sha256(np.asarray(im.convert("RGB")).tobytes()).hexdigest()
        value = study.old.score(prediction, ref, None)["full"]
        if not (written == pixel_hash == record["restored_rgb8_sha256"]
                and record["applied_cnn"] == active == view["route"]["applied_cnn"]
                and cap["boxes"]["center"] == record["crop_xyxy"]
                and record["input_sha256"] == cap["files"]["m"]["sha256"]
                and len(components) == view["periodic_components"] == record["periodic_components"]
                and abs(value-view["scores"]["adaptive"]["psnr"]) < 1e-4):
            raise ValueError(f"Normal entry point disagrees with frozen evaluation in {identity}")
        checks.append(dict(id=identity, applied_cnn=active, rgb8_sha256=pixel_hash, psnr=value))
    opportunities = {}
    for domain in ("dcid", "vdmoire"):
        groups = {}
        for active in (False, True):
            deltas = [v["scores"]["tone_exp9"]["psnr"]-v["scores"]["filter"]["psnr"]
                      for r in result["rows"] if r["dataset"] == domain for v in r["views"]
                      if v["route"]["applied_cnn"] == active]
            groups["on" if active else "off"] = dict(crops=len(deltas), gain_gt_020=sum(d>0.20 for d in deltas),
                loss_gt_020=sum(d < -0.20 for d in deltas), mean_delta_db=float(np.mean(deltas)) if deltas else None)
        opportunities[domain] = groups
    write_json(out/"verification.json", dict(measurements_sha256=digest(measurements), entry_checks=checks,
               posthoc_paired_tone_cnn_minus_filter=opportunities))
    print("Normal entry point reproduced both independent RGB pixel hashes.", flush=True)


if __name__ == "__main__":
    main()
