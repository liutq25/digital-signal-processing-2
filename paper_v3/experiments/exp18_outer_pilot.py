"""Development comparison of blind outer-ring fitting on the Exp17 chart and Exp16 crops."""
import json
from pathlib import Path

from PIL import Image
import cv2
import numpy as np
import torch

from fetch_paired_moire import digest, pin, write_json
from paper_v3 import measure_capture_pair as meter
from paper_v3.experiments import exp16_periodic_ablation as real
from paper_v3.experiments import exp17_capture_calibration as chart
from paper_v3.src import outer_periodic


OUT = meter.ROOT/"paper_v3/results/exp18"


def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    real.projection.verify()
    previous = real.OUT/"ablation.json"
    real.require(digest(previous) == json.loads((real.OUT/"provenance.json").read_bytes())["result_sha256"],
                 "Historical results changed")
    files = [Path(__file__), Path(outer_periodic.__file__), Path(meter.__file__), real.PROTOCOL,
             previous, chart.OUT/"phase_sweep.json", meter.TARGET/"target.json"]
    protocol = OUT/"protocol.json"
    pin(protocol, dict(purpose="Post-Exp17 exploratory development. No unseen physical pairs.",
        operation="Use one Exp9 accepted carrier and its estimated phase. Fit RGB coefficients in an "
                  "outer ring, require four-sector agreement and minimum amplitude. Otherwise return input.",
        cases="Clean and distinct frequency on all six panels and all 16 same-frequency phase/support cases "
              "on panel 2. Evaluate standalone on all 40 Exp16 native center boxes; paired contrasts both with input "
              "and original standalone periodic filter. No CNN or re-ranking. Report PSNR, texture and SSIM.",
        files={p.relative_to(meter.ROOT).as_posix(): digest(p) for p in files}))
    def processor(tile):
        out, n = outer_periodic.predict(tile.astype(np.float32)/255, device)
        return out*255, n
    config, blank = meter.load_chart()
    printed = meter.read_rgb(meter.TARGET/"with_print.png")
    controls = {}
    for name, pair in (("clean", (printed,blank)), ("distinct", tuple(meter.read_rgb(chart.DATA/f"distinct_{role}.png")
                                                                     for role in ("printed","blank")))):
        controls[name] = meter.measure(pair, config, blank, processor)
        real.require(controls[name]["measured_panels"] == 6, "Control panel missing")
    config = {**config, "panels": [config["panels"][1]]}
    yy, xx = np.ogrid[:blank.shape[0], :blank.shape[1]]
    phase = 2*np.pi*(xx+yy)/(24*np.sqrt(2))
    x0,y0,x1,y1 = config["panels"][0]["box_xyxy"]
    local = np.zeros(blank.shape[:2], np.float32)
    local[y0:y1,x0:x1] = 1
    local = cv2.GaussianBlur(local,(0,0),6)
    phase_rows = []
    before = json.loads((chart.OUT/"phase_sweep.json").read_bytes())["rows"]
    for old in before:
        angle = phase+np.deg2rad(old["phase_deg"])
        wave = np.cos(angle)[...,None]*[13,-8,-5] + np.sin(angle)[...,None]*[-2,10,-8]
        if old["support"] == "local":
            wave *= local[...,None]
        pair = tuple(np.clip(np.rint(im.astype(float)+wave), 0,255).astype(np.uint8) for im in (printed,blank))
        row, = meter.measure(pair, config, blank, processor)["panels"]
        reference = old["methods"]["periodic"]
        real.require(row["status"]=="measured" and abs(row["raw_blank_rms"]-reference["raw_blank_rms"]) < 1e-5
                     and all(abs(row["channels"][c]["raw_peak"]-reference["channels"][c]["raw_peak"]) < 1e-5
                             for c in ("R","G")), "Phase input did not reproduce")
        phase_rows.append(dict(support=old["support"], phase_deg=old["phase_deg"], measurement=row))
    print("Chart comparison complete", flush=True)
    archived = {(r["dataset"], r["identity"]): r for r in json.loads(previous.read_bytes())["rows"]}
    rows = []
    for cap in json.loads(real.PROTOCOL.read_bytes())["captures"]:
        old = archived[cap["dataset"],cap["identity"]]
        obs, ref = real.audit.decode(cap)
        box = cap["boxes"]["center"]
        x,y,x1,y1 = box
        outer, _ = real.audit.context.surrounding_crop(obs, box)
        prediction, count = outer_periodic.predict(outer, device)
        target = ref[y:y1,x:x1]
        masks = real.audit.dcid.reference_masks(target)
        score = real.audit.measure(prediction[128:384,128:384], target, masks)
        controls_real = old["views"][0]["scores"]
        replay = real.audit.measure(obs[y:y1,x:x1], target, masks)
        real.require(replay == controls_real["input"], "Input comparator differs")
        scores = dict(input=replay, original=controls_real["filter"], outer=score)
        rows.append(dict(dataset=cap["dataset"],group=cap["group"],family=cap["family"],identity=cap["identity"],
                         accepted=count, views=[dict(label="center",scores=scores)]))
    stats = {}
    for domain in ("dcid","vdmoire"):
        chosen = [r for r in rows if r["dataset"]==domain]
        stats[domain] = {m:real.audit.pooled(chosen,m,("input","original","outer"),
                              (("outer","input"),("outer","original"))) for m in ("psnr","texture_psnr","ssim")}
        stats[domain]["accepted"] = sum(r["accepted"] for r in chosen)
        print(domain, stats[domain]["accepted"], stats[domain]["psnr"]["differences"], flush=True)
    result = dict(protocol_sha256=digest(protocol), device=device, chart_controls=controls, phase=phase_rows,
                  real_development=stats, rows=rows)
    real.check_finite(result)
    write_json(OUT/"pilot.json", result)


if __name__ == "__main__":
    run()
