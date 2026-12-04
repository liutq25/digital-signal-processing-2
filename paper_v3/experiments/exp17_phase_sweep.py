"""Post-diagnostic phase sweep on the red/green panel. Known-carrier comparison is privileged."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch

from paper_v3 import measure_capture_pair as meter
from paper_v3.experiments.exp17_capture_calibration import OUT, require
from fetch_paired_moire import digest, pin, write_json


def annulus_fit(tile):
    yy, xx = np.indices(tile.shape[:2])
    phase = (2*np.pi/24/np.sqrt(2))*(xx+yy)
    design = np.stack([np.cos(phase), np.sin(phase)], axis=2)
    rgb = tile.astype(np.float32)
    # Remove slow background on both sides of the linear fit.
    blur = lambda a: cv2.GaussianBlur(a, (0, 0), 6)
    band, basis = rgb-blur(rgb), design-blur(design)
    radii = np.maximum(abs(xx-255.5), abs(yy-255.5))
    mask = (radii >= 192) & (radii < 235) & np.all((rgb > 12) & (rgb < 243), axis=2)
    if mask.sum() < 1024:
        return rgb, 0
    X, Y = basis[mask], band[mask]
    weights = np.ones((len(X), 1))
    for _ in range(4):
        coefficients = np.linalg.lstsq(X*weights, Y*weights, rcond=None)[0]
        residual = np.linalg.norm(Y-X@coefficients, axis=1, keepdims=True)
        weights = np.sqrt(np.minimum(1, max(1.0, 2*np.median(residual))/np.maximum(residual, 1e-8)))
    return np.clip(rgb-design@coefficients, 0, 255).astype(np.float32), 1


def experiment():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    config, blank = meter.load_chart()
    config = {**config, "panels": [config["panels"][1]]}
    printed = meter.read_rgb(meter.TARGET / "with_print.png")
    yy, xx = np.ogrid[:blank.shape[0], :blank.shape[1]]
    carrier = (xx+yy)*(2*np.pi/24/np.sqrt(2))
    # Localized negative control: nuisance has no evidence in the ring used by the comparator.
    x0,y0,x1,y1 = config["panels"][0]["box_xyxy"]
    local = np.zeros(blank.shape[:2], np.float32)
    local[y0:y1,x0:x1] = 1
    local = cv2.GaussianBlur(local, (0,0), 6)
    protocol = OUT/"phase_protocol.json"
    phases = list(range(0, 360, 45))
    pin(protocol, dict(origin="synthetic", order="After first coincident case. Same chart, not a new holdout.",
        phases_deg=phases, support=["global", "local"], period_display_px=24, direction_deg=45,
        blind_method="Original structured periodic estimator. All choices identical to initial stress test.",
        privileged_control="Given generating frequency/direction, fit color coefficients only on native "
                           "Chebyshev radius 192..235. No ground truth phase/amplitude or blank mate used in inference.",
        files={str(p.relative_to(meter.ROOT).as_posix()): digest(p) for p in
               (Path(__file__), Path(meter.__file__), meter.PERIODIC, meter.TARGET/"target.json")}))
    rows = []
    for support in ("global", "local"):
        for offset in phases:
            t = carrier + np.deg2rad(offset)
            field = np.cos(t)[...,None]*[13,-8,-5]+np.sin(t)[...,None]*[-2,10,-8]
            if support == "local":
                field *= local[...,None]
            images = tuple(np.clip(np.rint(img.astype(float)+field), 0, 255).astype(np.uint8) for img in (printed, blank))
            record = dict(support=support, phase_deg=offset, methods={})
            for name, method in (("periodic", meter.periodic_filter), ("known_carrier_ring", annulus_fit)):
                result = meter.measure(images, config, blank, method)
                require(result["measured_panels"] == 1, f"Invalid phase case: {offset} {support}")
                record["methods"][name] = result["panels"][0]
            rows.append(record)
        print(f"Completed {support} phase series", flush=True)
    first = json.loads((OUT/"coincident.json").read_bytes())["panels"][1]
    replay = rows[0]["methods"]["periodic"]
    require(max(abs(replay["channels"][c]["amplitude_ratio"]-first["channels"][c]["amplitude_ratio"])
                for c in ("R","G")) < 1e-6, "Zero phase differs from initial stress test")
    summary = []
    for support in ("global","local"):
        for method in ("periodic","known_carrier_ring"):
            subset = [r["methods"][method] for r in rows if r["support"] == support]
            amps = [val["amplitude_ratio"] for row in subset for val in row["channels"].values()]
            blanks = [row["blank_rms_ratio"] for row in subset]
            summary.append(dict(support=support, method=method, print_ratio_range=[min(amps),max(amps)],
                blank_ratio_range=[min(blanks),max(blanks)],
                phases_with_over_10pct_print_change=sum(any(abs(v["amplitude_ratio"]-1)>0.10 for v in
                    row["channels"].values()) for row in subset)))
    write_json(OUT/"phase_sweep.json", dict(origin="synthetic", protocol_sha256=digest(protocol), rows=rows, summary=summary))
    print(json.dumps(summary))


if __name__ == "__main__":
    experiment()
