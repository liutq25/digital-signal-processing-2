"""Synthetic calibration and paired chart stress tests. No camera captures are generated."""
import argparse
import json
from pathlib import Path

from PIL import Image
import cv2
import numpy as np
import torch

from paper_v3 import measure_capture_pair as meter
from fetch_paired_moire import digest, write_json


OUT = meter.ROOT / "paper_v3/results/exp17"
DATA = OUT / "synthetic"


def identity(tile):
    return tile, 0


def known_response(tile):
    kernel = cv2.getGaussianKernel(13, 2)
    smooth = cv2.sepFilter2D(tile.astype(np.float32), -1, kernel, kernel)
    return 128 + 0.7*(np.roll(smooth, 2, axis=1)-128), 0


def gain(fx, fy):
    kernel = cv2.getGaussianKernel(13, 2).ravel()
    taps = np.arange(-6, 7)
    return float(0.7*np.sum(kernel*np.cos(2*np.pi*fx*taps))*np.sum(kernel*np.cos(2*np.pi*fy*taps)))


def inject(image, cycles, degrees):
    # A spatially coherent, two-direction RGB oscillation at one carrier frequency.
    yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
    theta = np.deg2rad(degrees)
    phase = 2*np.pi*(np.cos(theta)*xx+np.sin(theta)*yy)/cycles
    wave = np.cos(phase)[..., None]*[13, -8, -5] + np.sin(phase)[..., None]*[-2, 10, -8]
    return np.clip(np.rint(image.astype(float)+wave), 0, 255).astype(np.uint8)


def save_image(path, im):
    if path.exists():
        if not np.array_equal(meter.read_rgb(path), im):
            raise ValueError("Existing synthetic fixture differs: " + str(path))
    else:
        Image.fromarray(im).save(path)


def prepare():
    _, blank = meter.load_chart()
    printed = meter.read_rgb(meter.TARGET / "with_print.png")
    DATA.mkdir(parents=True, exist_ok=True)
    for name, period, angle in (("distinct", 31, 13), ("coincident", 24, 45)):
        for role, chart in (("printed", printed), ("blank", blank)):
            save_image(DATA / f"{name}_{role}.png", inject(chart, period, angle))


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def calibration():
    config, blank = meter.load_chart()
    printed = meter.read_rgb(meter.TARGET / "with_print.png")
    images = tuple(meter.read_rgb(DATA / f"distinct_{role}.png") for role in ("printed", "blank"))
    controlled = meter.measure(images, config, blank, known_response)
    require(controlled["measured_panels"] == 6, "Controlled response requires six panels: " +
            str([(r["status"], r["max_pair_corner_offset_px"]) for r in controlled["panels"]]))
    amp_errors, phase_errors, flat_errors = [], [], []
    nuisance_angle = np.deg2rad(13)
    expected_flat = gain(np.cos(nuisance_angle)/31, np.sin(nuisance_angle)/31)
    for row, panel in zip(controlled["panels"], config["panels"], strict=True):
        theta = np.deg2rad(panel["wavevector_degrees"])
        fx, fy = np.cos(theta)/panel["period_px"], np.sin(theta)/panel["period_px"]
        for chan in row["channels"].values():
            amp_errors.append(abs(chan["amplitude_ratio"]-gain(fx, fy)))
            phase_errors.append(abs((chan["phase_change_deg"] + 2*360*fx + 180) % 360 - 180))
        flat_errors.append(abs(row["blank_rms_ratio"]-expected_flat))
    require(len(amp_errors) == 14 and max(amp_errors) <= 0.015, "Known amplitude response differs")
    require(max(phase_errors) <= 1.0 and max(flat_errors) <= 0.015, "Known phase or nuisance response differs")

    # Two separately projected exposures, with all four markers and six panel borders visible.
    src = np.float32([[0, 0], [1919, 0], [1919, 1079], [0, 1079]])
    dst = np.float32([[121, 63], [1980, 92], [1940, 1158], [146, 1134]])
    transforms = [cv2.getPerspectiveTransform(src, dst+d) for d in
                  (np.float32([[2,1],[3,1],[1,-1],[2,-2]]), np.zeros_like(dst))]
    warped = [cv2.warpPerspective(im, H, (2100, 1230)) for im, H in zip((printed, blank), transforms)]
    perspective = meter.measure(warped, config, blank, identity)
    require(perspective["measured_panels"] == 6, "Valid projective exposures rejected: " +
            str([(r["status"], r["max_pair_corner_offset_px"]) for r in perspective["panels"]]))
    src_gain_errors, src_phase_errors = [], []
    for row, panel in zip(perspective["panels"], config["panels"], strict=True):
        for j, name in enumerate("RGB"):
            if name in row["channels"]:
                c = row["channels"][name]
                amp = panel["peak_amplitude_rgb8"][j]
                src_gain_errors.append(abs(c["raw_peak"]/amp-1))
                src_phase_errors.append(abs(c["raw_phase_relative_to_display_deg"]))
                require(abs(c["amplitude_ratio"]-1) < 1e-6, "Identity processing changed print")
    require(max(src_gain_errors)<0.15 and max(src_phase_errors)<15, "Projective chart recovery failed")
    slipped = printed.copy()
    # Displace one whole panel relative to the unchanged outer markers.
    x, y, end_x, end_y = config["panels"][3]["box_xyxy"]
    area = slipped[y-12:end_y+12, x-12:end_x+12]
    area[:] = np.roll(area, 5, axis=1)
    rejected = meter.measure((slipped, blank), config, blank, identity)
    require(rejected["measured_panels"] == 5 and rejected["panels"][3]["status"] == "local_registration_failed",
            "A local five-pixel displacement should reject only its panel")
    hidden = printed.copy()
    hidden[50:185, 50:185] = 255
    try:
        meter.register(hidden, config)
    except ValueError as exc:
        require("four physical chart markers" in str(exc), "Unexpected error in missing-marker control")
    else:
        raise ValueError("Missing marker accepted")
    write_json(OUT/"calibration.json", dict(origin="synthetic", physical_pairs=0, status="passed",
        measurement_sha256=digest(Path(meter.__file__)), implementation_sha256=digest(Path(__file__)),
        target_sha256=digest(meter.TARGET/"target.json"), tested_channels=len(amp_errors),
        max_amplitude_ratio_error=max(amp_errors), max_phase_error_deg=max(phase_errors),
        expected_blank_ratio=expected_flat, max_blank_rms_ratio_error=max(flat_errors),
        projective_identity=perspective, max_projective_raw_amplitude_error=max(src_gain_errors),
        max_projective_raw_phase_error_deg=max(src_phase_errors), known_transfer=controlled,
        displaced_panel_result=rejected["panels"][3], obscured_marker_rejected=True))
    print("Calibration passed", max(amp_errors), max(phase_errors), max(flat_errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "calibrate"])
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if parser.parse_args().action == "prepare":
        prepare()
    else:
        calibration()
