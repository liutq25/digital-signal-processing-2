"""Measure print transfer and blank-panel residuals on a registered pair of screen photos."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps
import cv2
import numpy as np

from fetch_paired_moire import digest, write_json
from restore_photo import render_srgb


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "paper_v3/results/exp11/capture_target"
PERIODIC = ROOT / "paper_v3/src/structured_rank2.py"


def read_rgb(path):
    with Image.open(path) as image:
        if image.mode != "RGB" or image.format not in {"JPEG", "PNG"}:
            raise ValueError(f"Expected an RGB JPEG or PNG: {path}")
        rgb = ImageOps.exif_transpose(image)
        profile = image.info.get("icc_profile")
        if profile:
            rgb = render_srgb(rgb, profile)
        return np.array(rgb)


def load_chart():
    config = json.loads((TARGET / "target.json").read_bytes())
    for name, expected in config["files"].items():
        if digest(TARGET / name) != expected:
            raise ValueError(f"Chart file changed: {name}")
    return config, read_rgb(TARGET / "without_print.png")


def project(points, transform):
    data = np.ascontiguousarray(points, dtype=np.float32)
    return cv2.perspectiveTransform(data.reshape(-1, 1, 2), transform).reshape(data.shape)


def register(image, config):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    corners, ids, _ = detector.detectMarkers(gray)
    wanted = config["marker_boxes_xyxy"]
    found = {}
    for key, pts in zip([] if ids is None else ids.ravel(), corners):
        key = str(key)
        if key in wanted:
            if key in found:
                raise ValueError("Ambiguous duplicate corner marker")
            found[key] = pts.reshape(4, 2)
    if set(found) != set(wanted):
        raise ValueError("The four physical chart markers must be visible")
    src, dst = [], []
    for key, (x, y, x1, y1) in wanted.items():
        src.extend(((x, y), (x1-1, y), (x1-1, y1-1), (x, y1-1)))
        dst.extend(found[key])
    transform, _ = cv2.findHomography(np.float32(src), np.float32(dst), 0)
    if transform is None or not np.isfinite(transform).all():
        raise ValueError("Unusable marker homography")
    error = np.linalg.norm(project(dst, np.linalg.inv(transform)) - src, axis=1)
    if max(error) > 3:
        raise ValueError(f"Marker registration error {max(error):.2f} exceeds 3 chart pixels")
    width, height = config["size"]
    aligned = cv2.warpPerspective(gray, transform, (width, height), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    return transform, cv2.GaussianBlur(aligned, (0, 0), 2), float(max(error))


def corner_checks(template_gray, aligned_gray, box):
    x0, y0, x1, y1 = box
    checks = []
    for x, y in ((x0,y0), (x1-1,y0), (x1-1,y1-1), (x0,y1-1)):
        template = template_gray[y-16:y+17, x-16:x+17]
        region = aligned_gray[y-24:y+25, x-24:x+25]
        corr = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (a, b) = cv2.minMaxLoc(corr)
        # Parabolic interpolation at the correlation peak (display-pixel units).
        def offset(line, i):
            if not 0 < i < len(line)-1:
                return 0.0
            left, center, right = map(float, line[i-1:i+2])
            curvature = left - 2*center + right
            return float(np.clip(0.5*(left-right)/curvature, -0.5, 0.5)) if curvature < -1e-8 else 0.0
        dx, dy = a-8+offset(corr[b], a), b-8+offset(corr[:, a], b)
        checks.append(dict(dx=dx, dy=dy, correlation=float(peak)))
    return checks


def panel_geometry(image, transform, panel):
    x0, y0, x1, y1 = panel["box_xyxy"]
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    maps = project(np.stack((xx, yy), axis=-1), transform)
    center = project([[(x0+x1-1)/2, (y0+y1-1)/2]], transform)[0]
    left, top = np.rint(center).astype(int)-256
    if left < 0 or top < 0 or left+512 > image.shape[1] or top+512 > image.shape[0]:
        raise ValueError("Native 512-pixel panel context extends outside photograph")
    local = np.ascontiguousarray(maps-[left, top], dtype=np.float32)
    valid = np.all((local >= 128) & (local < 383), axis=2)
    # For f_display, f_camera = J^{-T} f_display, even when the chart is skewed.
    theta = np.deg2rad(panel["wavevector_degrees"])
    fx, fy = np.array([np.cos(theta), np.sin(theta)]) / panel["period_px"]
    dy, dx = np.gradient(maps, axis=(0, 1))
    det = dx[..., 0]*dy[..., 1] - dx[..., 1]*dy[..., 0]
    period = abs(det) / np.maximum(np.hypot(dy[..., 1]*fx-dx[..., 1]*fy,
                                            dx[..., 0]*fy-dy[..., 0]*fx), 1e-10)
    return image[top:top+512, left:left+512], local, valid, period


def sample(tile, maps):
    return cv2.remap(tile.astype(np.float32), maps, None, cv2.INTER_LINEAR)


def fit_panel(printed, blank, mask, panel):
    yy, xx = np.indices(mask.shape, dtype=float)
    xx, yy = xx[mask]+0.5, yy[mask]+0.5
    plane = np.column_stack((np.ones(len(xx)), (xx-xx.mean())/100, (yy-yy.mean())/100))
    theta = np.deg2rad(panel["wavevector_degrees"])
    angle = 2*np.pi*(xx*np.cos(theta)+yy*np.sin(theta))/panel["period_px"]
    design = np.column_stack((plane, np.cos(angle), np.sin(angle)))
    delta = (printed[mask] - blank[mask]).astype(float)
    coef = np.linalg.lstsq(design, delta, rcond=None)[0]
    blank_samples = blank[mask]
    residual = blank_samples - plane @ np.linalg.lstsq(plane, blank_samples, rcond=None)[0]
    z = coef[-2] - 1j*coef[-1]
    return z, float(np.sqrt(np.mean(residual**2))), float(np.sqrt(np.mean(delta**2)))


def periodic_filter(tile):
    import torch
    from paper_v3.src.structured_rank2 import estimate_structured_rank2
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out, peaks, _ = estimate_structured_rank2(tile.astype(np.float32)/255, device=device)
    return out*255, len(peaks)


def measure(images, config, template, processor):
    printed, blank = images
    if printed.shape != blank.shape or np.array_equal(printed, blank):
        raise ValueError("Supply different exposures with matching displayed pixel dimensions")
    template_gray = cv2.GaussianBlur(cv2.cvtColor(template, cv2.COLOR_RGB2GRAY), (0,0), 2)
    registrations = [register(im, config) for im in images]
    rows = []
    for panel in config["panels"]:
        row = dict(label=panel["label"], support=panel["support"])
        checks = [corner_checks(template_gray, reg[1], panel["box_xyxy"]) for reg in registrations]
        row["local_checks_printed_blank"] = checks
        shift = np.array([[[c["dx"], c["dy"]] for c in corners] for corners in checks])
        row["max_corner_error_px"] = float(np.linalg.norm(shift, axis=2).max())
        row["max_pair_corner_offset_px"] = float(np.linalg.norm(shift[0]-shift[1], axis=1).max())
        quality = min(c["correlation"] for corners in checks for c in corners)
        if quality < 0.65 or row["max_corner_error_px"] > 2 or row["max_pair_corner_offset_px"] > 1:
            rows.append(dict(**row, status="local_registration_failed"))
            continue
        try:
            tiles = [panel_geometry(im, reg[0], panel) for im, reg in zip(images, registrations)]
        except ValueError as exc:
            rows.append(dict(**row, status="insufficient_context", detail=str(exc)))
            continue
        mask = tiles[0][2] & tiles[1][2]
        yy, xx = np.indices(mask.shape)
        h, w = mask.shape
        mask &= (xx>=8) & (xx<w-8) & (yy>=8) & (yy<h-8)
        if panel["support"] == "circle":
            mask &= (xx+0.5-w/2)**2+(yy+0.5-h/2)**2 <= (w/3-8)**2
        row["measured_pixels"] = int(mask.sum())
        if mask.sum() < 4096:
            rows.append(dict(**row, status="insufficient_common_support"))
            continue
        min_period = min(float(t[3][mask].min()) for t in tiles)
        row["min_native_pixels_per_chart_cycle"] = min_period
        if panel["support"] != "control" and min_period < 4:
            rows.append(dict(**row, status="inadequate_print_sampling"))
            continue
        observed = [sample(tile, maps) for tile, maps, _, _ in tiles]
        processed, components = [], []
        for tile, maps, _, _ in tiles:
            output, count = processor(tile)
            processed.append(sample(output, maps))
            components.append(count)
        before, blank_before, pair_rms = fit_panel(*observed, mask, panel)
        after, blank_after, new_pair_rms = fit_panel(*processed, mask, panel)
        channels = {}
        for j, color in enumerate("RGB"):
            if panel["peak_amplitude_rgb8"][j] <= 0:
                continue
            active = abs(before[j]) >= 2
            channels[color] = dict(raw_peak=float(abs(before[j])), output_peak=float(abs(after[j])),
                raw_phase_relative_to_display_deg=float(np.angle(before[j]*np.exp(-2j*np.pi*panel["phase_offset_cycles"][j]), deg=True)) if active else None,
                amplitude_ratio=float(abs(after[j]/before[j])) if active else None,
                phase_change_deg=float(np.angle(after[j]/before[j], deg=True)) if active and abs(after[j]) >= 2 else None)
        rows.append(dict(**row, status="measured", components_printed_blank=components, channels=channels,
            raw_blank_rms=blank_before, output_blank_rms=blank_after,
            blank_rms_ratio=blank_after/blank_before if blank_before >= 1 else None,
            raw_pair_difference_rms=pair_rms, output_pair_difference_rms=new_pair_rms))
    return dict(marker_max_error_chart_px=[reg[2] for reg in registrations],
                panels=rows, measured_panels=sum(r["status"] == "measured" for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--printed", type=Path, required=True)
    parser.add_argument("--blank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New JSON result path")
    parser.add_argument("--origin", choices=["physical", "synthetic"], required=True)
    parser.add_argument("--setup", required=True, help="Camera/display, pose and capture settings, or simulation ID")
    args = parser.parse_args()
    if args.out.suffix.lower() != ".json" or args.out.exists() or args.out.with_suffix(".tmp").exists():
        parser.error("Choose a new .json output path")
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    config, template = load_chart()
    paths = [args.printed, args.blank]
    hashes = [digest(p) for p in paths]
    images = [read_rgb(p) for p in paths]
    if args.origin == "physical" and any(np.array_equal(im, src) for src in
            (template, read_rgb(TARGET / "with_print.png")) for im in images):
        parser.error("A display-source image was supplied as a physical exposure")
    result = measure(images, config, template, periodic_filter)
    result.update(origin=args.origin, setup=args.setup, method="Exp9 structured periodic filter alone",
        image_files=[str(p.resolve()) for p in paths], image_sha256=hashes, target_sha256=digest(TARGET/"target.json"),
        measurement_sha256=digest(Path(__file__)), filter_sha256=digest(PERIODIC),
        device="cuda" if torch.cuda.is_available() else "cpu", opencv=cv2.__version__)
    write_json(args.out, result)
    print(f"{result['measured_panels']}/{len(result['panels'])} panels measured: {args.out}")
    if result["measured_panels"] != len(result["panels"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
