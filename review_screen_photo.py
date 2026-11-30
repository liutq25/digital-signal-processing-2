"""Single-photo diagnostics and paired reference controls for weak screen bands."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from benchmark_refined import digest, metrics
from restore_image import restore_cubic_jpeg
from restore_photo import denoise_screen_background, preserve_tone, read_photo, render_srgb, SRGB_BYTES
from screen_banding import LUMA, background_grid, fit_background, remove_page_bands, trend, waves
from train_jpeg_course import encode, write_json


ROOT = Path(__file__).resolve().parent
CASES = ROOT / "results/photo_cases"
OUT = CASES / "screen"
INPUT = CASES / "inputs/screen.jpg"
PAGE = (0, 372, 1279, 1152)  # Selected from the visible document boundaries.
TEXT_BOXES = [(156, 509, 1190, 569), (175, 978, 892, 1138)]


def pixels(a):
    return np.rint(a.clip(0, 1)*255).astype(np.uint8)


def previous_photo(frame):
    result, info = restore_cubic_jpeg(frame)
    if not info["peaks"]:
        result = preserve_tone(frame, result)
    return pixels(result), info


def read_export(folder, source_hash, profile):
    info = json.loads((folder / "inference.json").read_bytes())
    if info["source_sha256"] != source_hash:
        raise ValueError("CLI output was generated from a different photo")
    with Image.open(folder / "restored.png") as image:
        if image.info.get("icc_profile") != profile:
            raise ValueError("Source color profile missing from native PNG")
        rgb = np.array(image)
        standard = np.asarray(render_srgb(image, profile))
    with Image.open(folder / "restored_srgb.png") as exported:
        np.testing.assert_array_equal(exported, standard)
    return rgb, info


def cell_means(page, grid):
    ny, nx = grid.flat.shape
    k = grid.step
    return page[:ny*k, :nx*k].reshape(ny, k, nx, k, 3).mean(axis=(1, 3))


def detrend(values, polynomial):
    return values - polynomial @ np.linalg.lstsq(polynomial, values, rcond=None)[0]


def rms(values):
    return float(np.sqrt(np.mean(values**2, dtype=float)))


def predict_lower_strip(page, grid):
    h, w = page.shape[:2]
    rows = 2*h//3
    fit, info = fit_background(background_grid(page[:rows]), w, rows)
    if fit is None:
        return dict(accepted=False, fit=info)
    frequency, coef = fit
    keep = grid.flat & (grid.xy[:, :, 1] >= .32)
    xy, sampled = grid.xy[keep], grid.rgb[keep]
    upper_xy = xy.copy()
    upper_xy[:, 1] = (xy[:, 1]+.5)*h/rows-.5
    predicted = waves(upper_xy, frequency) @ coef[6:]
    polynomial = trend(xy)
    return dict(accepted=True, fit_rows=rows, score_start_fraction=.82, cells=int(keep.sum()),
                fit_period_px=info["period_pixels"], before_rms=rms(detrend(sampled, polynomial)),
                predicted_subtraction_rms=rms(detrend(sampled-predicted, polynomial)))


def compare_real():
    image, profile, _ = read_photo(INPUT)
    source = np.asarray(image)
    source_hash = digest(INPUT)
    render_srgb(image, profile).save(OUT / "original_srgb.png", icc_profile=SRGB_BYTES)
    outputs = {"source": source}
    records = {}
    for name, folder in (("previous_full", "existing"), ("matched_cnn", "skip_subtraction"), ("screen", "restored")):
        outputs[name], records[name] = read_export(OUT / folder, source_hash, profile)
    if any(records[k]["weights_sha256"] != records["screen"]["weights_sha256"] for k in records):
        raise ValueError("The photo comparisons use different checkpoints")
    x, y, w, h = PAGE
    rows, cols = slice(y, y+h), slice(x, x+w)
    observed = source[rows, cols].astype(np.float32)/255
    old_crop, old_info = previous_photo(observed)
    filtered, weight, fit_info = remove_page_bands(observed)
    if weight is None or not records["screen"]["screen"]["subtracted"]:
        raise ValueError("The recorded real-photo fit is missing")
    np.testing.assert_allclose(fit_info["frequency_xy"], records["screen"]["screen"]["frequency_xy"], atol=1e-8)
    for name, raster in (("previous_roi", old_crop), ("dsp_only", pixels(filtered))):
        frame = source.copy()
        frame[rows, cols] = raster
        outputs[name] = frame
    # Verify the file returned by the public CLI against an independent stage-by-stage replay.
    bounded, _ = denoise_screen_background(filtered, weight)
    np.testing.assert_array_equal(outputs["screen"][rows, cols], pixels(bounded))
    baseline, _ = denoise_screen_background(observed, weight)
    np.testing.assert_array_equal(outputs["matched_cnn"][rows, cols], pixels(baseline))
    grid = background_grid(observed)
    hold = grid.flat & (grid.fold == 4)
    xy = grid.xy[hold]
    poly = trend(xy)
    periodic = waves(xy, np.array(fit_info["frequency_xy"]))
    design = np.column_stack((poly, periodic))
    outside = np.ones(source.shape[:2], bool)
    outside[rows, cols] = False
    lum = source.astype(np.float32) @ LUMA
    gx, gy = [cv2.Sobel(lum, cv2.CV_32F, dx, dy, scale=.125) for dx, dy in ((1, 0), (0, 1))]
    boxes = np.zeros_like(outside)
    for x1, y1, x2, y2 in TEXT_BOXES:
        boxes[y1:y2, x1:x2] = True
    edges = boxes & (np.hypot(gx, gy) >= 12)
    scene_stats, maps = {}, {}
    for name, frame in outputs.items():
        tiles = cell_means(frame[rows, cols], grid)
        samples = tiles[hold]
        coefs = np.linalg.lstsq(design, samples, rcond=None)[0]
        change = frame.astype(np.int16)-source
        scene_stats[name] = dict(
            holdout_flat_rms_8bit=rms(detrend(samples, poly)),
            holdout_band_rms_8bit=rms(periodic @ coefs[6:]),
            flat_mean_rgb_shift_8bit=(samples-grid.rgb[hold]).mean(axis=0).tolist(),
            text_edge_mae_8bit=float(np.abs(change[edges]).mean()),
            text_edge_exact_fraction=float(np.all(change[edges] == 0, axis=1).mean()),
            outside_max_change_8bit=int(np.abs(change[outside]).max()),
        )
        # One common input mask. Unmeasured cells are blank in the diagnostic map.
        xy_all = grid.xy[grid.flat]
        residual = detrend(tiles[grid.flat], trend(xy_all))
        diagnostic = np.full(grid.flat.shape, np.nan)
        diagnostic[grid.flat] = residual @ LUMA
        maps[name] = diagnostic
    real = dict(source_sha256=source_hash, source_size=list(image.size), region=PAGE,
                text_boxes=TEXT_BOXES, text_edge_pixels=int(edges.sum()), heldout_flat_cells=int(hold.sum()),
                model_sha256=records["screen"]["weights_sha256"],
                previous_full_frequencies=[[p["kx"], p["ky"]] for p in records["previous_full"]["peaks"]],
                previous_roi_frequencies=[[p["kx"], p["ky"]] for p in old_info["peaks"]],
                fit=fit_info, measures=scene_stats, top_to_bottom=predict_lower_strip(observed, grid))
    write_json(OUT / "real_metrics.json", real)
    plot_real(outputs, maps, profile, real)
    print(json.dumps(dict(results=scene_stats, top_to_bottom=real["top_to_bottom"]), indent=2))


def plot_real(outputs, maps, profile, report):
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10})
    fig, axes = plt.subplots(3, 3, figsize=(12.8, 5.9),
                             gridspec_kw={"height_ratios": [1.15, .52, 1.48]}, layout="constrained")
    for j, (key, label) in enumerate((("source", "拍屏原图"), ("previous_full", "原全图算法"), ("screen", "新版页面模式"))):
        top, text_ax, bands = axes[:, j]
        im = render_srgb(Image.fromarray(outputs[key]), profile)
        top.imshow(im.crop((78, 515, 1218, 887)))
        top.set_title(label)
        text_ax.imshow(im.crop((385, 518, 725, 566)), interpolation="nearest")
        bands.imshow(maps[key], cmap="coolwarm", vmin=-8, vmax=8, interpolation="nearest", aspect="auto")
        s = report["measures"][key]
        bands.set_xlabel(f'留出空白块起伏 {s["holdout_flat_rms_8bit"]:.2f} 级')
        for ax in (top, text_ax, bands):
            ax.set(xticks=[], yticks=[])
    axes[0, 0].set_ylabel("正常颜色")
    axes[1, 0].set_ylabel("同位置文字")
    axes[2, 0].set_ylabel("去趋势亮度图")
    fig.suptitle("实拍屏幕上的弱斜纹", fontsize=16)
    fig.supxlabel("底排用于观察微弱条纹。蓝至红统一表示 −8 至 +8 个灰度级，未参与测量的文字和边界留白。", fontsize=10)
    fig.savefig(OUT / "comparison.png", dpi=145, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def control_pages():
    h, w = 384, 512
    y, x = np.mgrid[:h, :w] / np.array([h, w])[:, None, None] - .5
    light = 13*y-8*x-5*np.exp(-((x+.1)**2+(y-.1)**2)/.03)
    base = np.rint(np.array([211, 199, 165])+light[:, :, None]).astype(np.uint8)
    digital = Image.fromarray(base)
    pen = ImageDraw.Draw(digital)
    font = ImageFont.truetype("arial.ttf", 15)
    for j, line in enumerate(("Signal processing / course notes", "Spectrum and sampling",
                              "1.  Inspect the repeated component.", "2.  Measure the text edges.",
                              "Mean, contrast and phase", "Reference page     0123456789")):
        pen.text((25, 26+49*j), line, font=font, fill=(42, 40, 39))
    pen.line((26, 339, 305, 339), fill=(55, 52, 47), width=2)
    with Image.open(CASES / "inputs/handwriting.jpg") as image:
        writing = image.crop((440, 220, 1208, 796)).resize((w, h), Image.Resampling.LANCZOS).convert("RGB")
    return {"digital": np.asarray(digital, np.float32)/255, "handwriting": np.asarray(writing, np.float32)/255}


def control_signals(shape, index):
    h, w = shape[:2]
    y, x = np.mgrid[:h, :w] / np.array([h, w])[:, None, None] - .5
    angle = 2*np.pi*(5.3*x-1.7*y)+.6*index
    triangle_phase = 2*np.pi*(1.4*x+5.7*y+.35*x*y)+.85
    local_phase = 2*np.pi*(4.2*x-3.3*y+5*x*x+2*y*y)
    # The triangle, changing local period and localized envelope are independent of the fitted Fourier basis.
    return dict(no_added_band=np.zeros_like(x), sinusoid=3.3*np.sin(angle),
                triangle=4.6*(2/np.pi)*np.arcsin(np.sin(triangle_phase))*(1+.25*x),
                local_chirp=4.8*np.sin(local_phase)*np.exp(-((x-.18)**2+(y+.1)**2)/.085))


def compare_controls():
    rows = []
    intentional = {}
    for i, (name, clean) in enumerate(control_pages().items()):
        if name == "digital":
            Image.fromarray(pixels(clean)).save(OUT/"display_reference.png", icc_profile=SRGB_BYTES)
        noise = np.random.default_rng(91342+i).normal(0, 1.2/255, size=clean.shape)
        for condition, stripe in control_signals(clean.shape, i).items():
            # Irradiance modulation also affects the ink. Retain the same texture, random noise and encoding.
            obs, stream = encode(clean*(1+stripe[:, :, None]/190)+noise, 85, 2)
            old, _ = previous_photo(obs)
            filtered, weight, info = remove_page_bands(obs)
            if weight is None:
                hybrid, bypass = obs, obs
            else:
                hybrid, _ = denoise_screen_background(filtered, weight)
                bypass, _ = denoise_screen_background(obs, weight)
            variants = dict(input=pixels(obs), previous=old, dsp=pixels(filtered), matched_cnn=pixels(bypass),
                            screen=pixels(hybrid))
            rows.append(dict(page=name, condition=condition, input_sha256=sha256(stream).hexdigest(),
                             accepted=info["accepted"], reason=info["reason"],
                             output_identical_to_input=bool(np.array_equal(variants["screen"], variants["input"])),
                             scores={k: metrics(v.astype(np.float32)/255, clean) for k, v in variants.items()}))
            if name == "digital" and condition == "sinusoid":
                # Exactly the same JPEG can depict intended bands on a slide. Only the target changes.
                printed = np.clip(clean*(1+stripe[:, :, None]/190), 0, 1).astype(np.float32)
                intentional = dict(input_sha256=rows[-1]["input_sha256"],
                                   scores={k:metrics(variants[k].astype(np.float32)/255, printed)
                                           for k in ("input", "screen")})
    write_json(OUT / "reference_controls.json", dict(seed=91342, noise_8bit=1.2, jpeg_quality=85,
                                                      jpeg_subsampling="4:2:0", rows=rows,
                                                      intentional_slide_pattern=intentional))
    for r in rows:
        print(r["page"], r["condition"], r["accepted"], {k: round(v["psnr"], 3) for k, v in r["scores"].items()})


def compare_public(directory):
    """Use the first three named UHDM test pairs and fixed native center crops; never choose by score."""
    manifest = json.loads((ROOT/"data/uhdm_screen_test/sources.json").read_bytes())
    rows = []
    for index in range(3):
        sample = f"{index:04}"
        input_path = directory / (sample + "_moire.jpg")
        target_path = directory / (sample + "_gt.jpg")
        input_hash, target_hash = digest(input_path), digest(target_path)
        if (input_hash != manifest["files"][input_path.name]["sha256"] or
                target_hash != manifest["files"][target_path.name]["sha256"]):
            raise ValueError(f"UHDM pair {sample} differs from the documented source edition")
        observed, profile, input_info = read_photo(input_path)
        target, target_profile, target_info = read_photo(target_path)
        if target.size != observed.size:
            raise ValueError(f"UHDM pair {sample} has mismatched native dimensions")
        w, h = observed.size
        if min(w, h) < 1024:
            raise ValueError(f"UHDM pair {sample} is smaller than the registered crop")
        x, y = (w-1024)//2, (h-1024)//2
        box = (x, y, x+1024, y+1024)
        truth = np.asarray(render_srgb(target.crop(box), target_profile), dtype=np.float32)/255
        page = np.asarray(observed.crop(box), dtype=np.float32)/255
        old, _ = previous_photo(page)
        filtered, weight, info = remove_page_bands(page)
        restored = page if weight is None else denoise_screen_background(filtered, weight)[0]
        images = dict(input=pixels(page), previous=old, dsp=pixels(filtered), screen=pixels(restored))
        scores = {}
        for label, raster in images.items():
            rendered = np.asarray(render_srgb(Image.fromarray(raster), profile), dtype=np.float32)/255
            scores[label] = metrics(rendered, truth)
        rows.append(dict(id=sample, source_size=[w, h], crop=box, input_sha256=input_hash,
                         reference_sha256=target_hash, source_profile=input_info["source_profile"],
                         reference_profile=target_info["source_profile"], accepted=info["accepted"],
                         reason=info["reason"], fit_cells=info.get("fit_cells"), scores=scores,
                         screen_changed_pixels=int(np.any(images["screen"] != images["input"], axis=2).sum())))
        print(sample, info["reason"], {k: round(v["psnr"], 3) for k, v in scores.items()}, flush=True)
    write_json(OUT / "uhdm_paired.json", dict(
        dataset="UHDM, test/test (camera photographs and corresponding digital references)",
        authors_project="https://xinyu-andy.github.io/uhdm-page/",
        archive="https://huggingface.co/datasets/leegwang/uhdm/tree/9b06328be55fbc609c6bb1d60ddc3fdab179c4b2",
        selection="0000, 0001, 0002 in filename order. One unscaled 1024x1024 center crop per pair; "
                  "no scene filtering, crop tuning, color matching or additional registration.",
        implementation_sha256={f: digest(ROOT/f) for f in ("screen_banding.py", "restore_photo.py")},
        rows=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("real", "controls", "public"))
    parser.add_argument("--uhdm-dir", type=Path, default=ROOT / "data/uhdm_screen_test",
                        help="Folder containing the six original test JPEGs for UHDM pairs 0000 to 0002.")
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    if args.stage == "public":
        compare_public(args.uhdm_dir)
    else:
        {"real": compare_real, "controls": compare_controls}[args.stage]()
