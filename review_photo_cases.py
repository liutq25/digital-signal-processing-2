"""Diagnose the two supplied photos. Only injected degradations have a reference."""
import json
import os
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
from skimage.color import deltaE_ciede2000, rgb2lab
import torch

from benchmark_final import matching
from benchmark_refined import digest, metrics
from cubic_spectral import estimate_cubic
from cubic_study import stimuli
from factorial_confirm import compose
from factorial_infer import load_arm
from factorial_train import infer, input_array
from jpeg_restoration import tensor_features
from restoration import estimate_sigma
from restore_photo import read_photo, render_srgb, preserve_tone, SRGB_BYTES
from train_jpeg_course import encode, write_json


OUT = Path(__file__).resolve().parent / "results/photo_cases"
SKY = (880, 300, 1392, 524)
DETAIL = (712, 480, 1000, 672)
SCENE_SEED = 20261124


def rgb8(array):
    return np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8)


def open_rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def color_difference(reference, compared, box):
    # Evaluate corresponding pixels on the same 4-by-4 grid, in display sRGB.
    a = np.asarray(reference.crop(box))[::4, ::4]
    b = np.asarray(compared.crop(box))[::4, ::4]
    difference = deltaE_ciede2000(rgb2lab(a), rgb2lab(b))
    return dict(median_de00=float(np.median(difference)), p90_de00=float(np.percentile(difference, 90)),
                mean_rgb_shift_8bit=(b.astype(float)-a).mean(axis=(0, 1)).tolist(), samples=difference.size)


def pole_edge(image):
    # Dark pole on the left, bright sky on the right. Interpolate crossings by row.
    cut = np.asarray(image.crop((829, 530, 858, 602)), dtype=np.float64)
    luma = cut @ np.array([.2126, .7152, .0722])
    widths = []
    for row in luma:
        dark, bright = np.median(row[1:9]), np.median(row[19:24])
        if bright - dark < 40:
            continue
        crossings = []
        for fraction in (.1, .9):
            level = dark + fraction * (bright - dark)
            segment = row[7:24]
            rising = np.flatnonzero((segment[:-1] < level) & (level <= segment[1:]))
            if rising.size:
                i = rising[0]
                crossings.append(i + (level-segment[i])/(segment[i+1]-segment[i]))
        if len(crossings) == 2 and crossings[1] > crossings[0]:
            widths.append(crossings[1]-crossings[0])
    if not widths:
        raise ValueError("Fixed pole edge could not be measured")
    return dict(median_10_90_px=float(np.median(widths)), valid_rows=len(widths))


def sunset():
    folder = OUT / "sunset"
    original, profile, metadata = read_photo(OUT / "inputs/sunset.jpg")
    reference = render_srgb(original, profile)
    reference.save(folder / "original_srgb.png", icc_profile=SRGB_BYTES)
    archived = open_rgb(folder / "archive_auto/restored.png")
    bypass = open_rgb(folder / "archive_bypass/restored.png")
    archive_record = json.loads((folder / "archive_auto/inference.json").read_text())
    np.testing.assert_array_equal(archived, bypass)
    for label in ("managed", "keep_tone"):
        with Image.open(folder / label / "restored.png") as tagged:
            if tagged.info["icc_profile"] != profile:
                raise ValueError("The original Display P3 profile was not retained")
            expected = render_srgb(tagged, profile)
            np.testing.assert_array_equal(expected, open_rgb(folder / label / "restored_srgb.png"))
            if label == "managed":
                np.testing.assert_array_equal(archived, tagged)
    outputs = dict(reference=reference, untagged_no_cnn=original, archive=archived,
                   managed=open_rgb(folder / "managed/restored_srgb.png"),
                   keep_tone=open_rgb(folder / "keep_tone/restored_srgb.png"))
    data = dict(**metadata, source_sha256=digest(OUT / "inputs/sunset.jpg"),
                cnn=archive_record["model"], weight_sha256=archive_record["weights_sha256"],
                peaks=archive_record["peaks"], selected=archive_record["phase"]["selected"],
                archived_auto_bypass_equal=True, managed_archived_native_pixels_equal=True,
                sky_box=SKY, edge_box=(829, 530, 858, 602), display_grid_stride=4)
    src = np.asarray(original)
    data["fraction_max_rgb_at_most_8"] = float((src.max(axis=2) <= 8).mean())
    data["haar_sigma_8bit"] = 255 * estimate_sigma(src.astype(np.float32)/255)
    data["display"] = {
        key: dict(sky=color_difference(reference, im, SKY),
                  frame=color_difference(reference, im, (0, 0, *im.size)), pole=pole_edge(im))
        for key, im in outputs.items()
    }
    return data, outputs


def paper_observation(name, observed, model, profile, reference=None, truth=None):
    folder = OUT / "paper" / name
    folder.mkdir(exist_ok=True, parents=True)
    front, peaks, choice = estimate_cubic(observed)

    def run_net(image):
        tensor = tensor_features(input_array(image)).contiguous(memory_format=torch.channels_last)
        return infer(model, tensor)

    automatic, bypass = run_net(front), run_net(observed)
    tone = automatic if peaks else preserve_tone(observed, automatic)
    arrays = dict(input=observed, dsp=front, bypass=bypass, automatic=automatic, keep_tone=tone)
    pixels = {key: rgb8(array) for key, array in arrays.items()}
    for key, raster in pixels.items():
        Image.fromarray(raster).save(folder / (key + ".png"), icc_profile=profile)
    data = dict(size=[observed.shape[1], observed.shape[0]], selected=choice["selected"], peaks=len(peaks),
                dsp_removed_rms_8bit=float(255*np.sqrt(np.mean((front-observed)**2, dtype=np.float64))),
                automatic_bypass_equal=bool(np.array_equal(pixels["automatic"], pixels["bypass"])),
                keep_tone_applied=not bool(peaks), cnn_input_sigma_8bit=255*estimate_sigma(front))
    if name == "center":
        luma = {key: raster @ np.array([.2126, .7152, .0722]) for key, raster in pixels.items()}
        _, light = cv2.threshold(np.rint(luma["input"]).astype(np.uint8), 0, 1,
                                 cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        kernel = np.ones((3, 3), np.uint8)
        ink = cv2.erode(1-light, kernel).astype(bool)
        paper = cv2.erode(light, kernel).astype(bool)
        data["ink_pixels"], data["paper_pixels"] = int(ink.sum()), int(paper.sum())
        data["paper_minus_ink_median_luma_8bit"] = {
            key: float(np.median(y[paper])-np.median(y[ink])) for key, y in luma.items()
        }
    if name == "blank":
        data["mean_rgb_change_8bit"] = {
            key: (raster.astype(float)-pixels["input"]).mean(axis=(0, 1)).tolist()
            for key, raster in pixels.items()
        }
    if reference is not None:
        data["scores_to_reference"] = {
            key: metrics(array.astype(np.float32)/255, reference) for key, array in pixels.items()
        }
        data["matching"] = matching(truth, peaks)
    return data


def handwriting():
    image, profile, meta = read_photo(OUT / "inputs/handwriting.jpg")
    w, h = image.size
    left, top = (w-256)//2, (h-256)//2
    center = (left, top, left+256, top+256)
    blank_top = round(.81*h)-128
    blank = (left, blank_top, left+256, blank_top+256)
    overview = image.copy()
    overview.thumbnail((512, 512), Image.Resampling.BOX)
    samples = dict(overview=overview, center=image.crop(center), blank=image.crop(blank))
    model = load_arm("D", 511)
    cases = {}
    for name, sample in samples.items():
        cases[name] = paper_observation(name, np.asarray(sample, dtype=np.float32)/255, model, profile)
    reference = np.asarray(samples["center"], dtype=np.float32)/255
    noise, conditions = stimuli(reference.shape, SCENE_SEED, 0)
    for name, condition in (("noise_only", "none"), ("synthetic_stripes", "CV")):
        stripe, truth = conditions[condition]
        observed, bitstream = encode(compose(reference, noise, stripe, 25, bool(truth)), 75, 2)
        cases[name] = paper_observation(name, observed, model, profile, reference, truth)
        (OUT / "paper" / name / "input.jpg").write_bytes(bitstream)
    return dict(**meta, source_sha256=digest(OUT / "inputs/handwriting.jpg"), center_box=center,
                blank_box=blank, synthetic_scene=SCENE_SEED, draw=0, gaussian_sigma_8bit=25,
                jpeg_quality=75, jpeg_subsampling="4:2:0", observations=cases)


def figures(sun, outputs, page):
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10})
    columns = [("reference", "原图按 ICC 显示"), ("archive", "原程序导出（无颜色配置）"),
               ("managed", "同一输出补回 ICC"), ("keep_tone", "保留色调后导出")]
    fig, axes = plt.subplots(2, 4, figsize=(13.6, 5.35), layout="constrained")
    for col, (key, title) in enumerate(columns):
        frame, crop = axes[:, col]
        display = outputs[key]
        frame.imshow(display)
        frame.set_title(title)
        crop.imshow(display.crop(DETAIL), interpolation="nearest")
        for box, color in ((SKY, "#f4cc56"), (DETAIL, "white")):
            x, y, x2, y2 = box
            frame.add_patch(Rectangle((x, y), x2-x, y2-y, fill=False, edgecolor=color, linewidth=.8))
        for ax in (frame, crop):
            ax.set(xticks=[], yticks=[])
        value = sun["display"][key]["sky"]["median_de00"]
        width = sun["display"][key]["pole"]["median_10_90_px"]
        crop.set_xlabel(f"天空 ΔE00 中位数 {value:.2f}　杆边宽 {width:.2f} px", fontsize=9)
    axes[0, 0].set_ylabel("全图")
    axes[1, 0].set_ylabel("白框局部")
    fig.suptitle("晚霞实拍　同一套 CNN 的色彩与边缘对照", fontsize=15)
    fig.savefig(OUT / "sunset_comparison.png", dpi=135, bbox_inches="tight", pad_inches=.14)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.6), layout="constrained")
    striped = OUT / "paper/synthetic_stripes"
    scores = page["observations"]["synthetic_stripes"]["scores_to_reference"]
    examples = [(OUT/"paper/center/input.png", "加干扰前的原始裁块", None),
                (striped/"input.jpg", "加入合成彩纹、噪声与 JPEG", "input"),
                (striped/"bypass.png", "同一 CNN，跳过条纹扣除", "bypass"),
                (striped/"automatic.png", "自动去条纹 + CNN", "automatic")]
    for ax, (path, title, key) in zip(axes, examples):
        ax.imshow(open_rgb(path), interpolation="nearest")
        ax.set(xticks=[], yticks=[], title=title)
        ax.set_xlabel(f'{scores[key]["psnr"]:.2f} dB    SSIM {scores[key]["ssim"]:.3f}' if key else "原生 256 × 256 像素")
    fig.suptitle("手写纸页　同一裁块上的受控加纹实验", fontsize=15)
    fig.savefig(OUT / "handwriting_comparison.png", dpi=135, bbox_inches="tight", pad_inches=.14)
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(4)
    sun, outputs = sunset()
    page = handwriting()
    write_json(OUT / "measurements.json", dict(sunset=sun, handwriting=page))
    figures(sun, outputs, page)
    print(OUT / "measurements.json")
