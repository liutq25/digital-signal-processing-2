"""Evaluate screen UI moiré on supplied captures, known UI targets and fixed UHDM crops."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from screen_moire import OPPONENT


ROOT = Path(__file__).resolve().parent
PHOTO_CASES = ROOT / "results/photo_cases"
OUT = PHOTO_CASES / "ui_moire"
# Native rectangles were selected on the original images before inspecting any restoration.
# They are evaluation coordinates only. Inference receives the entire image.
CASES = {
    "sql": dict(source="screen_sql.png", sha256="08c8551bb43e0e4ec562d08175618116be16e66f0d879aaae668d08b78c129b5",
                flat=[(652, 192, 912, 324), (920, 410, 1208, 555),
                      (650, 708, 935, 860), (1410, 740, 1698, 888)],
                text=[(58, 194, 550, 411), (29, 674, 477, 925)],
                color=[(125, 32, 1120, 68), (35, 132, 170, 147), (820, 343, 1340, 352)],
                detail=(410, 175, 1100, 514)),
    "explorer": dict(source="screen_explorer.jpg", sha256="91cd0c22a05797407a77ed6a9d6e689f1ce01cd21967bb2204b1e1748365c345",
                     flat=[(920, 620, 1432, 1036), (1510, 1020, 2022, 1436),
                           (2120, 1250, 2632, 1666), (3200, 1250, 3712, 1666)],
                     text=[(828, 268, 1150, 454), (1340, 265, 2049, 454)],
                     color=[(10, 56, 125, 98), (75, 300, 110, 378), (787, 323, 827, 449)],
                     detail=(960, 200, 2340, 878)),
}
EXPLORER_PANEL = (760, 248, 3336, 1948)


def pixels(image):
    return np.rint(np.clip(image, 0, 1)*255).astype(np.uint8)


def cut(frame, box):
    left, top, right, bottom = box
    return frame[top:bottom, left:right]


def detrend_planes(patch):
    # The centered x and y vectors are orthogonal to each other and to the constant.
    h, w = patch.shape[:2]
    x = np.arange(w, dtype=float)-(w-1)/2
    y = np.arange(h, dtype=float)-(h-1)/2
    residual = patch.astype(float)-np.mean(patch, axis=(0, 1), dtype=float)
    residual -= x[None, :, None] * (x @ residual.mean(axis=0) / (x @ x))
    residual -= y[:, None, None] * (y @ residual.mean(axis=1) / (y @ y))
    return residual


def gradients(rgb):
    y = np.ascontiguousarray(rgb.astype(np.float32) @ OPPONENT[0])
    dx = cv2.Sobel(y, cv2.CV_32F, 1, 0, scale=.125)
    dy = cv2.Sobel(y, cv2.CV_32F, 0, 1, scale=.125)
    return np.hypot(dx, dy)


def measure_capture(observed, output, case):
    squares = np.zeros(3)
    n = 0
    local = []
    for box in case["flat"]:
        patch = cut(output, box).astype(np.float32)
        residual = detrend_planes(cv2.transform(patch, OPPONENT))
        energy = (residual**2).mean(axis=(0, 1))
        local.append(float(np.sqrt(energy[1:].mean())))
        count = patch.shape[0]*patch.shape[1]
        squares += count*energy
        n += count
    before = after = changed = edge_count = 0
    for box in case["text"]:
        src, dst = cut(observed, box), cut(output, box)
        g0, g1 = gradients(src), gradients(dst)
        edges = g0 >= 12
        before += float(g0[edges].sum(dtype=float))
        after += float(g1[edges].sum(dtype=float))
        changed += np.abs(src[edges].astype(int)-dst[edges]).sum()
        edge_count += int(edges.sum())
    shifts = [(cut(output, box).mean(axis=(0, 1))-cut(observed, box).mean(axis=(0, 1))).tolist()
              for box in case["color"]]
    return dict(flat_chroma_rms=float(np.sqrt(squares[1:].mean()/n)), flat_luma_rms=float(np.sqrt(squares[0]/n)),
                flat_chroma_by_box=local, text_edge_gradient_ratio=after/before, edge_pixels=edge_count,
                text_edge_rgb_mae=float(changed/(3*edge_count)), palette_mean_shifts=shifts,
                palette_max_abs_shift=float(np.abs(shifts).max()))


def chroma_blur(rgb):
    """Simple nonselective baseline. Keep luminance and smooth both color differences."""
    from screen_moire import TO_RGB
    planes = cv2.transform(rgb, OPPONENT)
    planes[:, :, 1:] = cv2.GaussianBlur(planes[:, :, 1:], (0, 0), sigmaX=6.)
    return np.clip(cv2.transform(planes, TO_RGB), 0, 1)


def reference_ui(dark):
    bg = (48, 53, 60) if dark else (226, 230, 232)
    ink = (220, 225, 229) if dark else (41, 45, 55)
    side = (65, 72, 78) if dark else (209, 217, 222)
    panel = Image.new("RGB", (576, 480), bg)
    draw = ImageDraw.Draw(panel)
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    body = ImageFont.truetype(str(fonts/"segoeui.ttf"), 14)
    mono = ImageFont.truetype(str(fonts/"consola.ttf"), 13)
    draw.rectangle((0, 0, 575, 36), fill=(35, 108, 158))
    draw.text((14, 7), "Signal lab   /   Capture review", font=body, fill="white")
    draw.rectangle((0, 37, 110, 479), fill=side)
    palette = [(43, 127, 201), (231, 163, 56), (72, 158, 112), (162, 86, 159)]
    for n, label in enumerate(("Overview", "Samples", "Profiles", "Export")):
        y = 58+n*42
        draw.rounded_rectangle((12, y, 26, y+14), radius=3, fill=palette[n])
        draw.text((34, y-3), label, font=body, fill=ink)
        draw.rectangle((137, y+4, 148, y+15), fill=palette[(n+1) % 4])
        draw.text((159, y), f"{n+1:02}  view_{label.lower()}.png", font=mono, fill=ink)
        draw.text((414, y), f"{32+n*9} KB", font=mono, fill=ink)
    draw.line((127, 242, 548, 242), fill=(113, 122, 128), width=1)
    draw.text((135, 255), "R   G   B       0.125    0.250    0.500", font=mono, fill=ink)
    for n, color in enumerate(palette):
        draw.line((129, 317+10*n, 222, 304+10*n, 273, 319+10*n, 337, 298+10*n), fill=color, width=2)
    return np.asarray(panel, np.float32)/255


def synthetic_field(shape, condition):
    h, w = shape
    y, x = np.mgrid[:h, :w]
    if condition == "fine_crossing":
        a = 2*np.pi*(x/10 + y/18 + .000055*x*y)
        b = 2*np.pi*(-x/16 + y/9 + .000028*x*x)
        field = [10*np.sin(a+k) + 6*np.cos(b-k) + 3*np.sin(b) for k in (0., 2.1, 4.2)]
    else:
        radius = np.hypot(x-1.3*w, 1.45*(y+.45*h))
        a = 2*np.pi*(radius/58 + .000022*x*y)
        field = [15*np.cos(a+k) + 3*np.sin(2*a-.7*k) for k in (0., 2.1, 4.2)]
    return np.stack(field, axis=2).astype(np.float32)/255


def conditions(clean, page_index, transfer=True):
    from train_jpeg_course import encode
    yield "lossless_clean", clean, clean, None
    base = clean
    for condition in ("jpeg_only", "fine_crossing", "broad_curved", "transfer_sql", "transfer_explorer"):
        clean = base
        if condition == "jpeg_only":
            field = np.zeros_like(clean)
        elif condition.startswith("transfer_"):
            if not transfer:
                continue
            key = condition.split("_")[1]
            case = CASES[key]
            box = case["flat"][0 if key == "sql" else 1]
            with Image.open(PHOTO_CASES/"inputs"/case["source"]) as source:
                patch = np.asarray(source.crop(box).convert("RGB"))
            field = detrend_planes(patch).astype(np.float32)/255
            h, w = field.shape[:2]
            clean = clean[40:40+h, 8:8+w]
        else:
            field = synthetic_field(clean.shape[:2], condition)
        # Same noise realization for same-size conditions within each page.
        rng = np.random.default_rng(72051+page_index)
        noise = rng.normal(0, 1.2/255, clean.shape).astype(np.float32)
        patterned = (clean+field).clip(0, 1)
        observed, _ = encode(patterned+noise, 90, 2)
        yield condition, clean, observed, patterned if condition == "broad_curved" else None


def stage_images(image):
    from restore_photo import denoise_moire_background
    from screen_moire import suppress_ui_moire
    filtered, support, record = suppress_ui_moire(image)
    if support is None:
        cnn = hybrid = image
    else:
        hybrid, _ = denoise_moire_background(filtered, support)
        cnn, _ = denoise_moire_background(image, support)
    return dict(input=pixels(image), chroma_blur=pixels(chroma_blur(image)), cnn=pixels(cnn),
                dsp=pixels(filtered), screen=pixels(hybrid)), record


def reference_scores(rgb, clean):
    from benchmark_refined import metrics
    reference = pixels(clean)
    scores = metrics(rgb.astype(np.float32)/255, clean)
    if not np.isfinite(scores["psnr"]):
        scores["psnr"] = None  # Infinite PSNR for exactly equal rasters.
    error = np.mean(np.abs(rgb.astype(np.int16)-reference), axis=2)
    palette = np.ptp(reference, axis=2) >= 65
    edges = gradients(reference) >= 12
    scores.update(palette_mae=float(error[palette].mean()) if np.any(palette) else None,
                  edge_mae=float(error[edges].mean()) if np.any(edges) else None)
    return scores


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def protocol():
    from factorial_train import OUT as weights
    return dict(development="SQL capture and light UI controls. Both attachments were visible initially.",
                transfer="Apply the same algorithm to the Explorer capture, two UI backgrounds and UHDM 0000..0002. No tuning on their scores.",
                public_crop=[1408, 568, 2432, 1592], public_ids=["0000", "0001", "0002"],
                algorithm={name: fingerprint(ROOT/name) for name in ("restore_photo.py", "screen_moire.py", "screen_banding.py")},
                weights=fingerprint(weights/"D_511.pt"), cases=CASES,
                flat_statistic="Pooled RMS of R-G and B-G after independent planar detrending per fixed box, in native 8-bit encoded RGB.",
                text_statistic="Sum of output Sobel luma gradient magnitude divided by input sum on input-defined edges >=12.",
                palette_statistic="Largest absolute mean RGB channel shift across three prespecified interface color boxes.")


def check_protocol(create=False):
    from train_jpeg_course import write_json
    path = OUT/"protocol.json"
    current = json.loads(json.dumps(protocol()))
    if create and not path.exists():
        write_json(path, current)
    if json.loads(path.read_bytes()) != current:
        raise ValueError("The inference code, weights or sample coordinates differ from the recorded run.")
    return fingerprint(path)


def score_capture(key, signature):
    from restore_photo import denoise_moire_background, read_photo, render_srgb, restore_screen_page
    from screen_moire import suppress_ui_moire
    from train_jpeg_course import write_json
    c = CASES[key]
    path = PHOTO_CASES/"inputs"/c["source"]
    folder = OUT/key
    if fingerprint(path) != c["sha256"]:
        raise ValueError("Input capture differs from the documented sample.")
    photo, profile, source = read_photo(path, allow_png=True)
    a = np.array(photo)
    image = a.astype(np.float32)/255
    scores = dict(input=measure_capture(a, a, c))
    old, previous = restore_screen_page(image, (0, 0, photo.width, photo.height))
    scores["previous_page"] = measure_capture(a, pixels(old), c)
    del old
    scores["chroma_blur"] = measure_capture(a, pixels(chroma_blur(image)), c)
    filtered, support, record = suppress_ui_moire(image)
    scores["dsp"] = measure_capture(a, pixels(filtered), c)
    cnn = image if support is None else denoise_moire_background(image, support)[0]
    scores["cnn"] = measure_capture(a, pixels(cnn), c)
    del cnn
    replay = filtered if support is None else denoise_moire_background(filtered, support)[0]
    del filtered, support
    cli = json.loads((folder/"inference.json").read_bytes())
    if cli["source_sha256"] != c["sha256"] or cli["screen_moire"]["octaves"] != record["octaves"]:
        raise ValueError("CLI output does not match the capture or replay.")
    if cli["screen_moire"]["accepted"] and cli["weights_sha256"] != protocol()["weights"]:
        raise ValueError("Unexpected CNN weights.")
    with Image.open(folder/"restored.png") as im:
        native = np.array(im)
        np.testing.assert_array_equal(native, pixels(replay))
        if source["embedded_icc_sha256"] and im.info["icc_profile"] != profile:
            raise ValueError("Output lost its embedded source profile.")
        with Image.open(folder/"restored_srgb.png") as portable:
            np.testing.assert_array_equal(portable, render_srgb(im, profile))
    scores["screen"] = measure_capture(a, native, c)
    write_json(folder/"scores.json", dict(protocol_sha256=signature, source=source,
               input_sha256=c["sha256"], previous_page=previous["screen"], scores=scores))
    for label, m in scores.items():
        print(key, label, *(round(m[k], 4) for k in ("flat_chroma_rms", "flat_luma_rms", "text_edge_gradient_ratio", "palette_max_abs_shift")), flush=True)


def score_controls(signature):
    from train_jpeg_course import write_json
    rows, ambiguity = [], []
    for index, page in enumerate(("light", "dark")):
        for condition, clean, observed, patterned in conditions(reference_ui(bool(index)), index):
            images, record = stage_images(observed)
            scores = {k: reference_scores(v, clean) for k, v in images.items()}
            input_hash = sha256(images["input"].tobytes()).hexdigest()
            changes = np.any(images["screen"] != images["input"], axis=2)
            rows.append(dict(page=page, condition=condition, input_raster_sha256=input_hash, accepted=record["accepted"],
                             changed_pixels=int(changes.sum()), number_pixels=changes.size, scores=scores))
            if patterned is not None:
                ambiguity.append(dict(page=page, input_raster_sha256=input_hash, scores={
                    k:reference_scores(images[k], patterned) for k in ("input", "screen")}))
            print(page, condition, scores["input"]["psnr"], scores["screen"]["psnr"], int(changes.sum()), flush=True)
    write_json(OUT/"controls.json", dict(protocol_sha256=signature, noise_seed=72051, noise_sigma_8bit=1.2,
               jpeg_quality=90, jpeg_subsampling="4:2:0", rows=rows, intentional_background=ambiguity))


def score_public(signature):
    from restore_photo import read_photo, render_srgb
    from train_jpeg_course import write_json
    directory = ROOT/"data/uhdm_screen_test"
    manifest = json.loads((directory/"sources.json").read_bytes())
    prev = json.loads((PHOTO_CASES/"screen/uhdm_paired.json").read_bytes())
    rows = []
    for item in prev["rows"]:
        data = []
        for suffix in ("moire", "gt"):
            path = directory/(item["id"]+"_"+suffix+".jpg")
            expected = manifest["files"][path.name]["sha256"]
            if fingerprint(path) != expected or expected != item["input_sha256" if suffix == "moire" else "reference_sha256"]:
                raise ValueError("UHDM file differs from its pinned source.")
            im, profile, _ = read_photo(path)
            if item["crop"] != protocol()["public_crop"] or list(im.size) != item["source_size"]:
                raise ValueError("Published ROI or image dimensions differ.")
            if suffix == "moire":
                input_profile = profile
            data.append(np.asarray(im.crop(tuple(item["crop"])), np.float32)/255 if suffix == "moire"
                        else np.asarray(render_srgb(im.crop(tuple(item["crop"])), profile), np.float32)/255)
        image, clean = data
        variants, record = stage_images(image)
        scores = {k:reference_scores(np.asarray(render_srgb(Image.fromarray(v), input_profile)), clean) for k, v in variants.items()}
        if abs(scores["input"]["psnr"]-item["scores"]["input"]["psnr"]) > .001:
            raise ValueError("Published reference baseline differs.")
        scores["previous_page"] = item["scores"]["screen"]
        scores["previous_global"] = item["scores"]["previous"]
        rows.append(dict(id=item["id"], crop=item["crop"], source_sha256=item["input_sha256"],
                         reference_sha256=item["reference_sha256"], scores=scores, record=record))
        print("UHDM", item["id"], scores["input"]["psnr"], scores["screen"]["psnr"], flush=True)
    if [row["id"] for row in rows] != protocol()["public_ids"]:
        raise ValueError("Unexpected public sample selection.")
    write_json(OUT/"public.json", dict(protocol_sha256=signature, dataset="UHDM", authors=manifest["source"],
               mirror_revision=manifest["mirror_revision"], rows=rows))


def score_panel(signature):
    from restore_photo import read_photo, render_srgb, restore_screen_moire
    from restore_ui_panel import refine_panel
    from train_jpeg_course import write_json
    folder = OUT/"explorer"
    c = CASES["explorer"]
    source, profile, _ = read_photo(PHOTO_CASES/"inputs"/c["source"])
    raw = np.asarray(source)
    with Image.open(folder/"restored.png") as im:
        base = np.array(im)
    result, record = refine_panel(raw, base, EXPLORER_PANEL)
    with Image.open(folder/"panel/restored.png") as im:
        np.testing.assert_array_equal(im, result)
        assert im.info["icc_profile"] == profile
        with Image.open(folder/"panel/restored_srgb.png") as portable:
            np.testing.assert_array_equal(portable, render_srgb(im, profile))
    x, y, w, h = EXPLORER_PANEL
    outside = np.ones(base.shape[:2], bool)
    outside[y:y+h, x:x+w] = False
    np.testing.assert_array_equal(base[outside], result[outside])
    difference = result.astype(np.int16)-base
    drift = float(np.abs(difference.astype(np.float32) @ OPPONENT[0]).max())
    if drift > .5001:
        raise AssertionError("Panel refinement changed encoded luminance beyond rounding error.")
    real = measure_capture(raw, result, c)
    del raw, base, result, outside, difference
    print("Explorer + panel", real, flush=True)
    controls = json.loads((OUT/"controls.json").read_bytes())
    before = {(r["page"], r["condition"]):r for r in controls["rows"]}
    rows = []
    for index, theme in enumerate(("light", "dark")):
        for condition, clean, observed, patterned in conditions(reference_ui(bool(index)), index):
            height, width = clean.shape[:2]
            # The same document pane in reference coordinates; transfer crops start at (8, 40).
            left, top = (106, 0) if condition.startswith("transfer_") else (114, 40)
            region = (left, top, width-left-8, height-top-8)
            raw = pixels(observed)
            previous = before[theme, condition]
            if sha256(raw.tobytes()).hexdigest() != previous["input_raster_sha256"]:
                raise ValueError("Panel and automatic controls must use the same input.")
            base = pixels(restore_screen_moire(observed)[0])
            output, decision = refine_panel(raw, base, region)
            scores = reference_scores(output, clean)
            row = dict(page=theme, condition=condition, region=region, accepted=decision["accepted"],
                       input_raster_sha256=previous["input_raster_sha256"], scores=scores,
                       changed_from_auto=int(np.any(output != base, axis=2).sum()),
                       roi={k:reference_scores(arr[top:top+region[3], left:left+region[2]],
                                               clean[top:top+region[3], left:left+region[2]])
                            for k, arr in (("input", raw), ("auto", base), ("panel", output))})
            if patterned is not None:
                row["intentional_pattern"] = reference_scores(output, patterned)
            rows.append(row)
            print(theme, condition, scores["psnr"], row["changed_from_auto"], flush=True)
    write_json(OUT/"panel.json", dict(base_protocol_sha256=signature, panel_code_sha256=fingerprint(ROOT/"restore_ui_panel.py"),
               design="Exploratory after observing remaining broad color on Explorer. No independent paired capture of this pane.",
               explorer=dict(record=record, scores=real, outside_changed_pixels=0, max_encoded_luma_change=drift), controls=rows))


def comparison_figures(signature):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from restore_photo import SRGB_BYTES, read_photo, render_srgb
    plt.rcParams.update({"font.family":"Microsoft YaHei", "axes.unicode_minus":False, "font.size":11})
    overview = {"sql": (32, 173, 1488, 589), "explorer": (605, 170, 3013, 858)}
    strokes = {"sql": (28, 310, 508, 430), "explorer": (777, 273, 1257, 393)}
    panels = {}
    for key, case in CASES.items():
        folder = OUT/key
        report = json.loads((folder/"scores.json").read_bytes())
        if report["protocol_sha256"] != signature:
            raise ValueError("Figures require the same evaluation as the scores.")
        image, profile, _ = read_photo(PHOTO_CASES/"inputs"/case["source"], allow_png=True)
        observed = render_srgb(image, profile)
        if key == "explorer":
            observed.save(folder/"input_srgb.png", icc_profile=SRGB_BYTES)
        with Image.open(folder/"restored_srgb.png") as restored:
            for label, boxes in (("comparison", overview), ("text_detail", strokes)):
                panels[key, label] = [im.crop(boxes[key]) for im in (observed, restored)]
    for name, note in (("comparison", "两张拍屏照片各取同一位置，使用正常颜色和相同缩放。"),
                       ("text_detail", "两张照片各取 480 × 120 个原始像素，保留细笔画、高亮行和文件图标。")):
        fig, axes = plt.subplots(2, 2, figsize=(13, 4.65 if name == "comparison" else 3.95),
                                 gridspec_kw={"wspace":.025, "hspace":.10})
        for row, (key, title) in enumerate((("sql", "SQL 编辑器"), ("explorer", "文件资源管理器"))):
            for col, im in enumerate(panels[key, name]):
                ax = axes[row, col]
                ax.imshow(im, interpolation="nearest" if name == "text_detail" else "hanning")
                ax.set(xticks=[], yticks=[])
                for spine in ax.spines.values():
                    spine.set_edgecolor("#6c7377")
                if row == 0:
                    ax.set_title(("拍屏原图", "局部频谱 + CNN")[col], fontsize=13, pad=5)
            axes[row, 0].set_ylabel(title, fontsize=10)
        fig.subplots_adjust(left=.041, right=.99, top=.91, bottom=.075)
        fig.text(.52, .018, note, ha="center", fontsize=10)
        fig.savefig(OUT/(name+".png"), dpi=145, bbox_inches="tight", pad_inches=.09)
        plt.close(fig)
    panel_report = OUT/"panel.json"
    if not panel_report.exists():
        return
    if json.loads(panel_report.read_bytes())["base_protocol_sha256"] != signature:
        raise ValueError("The panel study and automatic case used different protocols.")
    crops = [(760, 250, 3656, 1538), (780, 273, 1258, 463)]
    names = ("input_srgb.png", "restored_srgb.png", "panel/restored_srgb.png")
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 4.1), gridspec_kw={"wspace":.025, "hspace":.08})
    for col, (name, label) in enumerate(zip(names, ("拍屏原图", "自动处理", "自动处理 + 框选单色面板"))):
        with Image.open(OUT/"explorer"/name) as im:
            for row, box in enumerate(crops):
                ax = axes[row, col]
                ax.imshow(im.crop(box), interpolation="hanning" if row == 0 else "nearest")
                ax.set(xticks=[], yticks=[])
                for spine in ax.spines.values():
                    spine.set_edgecolor("#6c7377")
        axes[0, col].set_title(label, fontsize=12)
    axes[0, 0].set_ylabel("文件列表")
    axes[1, 0].set_ylabel("图标与文件名")
    fig.subplots_adjust(left=.04, right=.99, top=.91, bottom=.08)
    fig.text(.52, .012, "同一张照片，同一位置。右列使用文件列表底色应当均匀这一先验。", ha="center", fontsize=10)
    fig.savefig(OUT/"panel_comparison.png", dpi=145, bbox_inches="tight", pad_inches=.09)
    plt.close(fig)


if __name__ == "__main__":
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "sql", "explorer", "controls", "public", "panel", "figures"))
    args = parser.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    signature = check_protocol(create=args.stage == "lock")
    if args.stage in CASES:
        score_capture(args.stage, signature)
    elif args.stage == "controls":
        score_controls(signature)
    elif args.stage == "public":
        score_public(signature)
    elif args.stage == "panel":
        score_panel(signature)
    elif args.stage == "figures":
        comparison_figures(signature)
    else:
        print("Locked evaluation", signature)
