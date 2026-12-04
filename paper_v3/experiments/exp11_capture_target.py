"""Generate matched 1080p display sources with a known, quantized intentional print."""
from hashlib import sha256

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fetch_paired_moire import digest, pin
from paper_v3.experiments.exp11_sources import OUT


FOLDER = OUT/"capture_target"
FONT = ImageFont.truetype("msyh.ttc", 26)
TITLE = ImageFont.truetype("msyhbd.ttc", 39)
ORIGINS = ((350, 190), (810, 190), (1270, 190), (350, 595), (810, 595), (1270, 595))
BASES = ((140, 140, 140), (167, 145, 119), (121, 148, 153), (153, 146, 130), (118, 145, 162), (148, 128, 151))
PATCH = 288


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    paper = Image.new("RGB", (1920, 1080), (229, 232, 229))
    draw = ImageDraw.Draw(paper)
    draw.text((350, 47), "单帧拍屏纹理保真标靶", fill=(27, 44, 47), font=TITLE)
    patterns = (
        ("灰度 · 水平变化", 16, 0, (16, 16, 16), (0, 0, 0), "full"),
        ("红绿反相 · 斜向", 24, 45, (20, 20, 0), (0, 0.5, 0), "full"),
        ("三色错相 · 垂直变化", 12, 90, (16, 16, 16), (0, 1/3, 2/3), "full"),
        ("局部灰度 · 圆内", 8, 30, (14, 14, 14), (0, 0, 0), "circle"),
        ("局部三色 · 圆内", 20, -30, (18, 18, 18), (0, 1/3, 2/3), "circle"),
        ("空白对照", 16, 0, (0, 0, 0), (0, 0, 0), "control"),
    )
    for (x, y), (label, *_) in zip(ORIGINS, patterns):
        draw.text((x, y-46), label, fill=(36, 52, 53), font=FONT)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    markers = {}
    for number, (x, y) in enumerate(((64, 64), (1748, 64), (1748, 908), (64, 908))):
        draw.rectangle((x-22, y-22, x+129, y+129), fill="white")
        marker = cv2.aruco.generateImageMarker(dictionary, number, 108)
        paper.paste(Image.fromarray(marker).convert("RGB"), (x, y))
        markers[number] = [x, y, x+108, y+108]
    blank = np.array(paper)
    printed = blank.copy()
    mask = np.zeros((1080, 1920), np.uint8)
    yy, xx = np.mgrid[:PATCH, :PATCH].astype(np.float64)
    details = []
    for (x, y), base, (label, period, deg, amplitude, offsets, shape) in zip(ORIGINS, BASES, patterns):
        region = np.s_[y:y+PATCH, x:x+PATCH]
        ramp = (6*(xx+0.5)/PATCH + 4*(yy+0.5)/PATCH - 5)[..., None]
        background = np.asarray(base) + ramp
        blank[region] = np.rint(background).astype(np.uint8)
        phase = ((xx+0.5)*np.cos(np.deg2rad(deg)) + (yy+0.5)*np.sin(np.deg2rad(deg)))/period
        signal = np.asarray(amplitude)*np.cos(2*np.pi*(phase[..., None]+np.asarray(offsets)))
        support = np.ones((PATCH, PATCH), bool)
        if shape == "circle":
            support = (xx+0.5-PATCH/2)**2 + (yy+0.5-PATCH/2)**2 <= (PATCH/3)**2
        elif shape == "control":
            support[:] = False
        printed[region] = np.rint(background + signal*support[..., None]).astype(np.uint8)
        mask[region] = 255*support
        details.append(dict(label=label, box_xyxy=[x, y, x+PATCH, y+PATCH], support=shape,
                            period_px=period, wavevector_degrees=deg, phase_offset_cycles=list(offsets),
                            peak_amplitude_rgb8=list(amplitude), printed_pixels=int(support.sum())))
    if not np.array_equal(printed[mask == 0], blank[mask == 0]):
        raise ValueError("The paired source images differ outside the intentional print")
    detector = cv2.aruco.ArucoDetector(dictionary)
    for filename, image in (("with_print.png", printed), ("without_print.png", blank), ("print_mask.png", mask)):
        destination = FOLDER/filename
        if destination.exists():
            with Image.open(destination) as old:
                if not np.array_equal(np.asarray(old), image):
                    raise ValueError(f"Changed capture chart {filename}")
        else:
            Image.fromarray(image).save(destination)
        if image.ndim == 3:
            corners, ids, _ = detector.detectMarkers(image)
            if ids is None or set(ids.ravel()) != set(markers):
                raise ValueError(f"Missing chart fiducials in {filename}")
            for number, square in zip(ids.ravel(), corners):
                x0, y0, x1, y1 = markers[int(number)]
                target = np.array([[x0,y0],[x1-1,y0],[x1-1,y1-1],[x0,y1-1]])
                if abs(square[0]-target).max() > 1:
                    raise ValueError("Unexpected fiducial registration coordinates")
    files = {name: digest(FOLDER/name) for name in ("with_print.png", "without_print.png", "print_mask.png")}
    delta = printed.astype("int16")-blank.astype("int16")
    pin(FOLDER/"target.json", dict(size=[1920,1080], unit="nonlinear RGB8 code values, assumed sRGB",
        fiducial_dictionary="OpenCV DICT_4X4_50", marker_boxes_xyxy={str(k):v for k,v in markers.items()},
        patch_size=PATCH, panels=details, files=files, delta_int16_le_sha256=sha256(delta.astype("<i2").tobytes()).hexdigest(),
        acquisition="Display the two 1920x1080 PNGs at 1:1 screen pixels in turn, keep the phone fixed, lock "
                    "focus/exposure/white balance. Photograph both with the same settings and record camera, "
                    "display, distance and pose. Four corner IDs permit alignment; verify local residuals on "
                    "the screen plane before evaluating. The mask marks intentional support, including zero crossings."))
    print("Matched chart pair, exact print mask, and four tested fiducials:", FOLDER, flush=True)


if __name__ == "__main__":
    main()
