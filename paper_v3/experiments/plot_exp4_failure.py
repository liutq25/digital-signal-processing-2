"""Render the largest previously observed Exp3 loss beside the new blind output."""
import json

from PIL import Image, ImageDraw, ImageFont
import numpy as np

from paper_v3.experiments import exp1_positive_cone_ablation as exp
from paper_v3.experiments.exp4_regional_amplitude import score, synthetic_cases


def main():
    folder = exp.V3_ROOT / "results"
    study = json.loads((folder / "exp4_regional_amplitude.json").read_bytes())
    rows = study["groups"]["replay/embedded_smooth"]["rows"]
    row = min(rows, key=lambda r: r["modes"]["global"]["psnr"]["full"] - r["cnn"]["full"])
    case = next(c for c in synthetic_cases(exp.load_v2_scenes(), "replay", 59407, 59410)
                if c.group == "embedded_smooth" and c.scene == row["scene"])
    model = exp.load_arm("D", 511)
    panels = [("干净参考", case.clean, None)]
    for label, mode in (("仅用 CNN", "cnn"), ("整图统一相减 + CNN", "global"),
                        ("分区相减与支持判定 + CNN", "supported_regional")):
        frame = case.observed
        if mode != "cnn":
            frame, _, _ = exp.estimate_gpu_varpro(
                frame, gate_cfg=exp.GateConfig(mode="local_rank2_or_opponent"), amplitude_mode=mode
            )
        restored = exp.infer(model, exp.tensor_features(exp.input_array(frame)))
        value = score(restored, case.clean, None)["full"]
        expected = row["cnn"] if mode == "cnn" else row["modes"][mode]["psnr"]
        np.testing.assert_allclose(value, expected["full"], rtol=0, atol=0.001)
        panels.append((label, restored, value))

    image = Image.new("RGB", (1116, 520), "#ffffff")
    draw = ImageDraw.Draw(image)
    title, label, note = (ImageFont.truetype("msyh.ttc", size) for size in (24, 17, 14))
    draw.text((22, 10), "原生双色纹理误删", font=title, fill="#111820")
    draw.text((22, 48), f"{case.scene}   ·   全图 PSNR   ·   下方为方框内的同一处纹理边界",
              font=note, fill="#415365")
    y, x, size = case.roi
    right = min(256, x + size + 32)
    top = y + size // 2 - 24
    box = (right - 96, top, right, top + 48)
    for i, (name, pixels, value) in enumerate(panels):
        left = 22 + i * 272
        draw.text((left, 80), name, font=label, fill="#111820")
        frame = Image.fromarray(np.rint(pixels.clip(0, 1) * 255).astype(np.uint8))
        image.paste(frame, (left, 110))
        draw.rectangle((left + box[0], 110 + box[1], left + box[2] - 1, 110 + box[3] - 1),
                       outline="#ffe175", width=2)
        image.paste(frame.crop(box).resize((256, 128), Image.Resampling.NEAREST), (left, 374))
        if value is not None:
            draw.text((left + 256, 58), f"{value:.2f} dB", font=note, fill="#285575", anchor="rt")
    path = exp.V3_ROOT / "figures/exp4_texture_boundary.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


if __name__ == "__main__":
    main()
