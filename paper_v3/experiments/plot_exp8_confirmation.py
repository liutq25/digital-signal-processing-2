"""Plot the preselected restoration example and every paired scene effect."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def plot_mixed_loss(folder, data):
    from paper_v3.experiments import exp9_data
    from paper_v3.experiments.exp9_confirmation import estimate_structured_rank2, old
    rows = data["mixed"]["rows"]
    index = min(range(len(rows)), key=lambda i: rows[i]["scores"]["structured"]["inside"] -
                                              rows[i]["scores"]["cnn"]["inside"])
    row = rows[index]
    spec = old.load_json(folder / "protocol.json")
    source = spec["sources"][index]
    path = exp9_data.DATA / source["path"]
    if source["path"] != row["scene"] or old.digest(path) != source["sha256"]:
        raise ValueError("Wrong mixed-scene example")
    clean = old.exp.center_crop_256(path, 256)
    _,target,obs,mask,_ = next(c for c in exp9_data.cases(clean, spec["draw_index_offset"]+index) if c[0] == "mixed")
    model = old.load_cnn()
    filtered, _, _ = estimate_structured_rank2(obs)
    def restore(frame):
        return old.exp.infer(model, old.exp.tensor_features(old.exp.input_array(frame)))
    cnn, structured = restore(obs), restore(filtered)
    for label, frame in (("cnn", cnn), ("structured", structured)):
        measured = old.score(frame, target, mask)["inside"]
        np.testing.assert_allclose(measured, row["scores"][label]["inside"], atol=0.001, rtol=0)
    fig, axes = plt.subplots(1, 4, figsize=(10.8, 3.15), layout="constrained")
    for ax, label, frame in zip(axes, ("输入", "单用 CNN", "逐分量恢复", "参考图"), (obs, cnn, structured, target)):
        ax.imshow(frame)
        ax.set_title(label, fontsize=11)
        ax.set_axis_off()
    axes[0].contour(mask, levels=[0.5], colors=["#f9b228"], linewidths=[1.0])
    delta = row["scores"]["structured"]["inside"] - row["scores"]["cnn"]["inside"]
    fig.suptitle(f"混合组印花区域损失最大的一张 · {source['path']} · 区域 PSNR 差值 {delta:.2f} dB", fontsize=12)
    fig.savefig(folder / "worst_mixed.png", dpi=165, facecolor="white")
    plt.close(fig)


def main(study):
    folder = Path(__file__).resolve().parents[1] / "results" / study
    data = json.loads((folder / "confirmation.json").read_bytes())["groups"]
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False,
                         "font.size": 10})
    fig = plt.figure(figsize=(10.0, 6.7), layout="constrained")
    images = [("observed", "带局部条纹的输入")]
    if study == "exp9":
        images.append(("cnn", "单用 CNN"))
    images.extend((("restored", "逐分量恢复"), ("target", "配对参考图")))
    method = "structured" if study == "exp9" else "cycles"
    grid = fig.add_gridspec(2, len(images), height_ratios=[1, 1.05])
    for i, (file, label) in enumerate(images):
        ax = fig.add_subplot(grid[0, i])
        with Image.open(folder / f"example/{file}.png") as im:
            ax.imshow(np.asarray(im))
        ax.set_title(label, fontsize=12)
        ax.set_axis_off()
    ax = fig.add_subplot(grid[1, :])
    specs = [("mixed", "full", "cnn", "印花与条纹混合 · 整图"),
             ("local", "inside", "cnn", "局部条纹 · 干扰区"),
             ("rank2_mixed", "inside", "cnn", "彩色双相条纹 · 印花区"),
             ("CF", "full", "previous", "三阶恒幅条纹 · 对比 Exp4"),
             ("CV", "full", "previous", "三阶变幅条纹 · 对比 Exp4")]
    rng = np.random.default_rng(236)
    for i, (group, metric, ref, label) in enumerate(specs):
        item = data[group]
        deltas = [r["scores"][method][metric] - r["scores"][ref][metric] for r in item["rows"]]
        s = item["summary"][f"{metric}_vs_{ref}"]
        color = "#236786" if ref == "cnn" else "#aa532b"
        ax.scatter(deltas, i+rng.uniform(-0.12, 0.12, len(deltas)), s=11, alpha=0.28, color=color, linewidths=0)
        ax.plot(s["ci95"], [i, i], color=color, lw=3)
        ax.scatter(s["mean"], i, marker="D", color=color, s=36, edgecolors="white", linewidths=0.6, zorder=3)
    ax.axvline(0, color="#68747a", lw=1)
    ax.set_yticks(range(len(specs)), [s[-1] for s in specs])
    ax.invert_yaxis()
    ax.set_xlabel("PSNR 差值（dB）")
    ax.set_title("每个圆点是一张照片，菱形和线段表示均值与 95% 置信区间", fontsize=11)
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.text(0.99, 0.01, "前三行对比相同权重的 CNN", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9, color="#54616a")
    fig.savefig(folder / "confirmation.png", dpi=170, facecolor="white")
    plt.close(fig)
    if study == "exp9":
        plot_mixed_loss(folder, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("exp8", "exp9"), default="exp8")
    main(parser.parse_args().study)
