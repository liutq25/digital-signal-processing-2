"""Plot individual paired capture differences and their prespecified device-group intervals."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paper_v3.experiments.exp10_dcid_data import OUT


def main():
    dcid = json.loads((OUT/"confirmation.json").read_bytes())
    vd = json.loads((OUT/"vdmoire_confirmation.json").read_bytes())
    groups = [
        (dcid, "iphone_1", "iPhone 14 Pro · 1"), (dcid, "iphone_2", "iPhone 14 Pro · 2"),
        (dcid, "p40_1", "Huawei P40 · 1"), (dcid, "p40_2", "Huawei P40 · 2"),
        (dcid, "xiaomi_1", "Xiaomi 14 · 1"), (dcid, "xiaomi_2", "Xiaomi 14 · 2"),
        (vd, "iphone", "iPhone XR + MacBook Pro"), (vd, "tcl", "TCL 20 Pro + Huipu v270"),
    ]
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.25), sharey=True)
    for ax, (base, title) in zip(axes, (("cnn", "相对同一 CNN"), ("input", "相对原始拍摄图"))):
        ax.axvline(0, color="#515c63", lw=0.85, linestyle="--")
        ax.axhline(5.5, color="#dbdfe2", lw=0.9)
        for y, (report, group, _) in enumerate(groups):
            rows = [r for r in report["rows"] if r["group"] == group]
            deltas = [np.mean([v["scores"]["exp9"]["psnr"] - v["scores"][base]["psnr"] for v in r["views"]])
                      for r in rows]
            jitter = np.random.default_rng(172+y).uniform(-0.17, 0.17, len(deltas))
            ax.scatter(deltas, y+jitter, color="#9daab1", s=14, alpha=0.6, linewidths=0, zorder=2)
            point = report["groups"][group]["psnr"]["differences"]["exp9_vs_"+base]
            low, high = point["ci95"]
            ax.plot([low, high], [y, y], color="#006b71", linewidth=2.2, zorder=3)
            ax.scatter(point["mean"], y, color="#006b71", edgecolor="white", linewidths=0.6,
                       marker="D", s=40, zorder=4)
        ax.set_title(title, fontsize=12, pad=9)
        ax.set_xlabel("PSNR 差值（dB）")
        ax.grid(axis="x", color="#edf0f1", zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#9daab1")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(groups)), [label for _, _, label in groups])
    axes[0].invert_yaxis()
    fig.suptitle("同一个周期滤波器在不同拍摄设备上的收益", x=0.04, ha="left", fontsize=15, weight="bold")
    fig.subplots_adjust(left=0.225, right=0.98, top=0.83, bottom=0.22, wspace=0.17)
    fig.text(0.04, 0.085, "灰点为单张拍摄的两个裁剪平均值。菱形为组均值，横线为配对重采样的 95% 区间。", color="#40484d")
    fig.text(0.04, 0.038, "上六行为 DCID 的原始分组，屏幕编号与商业型号的对应关系未公开核实。下两行使用相同的 24 个视频片段。", color="#40484d")
    fig.savefig(OUT/"device_results.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
