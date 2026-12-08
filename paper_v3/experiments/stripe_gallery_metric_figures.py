"""Make publication-ready figures from the archived stripe-gallery scores."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

from paper_v3.experiments.stripe_gallery_metrics import GROUPS, REPORT, deltas, grouped
from paper_v3.experiments.stripe_gallery_render import read


INK, MUTED, PAPER = "#172b3a", "#475d68", "#f4f7f7"
TEAL, BLUE, RUST, GRID = "#137674", "#285286", "#b65a35", "#dae4e7"
QUALITY = (
    ("psnr", "PSNR 增益", "dB", 1, 2),
    ("ssim", "SSIM 增益", None, 1, 4),
    ("ciede2000", "色差 ΔE00 降幅", None, 1, 2),
    ("grad_l1", "梯度误差降幅", "× 0.001", 1000, 1),
)


def configure(font):
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(font)).get_name(),
                         "axes.unicode_minus": False, "font.size": 11, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                         "figure.facecolor": PAPER, "axes.facecolor": PAPER,
                         "savefig.facecolor": PAPER})


def headline(fig, title, subtitle, footnote):
    fig.text(.029, .975, title, va="top", fontsize=25, fontweight="bold")
    fig.text(.03, .914, subtitle, va="top", fontsize=11, color=MUTED)
    fig.text(.03, .028, footnote, fontsize=10, color=MUTED)


def axes_style(ax, title, unit):
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=11, color=INK)
    if unit:
        ax.set_xlabel(unit, fontsize=10)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=GRID, linewidth=.8)
    ax.tick_params(length=0, pad=5)
    ax.spines[["left", "right", "top", "bottom"]].set_visible(False)


def plot_quality(path, rows, summary, baseline):
    all_groups = grouped(rows)
    if baseline == "input":
        keys = ("synthetic_all", "regular", "flicker", "moire", "gaussian_iid", "gaussian_correlated",
                "real_all", "real", "rifle")
        title = "处理前后，画质变化有多大"
        subtitle = "四项指标统一用正数表示改善。小点是逐图变化，菱形是组均值。"
        footnote = "仿真 40 个观测复用 10 张底图。实拍 80 对含 79 对逐像素回退。浅色行是各自数据来源的总体。"
        figsize, top = (13.4, 8.8), .834
    else:
        keys = ("regular", "moire", "gaussian_iid", "gaussian_correlated")
        title = "周期滤波相对纯 CNN 的额外收益"
        subtitle = "同一输入、同一权重。四项指标统一用正数表示项目输出比纯 CNN 更好。"
        footnote = "小点是逐图变化，菱形是组均值。此图涵盖有纯 CNN 对照的 30 个仿真观测。"
        figsize, top = (13.4, 7.3), .812
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.subplots_adjust(left=.142, right=.91, top=top, bottom=.112, wspace=.66, hspace=.49)
    headline(fig, title, subtitle, footnote)
    for ax, (metric, label, unit, factor, precision) in zip(axes.flat, QUALITY, strict=True):
        axes_style(ax, label, unit)
        ax.axvline(0, color="#6f8792", linewidth=1)
        labels = []
        for i, key in enumerate(keys):
            values = deltas(all_groups[key], metric, baseline) * factor
            total = key.endswith("_all")
            color = BLUE if key.startswith("real") or key == "rifle" else TEAL
            if total:
                ax.axhspan(i - .49, i + .49, color="#e6eff0", linewidth=0, zorder=0)
            jitter = np.linspace(-.19, .19, len(values))
            ax.scatter(values, i + jitter, s=18, alpha=.47, color=color, lw=0, zorder=2)
            mean = summary[key][f"vs_{baseline}"][metric]["mean"] * factor
            ax.scatter(mean, i, s=48, marker="D", color=color, ec=PAPER, lw=.8, zorder=4, clip_on=False)
            zero = f"{0:.{precision}f}"
            mean_label = f"{mean:+.{precision}f}" if abs(mean) >= .5 * (10**-precision) else (f"≈{zero}" if mean else zero)
            ax.text(1.025, i, mean_label,
                    transform=ax.get_yaxis_transform(), va="center", color=color, fontweight="bold",
                    fontsize=9, clip_on=False)
            labels.append(f"{GROUPS[key]}  {len(values)}")
        ax.text(1.025, 1.025, "均值", transform=ax.transAxes, fontsize=9, color=MUTED, va="bottom")
        ax.set_yticks(range(len(keys)), labels=labels, fontsize=10)
        ax.set_ylim(len(keys) - .48, -.52)
        ax.margins(x=.12)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def plot_stripe(path, rows, summary):
    options = (
        ("regular", "main", "等距彩条"),
        ("flicker", "flicker", "卷帘频闪"),
        ("moire", "main", "类莫尔纹 · 主分量"),
        ("moire", "secondary", "类莫尔纹 · 次分量"),
    )
    groups = grouped(rows)
    fig, ax = plt.subplots(figsize=(11.9, 5.7))
    fig.subplots_adjust(left=.17, right=.887, top=.78, bottom=.23)
    fig.text(.03, .965, "加进去的条纹，恢复后还剩多少", fontsize=24, va="top", fontweight="bold")
    fig.text(.03, .880, "相对各自处理前的条纹幅度。100% 表示原样保留，越低表示压制越充分。",
             color=MUTED, fontsize=11, va="top")
    fig.text(.03, .035, "每行 10 组。使用已知仿真条纹的频率及方向，统计目标纹路的拟合幅度。",
             color=MUTED, fontsize=10)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=GRID, linewidth=.8)
    ax.spines[:].set_visible(False)
    ax.axvline(100, color="#6f8792", linewidth=1.15, ls="--")
    ax.tick_params(length=0, pad=5)
    for i, (key, component, _) in enumerate(options):
        for variant, color, offset in (("output", TEAL, -.15), ("cnn", RUST, .15)):
            stats = summary[key]["stripe_residual_pct"][component].get(variant)
            if stats is None:
                continue
            values = [r["stripe"][component][variant]["pct_of_input"] for r in groups[key]]
            ax.scatter(values, i + offset + np.linspace(-.055, .055, len(values)),
                       s=22, lw=0, alpha=.51, color=color)
            ax.scatter(stats["mean"], i + offset, s=63, lw=.8, ec=PAPER,
                       marker="D", color=color, zorder=3)
            ax.text(1.021, i + offset, f'{stats["mean"]:.1f}%', color=color, fontsize=10,
                    transform=ax.get_yaxis_transform(), va="center", fontweight="bold")
    ax.text(1.021, 1.02, "均值", transform=ax.transAxes, color=MUTED, fontsize=9)
    ax.set_yticks(range(len(options)), labels=[x[2] for x in options])
    ax.set_ylim(len(options) - .5, -.5)
    ax.set_xlim(left=0)
    ax.set_xlabel("目标条纹残留幅度（处理前 = 100%）")
    for label, color in (("项目输出", TEAL), ("纯 CNN", RUST)):
        ax.scatter([], [], s=49, marker="D", color=color, label=label)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.50, -.19), ncol=2, fontsize=10)
    fig.savefig(path, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/msyh.ttc"),
                        help="Font file with Simplified Chinese glyphs")
    args = parser.parse_args()
    configure(args.font)
    report = args.report_dir
    rows = read(report / "per_case.json")["rows"]
    summary = read(report / "summary.json")["groups"]
    plot_quality(report / "quality_changes.png", rows, summary, "input")
    plot_quality(report / "cnn_ablation.png", rows, summary, "cnn")
    plot_stripe(report / "stripe_residual.png", rows, summary)
