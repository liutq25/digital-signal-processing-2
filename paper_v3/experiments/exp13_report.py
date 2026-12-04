"""Validate and visualize every fixed simple-control comparison."""
from collections import Counter
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paper_v3.experiments import exp13_simple_controls as controls
from paper_v3.experiments.exp12_validate import check_finite, require
from fetch_paired_moire import digest, write_json


def main():
    spec = controls.verify()
    result = json.loads((controls.OUT / "controls.json").read_bytes())
    parent = json.loads((controls.audit.OUT / "audit.json").read_bytes())
    lookup = {(r["dataset"], r["identity"]): r for r in parent["rows"]}
    keys = [(r["dataset"], r["identity"]) for r in result["rows"]]
    require(len(keys) == len(set(keys)) == 206 and set(keys) == set(lookup), "Control captures differ")
    require(result["protocol_sha256"] == digest(controls.PROTOCOL), "Control protocol differs")
    for row in result["rows"]:
        old = lookup[row["dataset"], row["identity"]]
        require(len(row["views"]) == 2, "Missing control score box")
        for view, before in zip(row["views"], old["views"], strict=True):
            require(view["label"] == before["label"] and view["alignment"] == before["alignment"],
                    "Control geometry or alignment differs")
            require(set(view["scores"]) == set(controls.METHODS), "Missing fixed control")
            require(all(view["scores"][m] == before["scores"][m] for m in controls.METHODS[:3]),
                    "Frozen model score changed")
        cache = controls.OUT / "captures" / row["dataset"] / (row["identity"].replace("/", "_") + ".json")
        stored = json.loads(cache.read_bytes())
        require(stored["protocol_sha256"] == result["protocol_sha256"] and stored["record"] == row,
                "Control cache differs from result")
    for cap in spec["captures"]:
        for source in cap["files"].values():
            require(digest(controls.audit.ROOT / source["path"]) == source["sha256"], "Source file changed")
    check_finite(result)
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10})
    names = ("rgb_s1", "rgb_s2", "chroma_s1", "chroma_s2", "tone512", "esd_tone512")
    labels = ("RGB 平滑 σ=1", "RGB 平滑 σ=2", "色差平滑 σ=1", "色差平滑 σ=2", "课程 CNN", "ESDNet")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, domain, title in zip(axes, ("dcid", "vdmoire"), ("DCID · 120 张", "VDMoiré · 43 个片段")):
        differences = result["summary"][domain]["psnr"]["differences"]
        for i, name in enumerate(names):
            value = differences[name + "_vs_input"]
            color = "#007a7e" if i >= 4 else "#777f89"
            ax.plot(value["ci95"], [i, i], color=color, linewidth=2.5)
            ax.scatter(value["mean"], i, color=color, s=35, zorder=3)
        ax.axvline(0, color="#a2a9af", linewidth=1, linestyle="--")
        ax.set_title(title, loc="left", pad=15)
        ax.set_xlabel("相对输入原图的 PSNR 差值（dB）")
        ax.grid(axis="x", color="#e9edef")
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(names)), labels)
    axes[0].invert_yaxis()
    fig.suptitle("保留色调后的收益是否超过简单平滑", fontsize=15, x=0.05, ha="left")
    fig.subplots_adjust(left=0.18, right=0.98, top=0.80, bottom=0.24, wspace=0.20)
    fig.text(0.05, 0.065, "所有方法使用相同 512 像素输入范围、σ=8 保色处理和 256 像素评分区域。", fontsize=9)
    fig.text(0.05, 0.025, "已评过的图像仅作诊断；横线为配对重采样的 95% 区间，未作多重比较校正。", fontsize=9)
    fig.savefig(controls.OUT / "simple_controls.png", dpi=180)
    plt.close(fig)
    write_json(controls.OUT / "verification.json", dict(status="passed", diagnostic_reuse=True,
        independent_confirmation=False, captures=len(keys), score_boxes=2*len(keys),
        captures_by_dataset=dict(Counter(key[0] for key in keys)),
        frozen_model_scores_unchanged=True, source_files_unchanged=True,
        controls_sha256=digest(controls.OUT / "controls.json")))
    print("Control identities, sources, frozen scores and all metrics verified", flush=True)


if __name__ == "__main__":
    main()
