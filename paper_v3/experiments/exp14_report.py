"""Validate chroma ablation, render the fixed comparisons, and report development gates."""
from collections import Counter
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paper_v3.experiments import exp14_chroma_projection as study
from paper_v3.experiments.exp12_validate import check_finite, require
from fetch_paired_moire import digest, write_json


def main():
    spec = study.verify()
    result = json.loads((study.OUT / "projection.json").read_bytes())
    prior = json.loads((study.previous.OUT / "controls.json").read_bytes())
    lookup = {(r["dataset"], r["identity"]): r for r in prior["rows"]}
    keys = [(r["dataset"], r["identity"]) for r in result["rows"]]
    require(len(keys) == len(set(keys)) == 206 and set(keys) == set(lookup), "Incomplete chroma study")
    require(result["protocol_sha256"] == digest(study.PROTOCOL), "Chroma protocol differs")
    diagnostics = {name: [] for name in study.NEW}
    for row in result["rows"]:
        old = lookup[row["dataset"], row["identity"]]
        require(len(row["views"]) == 2, "Missing score box")
        for field in ("dataset", "identity", "split", "group", "family"):
            require(row[field] == old[field], "Changed source grouping")
        for view, before in zip(row["views"], old["views"], strict=True):
            require(view["label"] == before["label"] and view["alignment"] == before["alignment"],
                    "Chroma coordinates differ")
            require(set(view["scores"]) == set(study.METHODS), "Missing chroma method")
            require(all(view["scores"][m] == before["scores"][m] for m in study.previous.METHODS),
                    "Chroma study altered existing scores")
            for name in study.NEW:
                info = view["projection_diagnostics"][name]
                require(info["comparator_max_score_error"] <= 1e-6, "Model comparator did not reproduce")
                diagnostics[name].append(info)
        cache = study.OUT / "captures" / row["dataset"] / (row["identity"].replace("/", "_") + ".json")
        stored = json.loads(cache.read_bytes())
        require(stored["protocol_sha256"] == result["protocol_sha256"] and stored["record"] == row,
                "Chroma cache differs from result")
    for cap in spec["captures"]:
        for source in cap["files"].values():
            require(digest(study.audit.ROOT / source["path"]) == source["sha256"], "Source changed")
    check_finite(result)
    comparison_count = sum(len(records) for records in diagnostics.values())
    diagnostic_summary = {name: {
        "comparators_replayed": len(records),
        "max_score_replay_error": max(r["comparator_max_score_error"] for r in records),
        "mean_clipped_channel_fraction_in_context": float(np.mean([r["clipped_channel_fraction"] for r in records])),
        "max_clipped_channel_fraction_in_context": max(r["clipped_channel_fraction"] for r in records),
        "max_unclipped_rgb_mean_error": max(r["unclipped_rgb_mean_max_error"] for r in records),
        "max_final_rgb_mean_error": max(r["final_rgb_mean_max_error"] for r in records)
    } for name, records in diagnostics.items()}
    eligible = {name: all(all(result["development_screen"][d][name].values())
                         for d in ("dcid", "vdmoire")) for name in study.NEW}
    write_json(study.OUT / "verification.json", dict(status="passed", captures=len(keys),
        score_boxes=2*len(keys), captures_by_dataset=dict(Counter(k[0] for k in keys)),
        comparators_replayed=comparison_count, source_files_unchanged=True,
        independent_confirmation=False, qualifies_for_new_data_confirmation=eligible,
        projection_diagnostics=diagnostic_summary, projection_sha256=digest(study.OUT / "projection.json")))
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10})
    names = ("tone512", "cnn_chroma", "esd_tone512", "esd_chroma", "chroma_s2")
    labels = ("课程 CNN · RGB 修正", "课程 CNN · 仅色差", "ESDNet · RGB 修正", "ESDNet · 仅色差", "固定色差平滑 σ=2")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, domain, title in zip(axes, ("dcid", "vdmoire"), ("DCID · 120 张", "VDMoiré · 43 个片段")):
        previous = prior["summary"][domain]["psnr"]["differences"]
        differences = result["summary"][domain]["psnr"]["differences"]
        for i, name in enumerate(names):
            key = name + "_vs_input"
            value = differences[key] if key in differences else previous[key]
            color = "#007a7e" if name in study.NEW else "#777f89"
            ax.plot(value["ci95"], [i, i], color=color, linewidth=2.5)
            ax.scatter(value["mean"], i, color=color, s=36, zorder=3)
        ax.axvline(0, color="#a2a9af", linewidth=1, linestyle="--")
        ax.set_title(title, loc="left", pad=15)
        ax.set_xlabel("相对输入原图的 PSNR 差值（dB）")
        ax.grid(axis="x", color="#e9edef")
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(names)), labels)
    axes[0].invert_yaxis()
    fig.suptitle("限制网络只改色差，是否减少纹理损伤", fontsize=15, x=0.04, ha="left")
    fig.subplots_adjust(left=0.25, right=0.98, top=0.80, bottom=0.24, wspace=0.20)
    fig.text(0.04, 0.065, "全部使用冻结权重、512 像素输入和 σ=8 保色处理；未重新训练或按照片选择参数。", fontsize=9)
    fig.text(0.04, 0.025, "已观察数据的开发消融；横线为未校正多重比较的 95% 区间，不是独立确认。", fontsize=9)
    fig.savefig(study.OUT / "chroma_projection.png", dpi=180)
    plt.close(fig)
    print(json.dumps(dict(eligible=eligible, diagnostics=diagnostic_summary)), flush=True)


if __name__ == "__main__":
    main()
