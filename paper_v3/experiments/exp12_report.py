"""Render the paired context audit and its full-frame author-padding sensitivity."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paper_v3.experiments.exp12_context_audit import OUT
from fetch_paired_moire import digest, write_json


def main():
    report = json.loads((OUT/"audit.json").read_bytes())
    official = json.loads((OUT/"official_padding.json").read_bytes())
    integrity = json.loads((OUT/"integrity.json").read_bytes())
    if (integrity["status"] != "passed" or integrity["audit_sha256"] != digest(OUT/"audit.json")
            or integrity["official_sha256"] != digest(OUT/"official_padding.json")):
        raise ValueError("Run exp12_validate on these exact results before rendering")
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10})
    entries = (
        ("课程 CNN，扩大上下文并固定噪声估计", "cnn512_fixed_vs_cnn256"),
        ("课程 CNN，进一步重估噪声强度", "cnn512_vs_cnn512_fixed"),
        ("ESDNet，256 → 512 输入", "esd512_vs_esd256"),
        ("ESDNet，256 → 全帧输入", "esd_official_vs_esd256"),
    )
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.axvline(0, color="#76848b", linewidth=1, linestyle="--")
    for domain, shift, color, label in (("dcid", -0.13, "#007a7e", "DCID · 120 张"),
                                       ("vdmoire", 0.13, "#b86927", "VDMoiré · 43 个片段 / 86 张")):
        for i, (_, key) in enumerate(entries):
            if i == 3:
                if domain == "dcid":
                    continue
                record = official["summary"]["psnr"]["differences"][key]
            else:
                record = report["summary"][domain]["psnr"]["differences"][key]
            low, high = record["ci95"]
            ax.plot([low, high], [i+shift, i+shift], color=color, linewidth=2.4)
            ax.scatter(record["mean"], i+shift, color=color, marker="D", s=38,
                       label=label if i == 0 else None, zorder=3)
    ax.set_yticks(range(len(entries)), [r[0] for r in entries])
    ax.invert_yaxis()
    ax.set_xlabel("相同评分像素上的 PSNR 差值（dB）")
    ax.set_title("增加输入范围能否解释实拍中的性能差距", fontsize=15, loc="left", pad=18)
    ax.grid(axis="x", color="#e9edef")
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.31, right=0.97, top=0.82, bottom=0.24)
    fig.text(0.04, 0.055, "使用已评过的照片做诊断。各方法评分位置完全一致，横线为以照片或片段为单位重采样的 95% 区间。", fontsize=9)
    fig.savefig(OUT/"context_effects.png", dpi=180)
    plt.close(fig)
    checks = {}
    for dataset, summary in report["summary"].items():
        outcomes = {}
        for key in ("esd512_vs_esd256", "cnn512_fixed_vs_cnn256", "cnn512_vs_cnn512_fixed"):
            score = summary["psnr"]["differences"][key]
            outcomes[key] = score["mean"] >= 0.20 and score["ci95"][0] > 0
        checks[dataset] = outcomes
    views = [v for r in report["rows"] for v in r["views"]]
    write_json(OUT/"verification.json", dict(audit_sha256=digest(OUT/"audit.json"),
        author_padding_sha256=digest(OUT/"official_padding.json"), material_context_effect=checks,
        captures=len(report["rows"]), score_boxes=len(views),
        largest_fixed_sigma_cnn_change_beyond_8px=float(max(v["fixed_sigma_interior_max_abs"] for v in views)),
        views_with_reflected_photo_boundary=sum(any(v["context_border_padding"]) for v in views),
        prior_score_reproduction_tolerance_db=0.001,
        max_archived_psnr_error_db=integrity["max_archived_psnr_error_db"],
        archived_scores_checked=integrity["archived_scores_checked"],
        integrity_sha256=digest(OUT/"integrity.json"), diagnostic_reuse=True,
        independent_confirmation=False))
    print(checks, flush=True)


if __name__ == "__main__":
    main()
