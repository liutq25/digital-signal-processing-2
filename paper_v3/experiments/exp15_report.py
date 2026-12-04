"""Verify the prospective scene split and report every prespecified confirmation outcome."""
from collections import Counter
import json

from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from paper_v3.experiments import exp15_new_scenes as study
from paper_v3.experiments import exp15_archive_compat as archive_compat
from paper_v3.experiments.exp12_validate import check_finite, require
from fetch_paired_moire import digest, write_json


def cross_dataset_overlap(caps, keys):
    """Descriptive audit only: never change the preregistered scored sample set."""
    detector = study.audit.cv2.ORB_create(nfeatures=450)
    matcher = study.audit.cv2.BFMatcher(study.audit.cv2.NORM_HAMMING)
    signatures = {}
    for key in sorted(keys):
        with Image.open(study.ROOT / caps[key]["files"]["gt"]["path"]) as image:
            signatures[key] = study.audit.dcid.scene_signature(image, detector)
    matches = []
    for a in signatures:
        if a[0] != "dcid":
            continue
        for b in signatures:
            if b[0] != "uhdm":
                continue
            reason = study.audit.dcid.similar_scene(signatures[a], signatures[b], matcher)
            if reason:
                matches.append(dict(dcid=a[1], uhdm=b[1], reason=reason))
    return dict(scope="Post-selection cross-dataset audit; no exclusion, pooling, or gate changes",
                matches=matches, scored_sample_set_unchanged=True)


def verify():
    spec = study.verify()
    design = json.loads(study.DESIGN.read_bytes())
    selected = json.loads(study.SELECTION.read_bytes())
    sources = json.loads(study.SOURCES.read_bytes())
    result = json.loads((study.OUT / "confirmation.json").read_bytes())
    require(selected["design_sha256"] == digest(study.DESIGN), "Selection not bound to design")
    require(sources["selection_sha256"] == digest(study.SELECTION), "Sources not bound to selection")
    require(result["protocol_sha256"] == digest(study.PROTOCOL)
            and result["design_sha256"] == digest(study.DESIGN), "Result protocol differs")
    selection = selected["records"]
    dcid = [r for r in selection if r["dataset"] == "dcid"]
    uhdm = [r for r in selection if r["dataset"] == "uhdm"]
    require(len(dcid) == len({r["id"] for r in dcid}) == 54, "Wrong DCID sample or repeated ID")
    require(len(uhdm) == len({r["id"] for r in uhdm}) == 24, "Wrong UHDM sample or repeated ID")
    require(not ({r["id"] for r in dcid} & set(design["excluded_dcid_ids"])), "DCID ID reused")
    require(not ({r["id"] for r in uhdm} & set(design["excluded_uhdm_ids"])), "UHDM ID reused")
    require(Counter(r["group"] for r in dcid) == {g: 6 for g in study.GROUPS}, "Wrong device allocation")
    for group, expected in selected["inventory_sha256"].items():
        require(digest(study.OUT / "inventories" / (group + ".json")) == expected, "Inventory changed")
    used = set(design["excluded_dcid_ids"])
    for row in dcid:
        table = json.loads((study.OUT / "inventories" / (row["group"] + ".json")).read_bytes())
        chosen = min(set(table)-used, key=lambda k: study.sha256(f"exp15/dcid/{row['group']}/{k}".encode()).digest())
        require(chosen == row["id"] and row["files"] == table[chosen], "DCID ranking differs")
        used.add(chosen)
    directory = archive_compat.verify()
    expected_ids = sorted(set(directory)-set(design["excluded_uhdm_ids"]),
                          key=lambda k: study.sha256(f"exp15/uhdm/{k}".encode()).digest())[:24]
    require([r["id"] for r in uhdm] == expected_ids, "UHDM ranking differs")
    require(all(r["members"] == directory[r["id"]] for r in uhdm), "UHDM release metadata differs")
    caps = {(c["dataset"], c["identity"]): c for c in spec["captures"]}
    selected_keys = {(c["dataset"], c["group"]+"/"+c["id"]) for c in selection}
    require(len(caps) == 78 and set(caps) == selected_keys, "Source identity set changed")
    source_rows = {(r["dataset"], r["identity"]): r for r in sources["rows"]}
    require(len(source_rows) == len(sources["rows"]) == 78 and set(source_rows) == set(caps),
            "Acquired source identity set differs")
    for key, cap in caps.items():
        require(cap["files"] == source_rows[key]["files"], "Protocol source hashes differ")
    excluded = set(spec["excluded"])
    overlap_families = {caps[tuple(m["new"].split("/", 1))]["family"] for m in spec["matches_to_history"]}
    expected_excluded = {d+"/"+i for (d, i), c in caps.items() if c["family"] in overlap_families}
    require(excluded == expected_excluded and len(excluded) == len(spec["excluded"]),
            "Exclusions do not follow the registered whole-family rule")
    rows = {(r["dataset"], r["identity"]): r for r in result["rows"]}
    expected_keys = {k for k in caps if k[0]+"/"+k[1] not in excluded}
    require(len(rows) == len(result["rows"]) and set(rows) == expected_keys, "Selective score omission")
    source_count = 0
    for cap in caps.values():
        for file in cap["files"].values():
            require(digest(study.ROOT / file["path"]) == file["sha256"], "Source changed")
            source_count += 1
    for key, row in rows.items():
        cap = caps[key]
        require(row["family"] == cap["family"] and row["group"] == cap["group"], "Grouping changed")
        require(len(row["views"]) == 2 and {v["label"] for v in row["views"]} == set(cap["boxes"]),
                "Score box missing")
        for view in row["views"]:
            require(set(view["scores"]) == set(study.METHODS), "Method missing")
        cache = study.OUT / "captures" / key[0] / (key[1].replace("/", "_") + ".json")
        saved = json.loads(cache.read_bytes())
        require(saved["protocol_sha256"] == result["protocol_sha256"] and saved["record"] == row,
                "Cache and final score differ")
    check_finite(result)
    # Reconstruct the reported point estimates directly from saved rows, independently
    # of the experiment's bootstrap implementation and cached summaries.
    max_mean_error = 0.0
    for domain, summary in result["summary"].items():
        for metric in study.audit.METRICS:
            cells = {}
            for row in result["rows"]:
                if row["dataset"] != domain:
                    continue
                valid = [v for v in row["views"] if v["scores"]["input"][metric] is not None]
                if valid:
                    score = np.array([sum(v["scores"][m][metric] for v in valid)/len(valid)
                                      for m in study.METHODS])
                    cells.setdefault(row["group"], {}).setdefault(row["family"], []).append(score)
            if not cells:
                require(summary[metric] is None, "Unexpected nonempty metric")
                continue
            point = np.mean([np.mean([np.mean(values, axis=0) for values in families.values()], axis=0)
                             for families in cells.values()], axis=0)
            error = max(abs(float(point[i])-summary[metric]["means"][method])
                        for i, method in enumerate(study.METHODS))
            max_mean_error = max(max_mean_error, error)
            require(error <= 1e-10, "Reported mean does not match saved measurements")
    diagnostics, checked_criteria = {}, {}
    for domain in ("dcid", "uhdm"):
        domain_rows = [r for r in result["rows"] if r["dataset"] == domain]
        stats = result["summary"][domain]
        counts = Counter(r["group"] for r in domain_rows)
        checked_criteria[domain] = dict(
            sufficient_samples=(all(counts[g] >= 4 for g in study.GROUPS) if domain == "dcid"
                                else len({r["family"] for r in domain_rows}) >= 18),
            psnr=stats["psnr"]["differences"]["candidate512_vs_input"]["ci95"][0] > 0.20,
            simple_control=stats["psnr"]["differences"]["candidate512_vs_chroma_s2"]["ci95"][0] > 0,
            texture=stats["texture_psnr"]["differences"]["candidate512_vs_input"]["ci95"][0] >= -0.05,
            ssim=stats["ssim"]["differences"]["candidate512_vs_input"]["ci95"][0] >= -0.002)
        clipping = {}
        for side in ("512", "1024"):
            records = [v["projection_diagnostics"][side] for r in domain_rows for v in r["views"]]
            clipping[side] = dict(contexts=len(records),
                mean_clipped_channel_fraction=float(np.mean([d["clipped_channel_fraction"] for d in records])),
                max_clipped_channel_fraction=max(d["clipped_channel_fraction"] for d in records),
                max_unclipped_rgb_mean_error=max(d["unclipped_rgb_mean_max_error"] for d in records),
                max_final_rgb_mean_error=max(d["final_rgb_mean_max_error"] for d in records))
        aligned = stats["aligned_psnr"]
        diagnostics[domain] = dict(clipping_context_scope="Unweighted context averages, not score-box fractions",
            clipping=clipping, aligned_boxes=sum(v["alignment"]["usable"] for r in domain_rows for v in r["views"]),
            total_boxes=2*len(domain_rows),
            aligned_groups=[] if aligned is None else list(aligned["group_means"]),
            candidate_psnr_by_group={g: m["candidate512"]-m["input"]
                                     for g, m in stats["psnr"]["group_means"].items()},
            candidate_texture_gradient=stats["texture_gradient_mae"]["differences"]["candidate512_vs_input"],
            candidate_aligned_psnr=None if aligned is None else aligned["differences"]["candidate512_vs_input"])
    require(checked_criteria == result["criteria"], "Registered criteria not applied correctly")
    require(result["all_pass"] == all(all(c.values()) for c in checked_criteria.values()),
            "Overall confirmation decision differs")
    failures = {}
    for domain in ("dcid", "uhdm"):
        records = [(r["identity"], float(np.mean([v["scores"]["candidate512"]["psnr"]
                    - v["scores"]["input"]["psnr"] for v in r["views"]])))
                   for r in result["rows"] if r["dataset"] == domain]
        records.sort(key=lambda r: (r[1], r[0]))
        failures[domain] = dict(captures=len(records), losses_gt_020=sum(v < -0.20 for _, v in records),
            gains_gt_020=sum(v > 0.20 for _, v in records), worst=dict(identity=records[0][0], delta=records[0][1]),
            median_example=dict(identity=records[(len(records)-1)//2][0], delta=records[(len(records)-1)//2][1]),
            ranked_deltas=[dict(identity=k, delta=v) for k, v in records])
    verification = dict(status="passed", source_files_checked=source_count, planned_captures=78,
        scored_captures=len(rows), scored_boxes=2*len(rows), excluded=spec["excluded"],
        previous_ids_disjoint=True, deterministic_selection_reproduced=True,
        previous_reference_screen_count=spec["historical_references"], new_device_confirmation=False,
        conditional_new_scene_confirmation=True, training_content_disjointness_verified=False,
        confirmation_sha256=digest(study.OUT / "confirmation.json"), failures=failures,
        max_independently_recomputed_mean_error=max_mean_error,
        registered_criteria_rechecked=True, confirmation_passed=result["all_pass"],
        diagnostic_summary=diagnostics, cross_dataset_overlap=cross_dataset_overlap(caps, expected_keys))
    verification["archive_amendment_sha256"] = digest(archive_compat.AMENDMENT)
    write_json(study.OUT / "verification.json", verification)
    return result, spec, verification


def figure(result):
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10})
    names = ("chroma_s2", "esd512", "tone512", "candidate512", "esd1024", "candidate1024")
    labels = ("固定色差平滑 σ=2", "原版 ESDNet · 512 输入", "RGB 保色 ESDNet · 512 输入", "冻结色差候选 · 512 输入", "原版 ESDNet · 1024 输入", "色差候选 · 1024 敏感性")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    for ax, domain, title in zip(axes, ("dcid", "uhdm"), ("DCID · 新场景", "UHDM · 新测试场景")):
        for i, name in enumerate(names):
            score = result["summary"][domain]["psnr"]["differences"][name+"_vs_input"]
            color = "#007a7e" if name == "candidate512" else "#777f89"
            ax.plot(score["ci95"], [i, i], color=color, linewidth=2.5)
            ax.scatter(score["mean"], i, color=color, s=36, zorder=3)
        ax.axvline(0, color="#a2a9af", linestyle="--", linewidth=1)
        ax.axvline(0.20, color="#b86927", linestyle=":", linewidth=1)
        ax.set_title(title, loc="left", pad=15)
        ax.set_xlabel("相对原图的 PSNR 差值（dB）")
        ax.grid(axis="x", color="#e9edef")
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(names)), labels)
    axes[0].invert_yaxis()
    fig.suptitle("冻结候选能否在新场景上复现收益", fontsize=16, x=0.035, ha="left")
    fig.subplots_adjust(left=0.29, right=0.98, top=0.81, bottom=0.25, wspace=0.20)
    fig.text(0.035, 0.075, "绿色为事前锁定的主候选；全部使用相同原生 256 像素评分位置。横线为配对重采样 95% 区间。", fontsize=9)
    fig.text(0.035, 0.035, "确认要求主候选区间下界超过 +0.20 dB（橙色虚线），并通过简单对照、纹理及 SSIM 判据。", fontsize=9)
    fig.savefig(study.OUT / "new_scene_confirmation.png", dpi=180)
    plt.close(fig)


@torch.inference_mode()
def examples(result, spec, verification):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = study.audit.dcid.load_esdnet("cuda" if torch.cuda.is_available() else "cpu")
    saved = []
    for domain in ("dcid", "uhdm"):
        for rank in ("worst", "median_example"):
            identity = verification["failures"][domain][rank]["identity"]
            cap = next(c for c in spec["captures"] if c["dataset"] == domain and c["identity"] == identity)
            record = next(r for r in result["rows"] if r["dataset"] == domain and r["identity"] == identity)
            view = next(v for v in record["views"] if v["label"] == "center")
            obs, ref = study.audit.decode(cap)
            x0, y0, x1, y1 = cap["boxes"]["center"]
            outer, _ = study.audit.context.surrounding_crop(obs, [x0, y0, x1, y1])
            full = study.audit.context.predict_esdnet(model, outer)
            projected, _ = study.candidate.chroma_prediction(outer, full)
            clean = ref[y0:y1, x0:x1]
            masks = study.audit.dcid.reference_masks(clean)
            predicted = projected[128:384, 128:384]
            replay_outputs = dict(input=outer[128:384, 128:384], esd512=full[128:384, 128:384],
                candidate512=predicted,
                tone512=study.audit.preserve_tone(outer, full)[128:384, 128:384],
                chroma_s2=study.candidate.previous.predictions(outer)["chroma_s2"][128:384, 128:384])
            score_error, replay_count, candidate_psnr_error = 0.0, 0, 0.0
            for method, output in replay_outputs.items():
                score = study.audit.measure(output, clean, masks)
                for metric, value in score.items():
                    cached = view["scores"][method][metric]
                    require((value is None) == (cached is None), "Example mask validity differs")
                    if value is not None:
                        score_error = max(score_error, abs(value-cached))
                        replay_count += 1
                if method == "candidate512":
                    candidate_psnr_error = abs(score["psnr"]-view["scores"][method]["psnr"])
            require(score_error < 1e-6, "Example candidate or comparator did not reproduce")
            images = (obs[y0:y1, x0:x1], predicted, full[128:384, 128:384], clean)
            titles = ("输入原图", "冻结色差候选", "相同输入范围 ESDNet", "参考图")
            fig, axes = plt.subplots(1, 4, figsize=(11, 3.3))
            for ax, im, title in zip(axes, images, titles):
                ax.imshow(np.clip(im, 0, 1))
                ax.set_title(title)
                ax.axis("off")
            position = "最差拍摄" if rank == "worst" else "中位拍摄"
            delta = verification["failures"][domain][rank]["delta"]
            fig.suptitle(f"{domain.upper()} · {identity} · {position}（两个区域均值差 {delta:+.3f} dB）", fontsize=12)
            fig.text(0.02, 0.02, "按完整逐图结果确定性选择，展示中心评分区域；未按视觉效果另行挑选。", fontsize=9)
            fig.subplots_adjust(left=0.015, right=0.985, top=0.79, bottom=0.11, wspace=0.04)
            filename = f"{domain}_{rank}.png"
            fig.savefig(study.OUT / filename, dpi=160)
            plt.close(fig)
            saved.append(dict(dataset=domain, identity=identity, rank=rank, image=filename,
                              center_psnr_replay_error=candidate_psnr_error,
                              all_methods_max_score_error=score_error, metric_values_replayed=replay_count))
    write_json(study.OUT / "examples.json", dict(confirmation_sha256=digest(study.OUT / "confirmation.json"), rows=saved))


if __name__ == "__main__":
    study.audit.cv2.setNumThreads(1)
    result, spec, verification = verify()
    figure(result)
    examples(result, spec, verification)
    print(json.dumps(dict(criteria=result["criteria"], all_pass=result["all_pass"],
                          scored=verification["scored_captures"])), flush=True)
