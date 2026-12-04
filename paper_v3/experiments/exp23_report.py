"""Independently check Exp23 records, optionally plotting the per-photo paired effects."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

from paper_v3.experiments.exp12_validate import check_finite, require


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper_v3/results/exp23"
STAGES = ("global", "local")


def close(a, b):
    return abs(a - b) < 1e-7


def verify(path):
    result = json.loads(path.read_bytes())
    check_finite(result)
    plan = OUT / "protocol.json"
    require(sha256(plan.read_bytes()).hexdigest() == result["protocol_sha256"], "Protocol hash differs")
    parent_path = ROOT / "paper_v3/results/exp22/ablation.json"
    hashes = json.loads(plan.read_bytes())["files"]
    require(sha256(parent_path.read_bytes()).hexdigest() == hashes[parent_path.relative_to(ROOT).as_posix()],
            "Archived photographed controls differ")
    parent_rows = json.loads(parent_path.read_bytes())["rows"]
    parents = {(r["dataset"], r["identity"]):r for r in parent_rows}
    rows = result["rows"]
    keys = [(r["dataset"], r["identity"]) for r in rows]
    require(len(keys) == len(set(keys)) == 76 and set(keys) == parents.keys(), "Photo membership differs")
    area = sum((x - 127.5) ** 2 + (y - 127.5) ** 2 <= 80 ** 2 for x in range(256) for y in range(256))
    require(result["scoring_disk_pixels"] == area, "Central disk area differs")
    for key, row in zip(keys, rows, strict=True):
        parent = parents[key]
        require(all(row[k] == parent[k] for k in ("group", "family")), "Capture grouping differs")
        reference = {v["label"]:v for v in parent["views"]}
        require(sorted(v["label"] for v in row["views"]) == ["center", "offset"], "Missing view")
        for v in row["views"]:
            before = reference[v["label"]]
            require(v["box_xyxy"] == before["box_xyxy"] and v["photo_changed"] == before["context_changed"],
                    "Mismatched photographing control")
            require((v["ref_rmse"] > 0) == v["ref_score_changed"] and
                    (not v["ref_score_changed"] or v["ref_context_changed"]), "Reference trigger differs")
            require((v["ref_texture_rmse"] is not None) == (v["texture_pixels"] >= 256),
                    "Texture support differs")
            if v["ref_texture_rmse"] is not None:
                require(v["ref_texture_rmse"] >= 0 and (v["ref_score_changed"] or v["ref_texture_rmse"] == 0),
                        "Texture error differs")
            signal = v["input_clean_rmse"]
            require(signal > 0, "Empty injected wave")
            for a in STAGES:
                arm = v[a]
                clean, printed = arm["clean_target_rmse"], arm["print_target_rmse"]
                require(abs(clean - printed) <= signal + 1e-5 and signal <= clean + printed + 1e-5,
                        "Errors for a common patterned input violate triangle bounds")
                if not arm["context_changed"]:
                    require(close(printed, 0) and close(clean, signal), "Unchanged filter output differs")
                if not v["ref_score_changed"]:
                    # Law of cosines gives the signed projection without the original dot-product code.
                    projection = (clean**2 - printed**2 + signal**2) / (2 * signal**2)
                    require(abs(projection - arm["retention"]) < 1e-5, "Independent projected retention differs")
            require(abs(v["global"]["clean_target_rmse"] - v["local"]["clean_target_rmse"])
                    <= v["disk_output_gap_rmse"] + 1e-5, "Paired output gap inconsistent")
    for domain, expected in (("dcid", 53), ("uhdm", 23)):
        selected = [r for r in rows if r["dataset"] == domain]
        s = result["summary"][domain]
        views = [v for r in selected for v in r["views"]]
        require(s["captures"] == len(selected) == expected and s["views"] == len(views) == 2 * expected,
                "Domain count differs")
        require(dict(Counter(r["group"] for r in selected)) == s["group_sizes"], "Group count differs")
        require(s["ref_changed_captures"] == sum(any(v["ref_context_changed"] for v in r["views"])
                                                 for r in selected), "Reference capture count differs")
        require(s["ref_changed_scoring_boxes"] == sum(v["ref_score_changed"] for v in views) and
                s["ref_max_rmse"] == max(v["ref_rmse"] for v in views), "Reference damage summary differs")
        outcomes = Counter(("both" if v["photo_changed"] else "reference_only") if v["ref_context_changed"]
                           else ("photo_only" if v["photo_changed"] else "neither") for v in views)
        require(outcomes == Counter(s["matched_activations"]), "Paired activation counts differ")
        for a in STAGES:
            require(sum(v[a]["retention"] < 0.90 for v in views) == s["attenuated_views"][a],
                    "Attenuation count differs")
        metrics = {"input_clean_rmse":("input_clean_rmse",), "ref_rmse":("ref_rmse",),
                   "disk_output_gap_rmse":("disk_output_gap_rmse",)}
        for a in STAGES:
            metrics.update({a+"_retention":(a,"retention"), a+"_clean_rmse":(a,"clean_target_rmse"),
                            a+"_print_rmse":(a,"print_target_rmse")})
        for name, fields in metrics.items():
            groups = defaultdict(list)
            for r in selected:
                values = [v[fields[0]] for v in r["views"]]
                if len(fields) == 2:
                    values = [v[fields[1]] for v in values]
                groups[r["group"]].append(fmean(values))
            require(close(fmean(fmean(g) for g in groups.values()), s["group_weighted_means"][name]),
                    "Group-weighted mean differs for " + name)
        means = s["group_weighted_means"]
        require(close(s["local_minus_global"]["mean"], means["local_retention"] - means["global_retention"]),
                "Paired contrast differs")
    print(f"Verified {len(rows)} captures, {2*len(rows)} paired views, {area} identical central pixels per view.")
    return result


def plot(result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.7), sharey=True, layout="constrained")
    for ax, domain in zip(axes, ("dcid", "uhdm"), strict=True):
        rows = [r for r in result["rows"] if r["dataset"] == domain]
        ranked = sorted((fmean(v["global"]["retention"] for v in r["views"]),
                         fmean(v["local"]["retention"] for v in r["views"])) for r in rows)
        indices = range(1, len(ranked) + 1)
        global_values, local_values = zip(*ranked)
        ax.vlines(indices, global_values, local_values, color="#dce4e6", lw=0.7)
        ax.scatter(indices, local_values, s=13, c="#ab512d", marker="s", label="Center only")
        ax.scatter(indices, global_values, s=13, c="#126b73", marker="o", label="Across context")
        ax.set_title(f"{domain.upper()}  ·  n = {len(rows)}", loc="left")
        ax.set_xlabel("Reference images, ranked by across-context retention", fontsize=9)
        ax.set_xticks([1, (len(rows)+1)//2, len(rows)])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Central pattern retention")
    axes[1].legend(loc="center left", facecolor="white", framealpha=1, edgecolor="none")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, default=OUT / "controls.json")
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    checked = verify(args.result)
    if args.figure:
        plot(checked, args.figure)
