"""Verify cached comparisons and show the phase-dependent print loss in one figure."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fetch_paired_moire import digest, write_json


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"paper_v3/results/exp18"


def main():
    pilot = json.loads((OUT/"pilot.json").read_bytes())
    protocol = json.loads((OUT/"protocol.json").read_bytes())
    if digest(OUT/"protocol.json") != pilot["protocol_sha256"] or any(
            digest(ROOT/p) != expected for p, expected in protocol["files"].items()):
        raise ValueError("Pilot provenance differs")
    phase = json.loads((OUT.parent/"exp17/phase_sweep.json").read_bytes())
    variants = ("periodic", "known_carrier_ring", "blind_ring")
    rows = {(r["support"], r["phase_deg"]): dict(r["methods"]) for r in phase["rows"]}
    for r in pilot["phase"]:
        rows[r["support"], r["phase_deg"]]["blind_ring"] = r["measurement"]
    fig, axes = plt.subplots(2,2, figsize=(9.4,6), sharex=True)
    angles = list(range(0,360,45))
    metrics = {}
    for col, (support, title) in enumerate((("global","Global interference"),("local","Panel-only interference"))):
        metrics[support] = {}
        for i, method in enumerate(variants):
            chosen = [rows[support, a][method] for a in angles]
            if any(c["status"] != "measured" for c in chosen):
                raise ValueError("Missing measurement")
            amps = np.array([[c["channels"][k]["amplitude_ratio"] for k in "RG"] for c in chosen])
            blank = np.array([c["blank_rms_ratio"] for c in chosen])
            metrics[support][method] = dict(print_range=[amps.min(), amps.max()],
                blank_rms_range=[blank.min(),blank.max()], phases_with_10pct_change=int(np.any(abs(amps-1)>.1,axis=1).sum()))
            color = ["#c44d32","#667589","#00766f"][i]
            label = ["Original filter","Given frequency","Blind outer fit"][i]
            opts = dict(color=color, label=label, marker=["o","x","+"][i], linestyle=["-","--",":"][i],
                        linewidth=1.7, markersize=5)
            axes[0,col].plot(angles, amps.min(axis=1), **opts)
            axes[1,col].plot(angles, blank, **opts)
        axes[0,col].set_title(title)
        for ax in axes[:,col]:
            ax.set_xticks(angles[::2])
            ax.set_ylim(-0.03,1.10)
            ax.grid(axis="y",alpha=.22)
            ax.spines[["right","top"]].set_visible(False)
        axes[1,col].set_xlabel("Interference phase (degrees)")
    axes[0,0].set_ylabel("Print amplitude retained\n(lower of red and green)")
    axes[1,0].set_ylabel("Blank-panel RMS remaining")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(.5,.94))
    fig.suptitle("When the print and interference share a frequency",x=.08,ha="left",fontsize=15)
    fig.subplots_adjust(left=.13,right=.97,bottom=.15,top=.78,hspace=.28,wspace=.17)
    fig.text(.13,.035,"One synthetic red/green panel. Ideal values: print = 1, blank residual = 0.",fontsize=9)
    fig.savefig(OUT/"phase_response.png",dpi=160)
    plt.close(fig)
    real_checks = {}
    for domain in ("dcid","vdmoire"):
        data = [r for r in pilot["rows"] if r["dataset"]==domain]
        if len(set(r["identity"] for r in data)) != len(data):
            raise ValueError("Repeated identity")
        groups = sorted({r["group"] for r in data})
        for baseline in ("input","original"):
            values = []
            for group in groups:
                selected = [r for r in data if r["group"] == group]
                if len({r["family"] for r in selected}) != len(selected):
                    raise ValueError("Unexpected within-group family duplication")
                scores = [r["views"][0]["scores"] for r in selected]
                values.append(np.mean([s["outer"]["psnr"]-s[baseline]["psnr"] for s in scores]))
            error = abs(np.mean(values)-pilot["real_development"][domain]["psnr"]["differences"]["outer_vs_"+baseline]["mean"])
            if error > 1e-10:
                raise ValueError("Incorrect grouped mean")
            real_checks[domain+"_vs_"+baseline] = float(error)
    write_json(OUT/"verification.json", dict(pilot_sha256=digest(OUT/"pilot.json"), phase_summary=metrics,
        real_psnr_recomputed_errors=real_checks, physical_target_pairs=0))
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
