"""Cross-check the ring pilot against its fixed cases and previous comparators."""
import json
from pathlib import Path

from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fetch_paired_moire import digest, write_json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"paper_v3/results/exp19"


def load(path):
    return json.loads(path.read_bytes())


def main():
    result = load(OUT/"pilot.json")
    protocol = load(OUT/"protocol.json")
    if result["protocol_sha256"] != digest(OUT/"protocol.json") or any(
            digest(ROOT/path) != expected for path, expected in protocol["files"].items()):
        raise ValueError("Protocol or frozen files changed")
    rows = result["phase"]
    cases = [[r["panel"]-1, r["support"],r["phase_deg"]] for r in rows]
    if cases != protocol["cases"] or any(r["measurement"]["status"]!="measured" for r in rows):
        raise ValueError("Phase cases differ")
    stats = {}
    for panel, support in ((2,"global"),(2,"local"),(3,"global")):
        chosen = [r for r in rows if (r["panel"],r["support"])==(panel,support)]
        ratios = [c["amplitude_ratio"] for r in chosen for c in r["measurement"]["channels"].values()]
        blank = [r["measurement"]["blank_rms_ratio"] for r in chosen]
        stats[f"panel{panel}_{support}"] = dict(phases=len(chosen),print_range=[min(ratios),max(ratios)],
            blank_range=[min(blank),max(blank)],ring_routes=sum(r["route"].count("ring") for r in chosen))
    old = load(OUT.parent/"exp18/pilot.json")
    matched = {(r["dataset"],r["identity"]):r for r in old["rows"]}
    new = {(r["dataset"],r["identity"]):r for r in result["rows"]}
    if new.keys() != matched.keys() or len(new)!=len(result["rows"]) or len(new)!=40:
        raise ValueError("Incomplete real development scores")
    for key, r in new.items():
        original=matched[key]
        if r["family"]!=original["family"] or r["group"]!=original["group"] or any(
                r["views"][0]["scores"][k]!=v for k,v in original["views"][0]["scores"].items()):
            raise ValueError("Unmatched comparator")
    observed = np.array(Image.open(OUT.parent/"exp17/synthetic/distinct_blank.png"))
    clean = np.array(Image.open(OUT.parent/"exp11/capture_target/without_print.png"))
    region = np.s_[606:862,1286:1542]
    power = np.mean((observed[region].astype(float)-clean[region])**2)
    if power <= 1:
        raise ValueError("Identical-input counterexample has no measurable signal")
    prev=load(OUT.parent/"exp17/phase_sweep.json")
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False})
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),sharex=True)
    lines=[("原周期滤波",[(r["phase_deg"],r["methods"]["periodic"]) for r in prev["rows"] if r["support"]=="global"]),
           ("仅从外围拟合幅值",[(r["phase_deg"],r["measurement"]) for r in old["phase"] if r["support"]=="global"]),
           ("从外围估计频率和幅值",[(r["phase_deg"],r["measurement"]) for r in rows if r["panel"]==2 and r["support"]=="global"])]
    for (label,points),color,marker in zip(lines,["#b54c35","#686e7d","#007a75"],["o","s","^"]):
        angles=[a for a,_ in points]
        amps=[min(c["amplitude_ratio"] for c in p["channels"].values()) for _,p in points]
        blank=[p["blank_rms_ratio"] for _,p in points]
        for ax,values in zip(axes,(amps,blank)):
            ax.plot(angles,np.array(values)*100,color=color,marker=marker,label=label,lw=1.7,ms=4)
    axes[0].set_title("应保留纹样的剩余幅值（%，越高越好）")
    axes[1].set_title("无纹样色板的剩余波动（%，越低越好）")
    axes[0].set_ylim(0,110)
    for ax in axes:
        ax.set_xlabel("外加干扰相位（°）")
        ax.set_xticks([0,90,180,270,315])
        ax.grid(axis="y",alpha=.22)
        ax.spines[["right","top"]].set_visible(False)
    fig.suptitle("同频红绿纹样与全局条纹重合时的表现",x=.06,ha="left",fontsize=15)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.53,.89),ncol=3,frameon=False)
    fig.subplots_adjust(top=.68,bottom=.23,left=.07,right=.98,wspace=.24)
    fig.text(.07,.035,"同一数字标靶的八种相位。左图取红绿通道中较低值。右图采用独立纵轴。",fontsize=9)
    fig.savefig(OUT/"comparison.png",dpi=170)
    plt.close(fig)
    write_json(OUT/"verification.json",dict(pilot_sha256=digest(OUT/"pilot.json"),checked_real_captures=len(new),
        checked_phase_cases=len(cases),physical_chart_pairs=0,summary=stats))
    print(json.dumps(stats),result["ambiguity"]["amplitude_remaining_if_intentional"])


if __name__=="__main__":
    main()
