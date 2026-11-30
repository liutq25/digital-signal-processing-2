"""Registered scene-paired analysis of the blind cubic extension."""
import json
import os
os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import numpy as np

from cubic_study import CONDITIONS, OUT, SEEDS, TEXTURES, checked, digest, write_json
from cubic_spectral import KEYS


def records():
    spec = checked()
    signature = digest(OUT/"protocol.json")
    packets = []
    seen = set()
    for s in spec["scenes"]:
        for draw in (0,1):
            p = json.loads((OUT/"cases"/f'{s["id"]:02}_{draw}.json').read_text())
            if (p["protocol"],p["scene"],p["draw"],p["source"],list(p["rows"])) != (
                    signature,s["id"],draw,s["sha256"],list(CONDITIONS)):
                raise ValueError("Invalid paired scene record")
            for cell,r in p["rows"].items():
                if r["input_sha256"] in seen or bool(r["truth"]) != (cell!="none"):
                    raise ValueError("Duplicate input or unexpected stripe label")
                seen.add(r["input_sha256"])
                if not np.isfinite([v for pair in r["scores"].values() for v in pair.values()]).all():
                    raise ValueError("Nonfinite endpoint")
                if r["decision"]["selected"]=="quadratic":
                    if r["old_peaks"]!=r["new_peaks"] or any(r["scores"][f"new_{n}"]!=r["scores"][f"old_{n}"] for n in SEEDS):
                        raise ValueError("Fallback changed prediction")
            packets.append(p)
    tex = json.loads((OUT/"textures.json").read_text())
    labels = [(r["name"],r["sigma"]) for r in tex["rows"]]
    if tex["protocol"]!=signature or labels!=[(name,sigma) for name in [*TEXTURES,"intentional_grating"] for sigma in (0,25)]:
        raise ValueError("Incomplete texture panel")
    return spec,packets,tex["rows"]


def bootstrap_indices(scenes):
    rng = np.random.default_rng(930751)
    cats = np.array([s["category"] for s in scenes])
    samples = []
    for cat in np.unique(cats):
        group = np.flatnonzero(cats==cat)
        samples.append(rng.choice(group,(10000,len(group)),replace=True))
    return np.column_stack(samples)


def paired(delta,indices):
    scene = delta.mean(axis=(1,2))
    ci = np.percentile(scene[indices].mean(axis=1),[2.5,97.5])
    return dict(mean=float(scene.mean()),ci95=ci.tolist(),by_seed=delta.mean(axis=(0,1)).tolist(),
                by_scene=scene.tolist(),positive=int((scene>0).sum()),wins=int((scene>.1).sum()),
                losses=int((scene<-.1).sum()))


def cubic_errors(rows):
    estimates = []
    for r in rows:
        for pair in r["new_match"]["errors"]:
            truth = r["truth"][pair["truth_index"]]
            est = r["new_peaks"][pair["peak_index"]]
            sign = 1 if est["ky"]*truth["ky"] + est["kx"]*truth["kx"]>=0 else -1
            estimates.append([abs(sign*est.get(k,0)-truth[k]) for k in KEYS[5:]])
    if not estimates:
        return dict(matches=0,mae=None)
    return dict(matches=len(estimates),mae=float(np.mean(estimates)),
                mae_by_term=dict(zip(KEYS[5:],np.mean(estimates,axis=0).tolist())))


def summarize_group(rows,n,indices):
    psnr = {}
    means = {}
    for method in ("input","old_front","new_front","B","old","new","released"):
        keys = [f"{method}_{s}" for s in SEEDS] if method in ("B","old","new") else [method]
        means[method] = {metric:float(np.mean([r["scores"][k][metric] for r in rows for k in keys]))
                         for metric in ("psnr","ssim")}
        psnr[method] = np.array([[r["scores"][k]["psnr"] for k in keys] for r in rows]).reshape(n,-1,len(keys))
    diffs = {k:paired(psnr["new"]-psnr[k],indices) for k in ("old","B","released")}
    # The public CLI uses one checkpoint (511), so also evaluate that exact deployment comparison.
    diffs["released_cli"] = paired(psnr["new"][:,:,:1]-psnr["released"],indices)
    detection = {v:{k:sum(r[v][k] for r in rows) for k in ("expected","detected","matched")} for v in ("old_match","new_match")}
    return dict(observations=len(rows),means=means,difference=diffs,detection=detection,cubic_errors=cubic_errors(rows),
                selected_cubic=sum(r["decision"]["selected"]=="cubic" for r in rows),
                mean_removed_8bit=255*float(np.mean([r["new_removed_rms"] for r in rows])),
                max_removed_8bit=255*max(r["new_removed_rms"] for r in rows),
                observations_with_removal=sum(r["new_removed_rms"]>1/255 for r in rows),
                median_old_front_seconds=float(np.median([r["old_seconds"] for r in rows])),
                median_new_front_seconds=float(np.median([r["old_seconds"]+r["extra_seconds"] for r in rows])),
                median_extra_seconds=float(np.median([r["extra_seconds"] for r in rows])))


def analyze():
    spec,packets,textures = records()
    indices = bootstrap_indices(spec["scenes"])
    subsets = {"cubic":("CF","CV"),"quadratic":("QF","QV"),"none":("none",),
               **{k:(k,) for k in CONDITIONS[1:]}}
    groups = {}
    for label,cells in subsets.items():
        rows = [p["rows"][cell] for p in packets for cell in cells]
        groups[label] = summarize_group(rows,len(spec["scenes"]),indices)
    controls = []
    for t in textures:
        score = t["scores"]
        controls.append(dict(name=t["name"],sigma=t["sigma"],selected=t["decision"]["selected"],
                             old_removed_8bit=255*t["old_removed_rms"],new_removed_8bit=255*t["new_removed_rms"],
                             old_detected=t["old_match"]["detected"],new_detected=t["new_match"]["detected"],
                             old_psnr=float(np.mean([score[f"old_{s}"]["psnr"] for s in SEEDS])),
                             new_psnr=float(np.mean([score[f"new_{s}"]["psnr"] for s in SEEDS])),
                             B_psnr=float(np.mean([score[f"B_{s}"]["psnr"] for s in SEEDS]))))
    cubic = groups["cubic"]["difference"]
    rules = dict(primary=cubic["old"]["mean"]>=.5 and cubic["old"]["ci95"][0]>0,
                 vs_raw=cubic["B"]["ci95"][0]>0,
                 quadratic_noninferior=groups["quadratic"]["difference"]["old"]["ci95"][0]>-.2,
                 no_stripe_noninferior=groups["none"]["difference"]["old"]["ci95"][0]>-.2,
                 absolute_texture_guard=all(c["new_removed_8bit"]<=1 for c in controls if c["name"] in TEXTURES))
    result = dict(protocol=digest(OUT/"protocol.json"),scene_count=len(spec["scenes"]),observations=len(packets)*len(CONDITIONS),
                  groups=groups,controls=controls,decision=rules)
    write_json(OUT/"summary.json",result)
    print("Cubic vs quadratic D:",cubic["old"]["mean"],cubic["old"]["ci95"],"gates",rules,flush=True)


if __name__=="__main__":
    analyze()
