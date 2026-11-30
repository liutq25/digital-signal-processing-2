"""Paired scene-level analysis of the pre-specified synthetic experiment."""
from itertools import product
import json
import numpy as np
from factorial_train import ARMS, OUT, SEEDS
from factorial_protocol import lock
from benchmark_refined import digest
from train_jpeg_course import write_json


def read_all():
    protocol=lock()
    signature=digest(OUT/"frozen_weights.json")
    rows=[]
    for scene in protocol["scenes"]:
        for draw in range(3):
            packet=json.loads((OUT/"cases"/f'{scene["id"]:02}_{draw}.json').read_text())
            expected=set(product((25,50),(False,True),(55,85),(0,2))) if draw<2 else {(25,True,75,2)}
            data=packet["rows"]
            actual={(r["sigma"],r["stripes"],r["quality"],r["sampling"]) for r in data}
            if packet["signature"]!=signature or actual!=expected or len(data)!=len(expected):
                raise RuntimeError("Incomplete paired design")
            for r in data:
                if (r["scene"],r["draw"],r["stress"])!=(scene["id"],draw,draw==2):
                    raise RuntimeError("Incorrect case index")
                for arm,seed in product(ARMS,SEEDS):
                    if not np.isfinite(list(r["scores"][f"{arm}_{seed}"].values())).all():
                        raise RuntimeError("Nonfinite model score")
            rows.extend(data)
    return rows


def scene_interval(values):
    rng=np.random.default_rng(71124)
    values=np.array(values)
    if values.shape!=(30,):
        raise ValueError("Expected one equally weighted value per scene")
    samples=np.column_stack([rng.choice(part,(10000,len(part)),replace=True) for part in np.split(values,2)])
    return np.percentile(samples.mean(axis=1),[2.5,97.5]).tolist()


def analyze(rows):
    scene_ids=sorted({r["scene"] for r in rows})
    report=dict(observations=len(rows),scenes=len(scene_ids))
    per_scene={}; means={}
    for arm in (*ARMS,"input","joint_only","bins_only"):
        keys=[f"{arm}_{s}" for s in SEEDS] if arm in ARMS else [arm]
        means[arm]={metric:float(np.mean([r["scores"][k][metric] for r in rows for k in keys]))
                    for metric in ("psnr","ssim","y_rmse","cbcr_rmse")}
        per_scene[arm]=np.array([[np.mean([r["scores"][k]["psnr"] for r in rows if r["scene"]==i])
                                  for k in keys] for i in scene_ids])
    contrasts={}
    for label,delta in [("D-B",per_scene["D"]-per_scene["B"]),("D-C",per_scene["D"]-per_scene["C"]),
                        ("B-A",per_scene["B"]-per_scene["A"]),("D-E",per_scene["D"]-per_scene["E"]),
                        ("interaction",(per_scene["D"]-per_scene["C"])-(per_scene["B"]-per_scene["A"]))]:
        gains=delta.mean(axis=1)
        contrasts[label]=dict(mean=float(gains.mean()),ci95=scene_interval(gains),by_seed=delta.mean(axis=0).tolist(),
                              by_scene=gains.tolist(),min_scene=float(gains.min()),max_scene=float(gains.max()),
                              wins=int(sum(gains>.1)),losses=int(sum(gains<-.1)))
    report.update(means=means,contrasts=contrasts,expected=sum(r["detection"]["expected"] for r in rows),
                  detected=sum(r["detection"]["detected"] for r in rows),matched=sum(r["detection"]["matched"] for r in rows),
                  positive_observations=sum(r["detection"]["detected"]>0 for r in rows))
    return report


def main():
    data=read_all()
    main_rows=[r for r in data if not r["stress"]]
    stripes=[r for r in main_rows if r["stripes"]]
    controls=[r for r in main_rows if not r["stripes"]]
    summary={k:analyze(rows) for k,rows in (("primary",stripes),("control",controls),
                                            ("stress",[r for r in data if r["stress"]]),("all_standard",main_rows))}
    summary["primary_cells"]={}
    for sig,q,sub in product((25,50),(55,85),(0,2)):
        group=[r for r in stripes if (r["sigma"],r["quality"],r["sampling"])==(sig,q,sub)]
        res=analyze(group)
        summary["primary_cells"][f"{sig}_{q}_{sub}"]=dict(n=len(group),psnr={k:v["psnr"] for k,v in res["means"].items()},
                                                          paired=res["contrasts"]["D-B"]["mean"])
    primary=summary["primary"]["contrasts"]["D-B"]
    control=summary["control"]["contrasts"]["D-B"]
    summary["decision"]=dict(primary_pass=primary["mean"]>=.3 and primary["ci95"][0]>0,
                             control_pass=control["ci95"][0]>-.2)
    def difference(row):
        return float(np.mean([row["scores"][f"D_{s}"]["psnr"]-row["scores"][f"B_{s}"]["psnr"] for s in SEEDS]))
    worst=min(controls,key=difference)
    order=np.argsort(primary["by_scene"]).tolist()
    summary["display"]=dict(worst=order[0],median_lower=order[14],best=order[-1],
                            worst_control={k:worst[k] for k in ("scene","draw","sigma","quality","sampling")},
                            worst_control_gain=difference(worst))
    write_json(OUT/"summary.json",summary)
    print("Primary",primary["mean"],primary["ci95"],"control",control["mean"],control["ci95"],summary["decision"])


if __name__=="__main__":
    main()
