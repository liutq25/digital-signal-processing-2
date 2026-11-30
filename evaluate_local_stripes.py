"""Select the residual correction on validation images and check new noise draws."""
import os
os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from benchmark_final import bootstrap, matching
from benchmark_refined import digest, metrics, resize
from censored_restoration import refine_censored
from evaluate_jpeg_course import EVAL, SITE, SOURCES, freeze
from jpeg_local import residual_stripes, correct
from jpeg_restoration import RUN, ROOT, features, load_model, predict, tensor_features
from joint_spectral import estimate_interference_joint
from tiny_cnn import CourseRestorer
from demo_restoration import save
from train_jpeg_course import cache_path, encode, observe, write_json

TEST = SOURCES + ["skimage/data/ihc.png","skimage/data/brick.png","skimage/data/camera.png"]
DEST = RUN/"local_test"
RULE = RUN/"local_rule.json"
POLICIES = [("rgb",0.)] + [(m,s) for m in ("rgb","chroma") for s in (.5,1.)]


def baseline(model,variant,decoded):
    filtered,peaks=estimate_interference_joint(decoded)
    base=predict(model,tensor_features(features(decoded,filtered)),variant)
    return base,residual_stripes(base,peaks),peaks,filtered


def select(model, variant):
    rows = []
    for i in range(30,40):
        clean=resize(ROOT/f"data/test_clean/{i:04}.png")
        for j in range(2):
            with np.load(cache_path(i,j)) as case:
                obs=case["decoded"].astype("float32")/255
            base,residual,peaks,_=baseline(model,variant,obs)
            scores=[metrics(correct(base,residual,m,s),clean)["psnr"] for m,s in POLICIES]
            rows.append(dict(image=i,draw=j,scores=scores,peaks=len(peaks)))
    means=np.mean([r["scores"] for r in rows],axis=0)
    mode,strength=POLICIES[int(np.argmax(means))]
    rule=dict(selected=dict(mode=mode,strength=strength),policies=POLICIES,means=means.tolist(),
              rows=rows,model_sha256=digest(RUN/(variant+".pt")), new_seed_base=271124,
              sources={s:digest(SITE/s) for s in TEST}, script_sha256=digest(Path(__file__)),
              correction_sha256=digest(ROOT/"jpeg_local.py"),
              scope="First six identities previously exposed; last three supplementary source images. "
                    "Two new seeds per scene, each tested with and without added periodic interference at Q65 4:2:0.")
    if RULE.exists():
        assert json.loads(RULE.read_text())==json.loads(json.dumps(rule))
    else:
        write_json(RULE,rule)
    print(rule["selected"],means,flush=True)


def evaluate(model,variant,index,rule):
    source=TEST[index]
    clean=resize(SITE/source)
    assert digest(SITE/source)==rule["sources"][source]
    # Compare same reference and noise with and without periodic interference.
    rows=[]
    course=CourseRestorer()
    for repeat in (0,1):
        seed=rule["new_seed_base"]+101*index+repeat
        for stripes in (True,False):
            obs,meta=observe(clean,seed,index,repeat,stripes)
            decoded,bitstream=encode(obs,65,2)
            base,residual,peaks,filtered=baseline(model,variant,decoded)
            new=correct(base,residual,**rule["selected"])
            old,_=refine_censored(decoded,filtered,peaks,course.denoise)
            if index==0 and repeat==0 and stripes:
                example=DEST/"example"
                example.mkdir(exist_ok=True)
                (example/"input.jpg").write_bytes(bitstream)
                for label,a in (("reference",clean),("v3",old),("adapted",base),("local",new)):
                    save(example/(label+".png"),a)
            rows.append(dict(image=Path(source).stem,seed=seed,stripes=stripes,repeat=repeat,
                             matching=matching(meta["truth"],peaks), metrics={key:metrics(a,clean)
                             for key,a in (("base",base),("local",new),("V3_Course",old))}))
    write_json(DEST/f"case_{index}.json",rows)
    print(source,[round(r["metrics"]["local"]["psnr"]-r["metrics"]["base"]["psnr"],3) for r in rows],flush=True)


def summary():
    rows=[r for i in range(len(TEST)) for r in json.loads((DEST/f"case_{i}.json").read_text())]
    assert len({(r["image"],r["seed"],r["stripes"]) for r in rows})==36
    new={Path(s).stem for s in TEST[6:]}
    groups={}
    for label,predicate in [("all",lambda r:True),("stripes",lambda r:r["stripes"]),
                            ("control",lambda r:not r["stripes"]),("extra_scenes",lambda r:r["image"] in new)]:
        group=[r for r in rows if predicate(r)]
        groups[label]=dict(n=len(group), paired_base=bootstrap(group,"local","base"),
                           paired_v3=bootstrap(group,"local","V3_Course"),
                           means={k:{m:float(np.mean([r["metrics"][k][m] for r in group])) for m in ("psnr","ssim")}
                                  for k in ("local","base","V3_Course")},
                           detected=sum(r["matching"]["detected"] for r in group))
    write_json(DEST/"summary.json",groups)
    print(json.dumps(groups["stripes"],indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["select","test","summary"])
    p.add_argument("indices",type=int,nargs="*")
    args=p.parse_args()
    torch.set_num_threads(4)
    variant=freeze()["cnn"]
    DEST.mkdir(exist_ok=True)
    if args.stage=="select":
        select(load_model(variant),variant)
    else:
        rule=json.loads(RULE.read_text())
        assert digest(Path(__file__))==rule["script_sha256"] and digest(ROOT/"jpeg_local.py")==rule["correction_sha256"]
        if args.stage=="test":
            model=load_model(variant)
            for i in args.indices:
                assert 0<=i<len(TEST)
                evaluate(model,variant,i,rule)
        else:
            summary()
