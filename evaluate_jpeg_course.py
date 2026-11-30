"""Frozen synthetic JPEG stress test and observation-only phase diagnostics."""
import argparse
import json
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
from pathlib import Path
import sysconfig

import numpy as np
import torch
from PIL import Image

from benchmark_final import bootstrap, matching
from benchmark_refined import digest, metrics, resize
from censored_restoration import refine_censored
from demo_restoration import save
from jpeg_restoration import ROOT, RUN, VARIANTS, features, load_model, predict, tensor_features
from joint_spectral import estimate_interference_joint
from phase_candidate import refine_phase
from restoration import Restorer
from review_scene_transfer import phase_filtered, verify_sources
from tiny_cnn import CourseRestorer
from train_jpeg_course import encode, observe, write_json


SOURCES = ["sklearn/datasets/images/china.jpg", "sklearn/datasets/images/flower.jpg",
           "matplotlib/mpl-data/sample_data/grace_hopper.jpg", "skimage/data/motorcycle_left.png",
           "skimage/data/hubble_deep_field.jpg", "skimage/data/retina.jpg"]
SITE = Path(sysconfig.get_path("purelib"))
EVAL = RUN / "evaluation"
CONDITIONS = [(55,2,True), (85,2,True), (75,0,True), (75,2,False)]


def freeze():
    verify_sources()
    selected = json.loads((RUN/"selection.json").read_text())
    scripts = ["jpeg_restoration.py", "train_jpeg_course.py", "phase_candidate.py", "evaluate_jpeg_course.py",
               "review_scene_transfer.py"]
    protocol = dict(images={s:digest(SITE/s) for s in SOURCES}, seed_base=261124,
                    seed_formula="base + 101*index + repeat", sigma_before_clip=[25,50], jpeg=CONDITIONS,
                    count=48, cnn=selected["selected"], models=selected["checkpoint_hashes"],
                    old_protocol=digest(ROOT/"results/extreme/frozen_protocol.json"),
                    scripts={s:digest(ROOT/s) for s in scripts}, phase_cases="38 exposed and 12 new uncompressed",
                    validation="30 training scenes, 10 validation scenes, 3 matched variants; select by mean RGB PSNR")
    for v in VARIANTS:
        assert protocol["models"][v] == digest(RUN/(v+".pt"))
    EVAL.mkdir(parents=True,exist_ok=True)
    path = EVAL/"protocol.json"
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(protocol)), "Protocol changed"
    else:
        write_json(path,protocol)
    return protocol


def audit_scenes():
    prior = [*ROOT.glob("*.png"), *(ROOT/"data").rglob("*.png"),
             *[SITE/"skimage/data"/name for name in ("astronaut.png","coffee.png","chelsea.png","rocket.jpg")]]
    def thumbnail(path):
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB").resize((32,32),Image.Resampling.BOX),dtype=float)/255
    earlier = np.stack([thumbnail(p) for p in prior])
    checks = {}
    for s in SOURCES:
        candidate = thumbnail(SITE/s)
        delta = np.abs(earlier-candidate).mean(axis=(1,2,3))
        nearest = int(np.argmin(delta))
        checks[s] = dict(closest=prior[nearest].name, mean_thumbnail_rgb_error=float(delta[nearest]))
        if delta[nearest] < .015:
            raise ValueError("Possible overlap: " + s)
    write_json(EVAL/"source_check.json",dict(local_references=len(prior), checks=checks,
               limitation="Thumbnail comparison of available local source images; crops and public model training sets unaudited."))


def phase_measure(obs, clean, filtered, peaks, truth, drunet, baseline):
    new_filtered, new_peaks, info = refine_phase(obs, filtered, peaks)
    after = baseline
    if info["accepted"]:
        output, _ = refine_censored(obs, new_filtered, new_peaks, drunet.denoise)
        after = metrics(output, clean)
    return dict(decision=info, metrics={"baseline":baseline,"candidate":after},
                before=matching(truth,peaks), after=matching(truth,new_peaks))


def evaluate(index, repeat, protocol):
    name = Path(SOURCES[index]).stem
    clean = resize(SITE/SOURCES[index])
    seed = protocol["seed_base"]+101*index+repeat
    backends = {"V3_Course":CourseRestorer(), "V3_DRUNet":Restorer(device="cpu",threads=4)}
    models = {v:load_model(v) for v in VARIANTS}
    rows = []
    for quality, sampling, stripes in CONDITIONS:
        obs, meta = observe(clean,seed,index,repeat,stripes)
        decoded, data = encode(obs,quality,sampling)
        filtered, peaks = estimate_interference_joint(decoded)
        tensor = tensor_features(features(decoded,filtered))
        outputs = {v:predict(models[v],tensor,v) for v in VARIANTS}
        winner = protocol["cnn"]
        bypass = tensor_features(features(decoded, decoded))
        outputs["selected_without_DSP"] = predict(models[winner], bypass, winner)
        for label, model in backends.items():
            outputs[label], _ = refine_censored(decoded,filtered,peaks,model.denoise)
        scores = {n:metrics(a, clean) for n,a in outputs.items()}
        scores["input"] = metrics(decoded,clean)
        rows.append(dict(image=name, seed=seed, repeat=repeat, quality=quality, subsampling=sampling,
                         stripes=stripes, metrics=scores, matching=matching(meta["truth"],peaks)))
        if repeat == 0 and quality == 55:
            dest = EVAL/name
            dest.mkdir(exist_ok=True)
            (dest/"input.jpg").write_bytes(data)
            for label, a in (("reference",clean), ("v3_course",outputs["V3_Course"]),
                             ("v3_drunet",outputs["V3_DRUNet"]), ("new",outputs[protocol["cnn"]])):
                save(dest/(label+".png"), a)
    obs,meta = observe(clean,seed,index,repeat,True)
    filtered,peaks = estimate_interference_joint(obs)
    base, _ = refine_censored(obs,filtered,peaks,backends["V3_DRUNet"].denoise)
    phase = phase_measure(obs,clean,filtered,peaks,meta["truth"],backends["V3_DRUNet"],metrics(base,clean))
    write_json(EVAL/f"scene_{index}_{repeat}.json", dict(jpeg=rows,phase=dict(image=name,seed=seed,**phase)))
    print(name, repeat, [round(r["metrics"][protocol["cnn"]]["psnr"],2) for r in rows], flush=True)


def regress(start, stop):
    old = json.loads((ROOT/"results/extreme/verification_metrics.json").read_text())
    rows = [r for r in old if r["mode"]=="clipped_close"]
    drunet = Restorer(device="cpu",threads=4)
    for idx in range(start,stop):
        r = rows[idx]
        obs = np.load(ROOT/"results/extreme"/r["artifacts"]/"observation.npy")
        filtered = phase_filtered(obs,r["peaks"])
        clean = resize(ROOT/"data/final_kodak"/r["image"])
        result = phase_measure(obs,clean,filtered,r["peaks"],r["truth"],drunet,r["metrics"]["Optimized_DRUNet"])
        write_json(EVAL/f"reg_{idx:02}.json", dict(image=r["image"],seed=r["seed"],**result))
        print(idx,r["image"],result["decision"]["accepted"],flush=True)


def summarize(protocol):
    all_rows, phases = [], []
    for i in range(len(SOURCES)):
        for r in range(2):
            case = json.loads((EVAL/f"scene_{i}_{r}.json").read_text())
            all_rows.extend(case["jpeg"])
            phases.append(case["phase"])
    assert len({(r["image"],r["repeat"],r["quality"],r["subsampling"],r["stripes"]) for r in all_rows}) == 48
    groups = {}
    for condition in ["all", "stripes420", "stripes444", "gaussian420", "Q55", "Q85"]:
        rows = [r for r in all_rows if {"all":True,"stripes420":r["stripes"] and r["subsampling"]==2,
                "stripes444":r["stripes"] and r["subsampling"]==0, "gaussian420":not r["stripes"],
                "Q55":r["quality"]==55,"Q85":r["quality"]==85}[condition]]
        groups[condition] = dict(n=len(rows),means={
            model:{metric:float(np.mean([r["metrics"][model][metric] for r in rows])) for metric in ("psnr","ssim")}
            for model in rows[0]["metrics"]}, paired_course=bootstrap(rows,protocol["cnn"],"V3_Course"),
            paired_drunet=bootstrap(rows,protocol["cnn"],"V3_DRUNet"))
    archived=[json.loads((EVAL/f"reg_{i:02}.json").read_text()) for i in range(38)]
    phase = {}
    for label,subset in (("exposed",archived),("new_scenes",phases)):
        phase[label] = dict(n=len(subset),accepted=sum(r["decision"]["accepted"] for r in subset),
                            paired=bootstrap(subset,"candidate","baseline"))
    write_json(EVAL/"summary.json",dict(selected=protocol["cnn"],jpeg=groups,phase=phase))
    print(json.dumps({"jpeg":groups["all"],"phase":phase},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["freeze","scene","regress","summary"])
    parser.add_argument("numbers",type=int,nargs="*")
    args=parser.parse_args()
    torch.set_num_threads(4)
    protocol=freeze()
    if args.stage=="freeze":
        audit_scenes()
    elif args.stage=="scene":
        index, repeat=args.numbers
        assert 0<=index<6 and repeat in (0,1)
        evaluate(index,repeat,protocol)
    elif args.stage=="regress":
        start,stop=args.numbers
        assert 0<=start<stop<=38
        regress(start,stop)
    elif args.stage=="summary":
        summarize(protocol)
