"""Select on historical validation scenes, then score the independent strength-matching test."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import cv2
import numpy as np
from PIL import Image
import torch
from threadpoolctl import threadpool_limits

from compare_esdnet_captures import measure as measure_capture
from evaluate_moire_ablation import (OLD_PHOTOS, evaluation_lock as original_evaluation_lock,
                                     inputs as screen_inputs, pixel_hash, scores)
from factorial_infer import load_arm
from fetch_paired_moire import digest, pin, write_json
from fit_moire_strength import (ARMS, NEW, OLD, OLD_OUT, OUT, SEEDS, WEIGHTS,
                                load_models, read, training_lock, weights_info)
from prepare_moire_strength import DATA, DESIGN, PREVIOUS, ROOT, fresh_test
from restore_photo import SRGB_BYTES
from review_ui_moire import CASES, gradients
from train_moire_ablation import (frequency_input, native_srgb, observed_features, predict,
                                  psnr8, read_real, sigma)


def scoring_plan():
    path = OUT/"scoring_plan.json"
    old, _ = original_evaluation_lock()
    pin(path,dict(design_sha256=digest(DESIGN), code_sha256=digest(Path(__file__)),
                  selection_code_sha256=digest(ROOT/"prepare_moire_strength.py"),
                  previous_scoring=digest(ROOT/"evaluate_moire_ablation.py"), previous_lock=old,
                  previous_selection=digest(OLD_OUT/"selection.json"),
                  capture_geometry=digest(OLD_PHOTOS/"summary.json"),
                  endpoints="Predefined in design.json. Training-only PSNR calibration; ordinary raw or FFT inference on every evaluation input."))
    return digest(path)


def source_lock():
    return dict(training_lock=training_lock(),scoring_plan=scoring_plan(),
                weights={str(s):digest(WEIGHTS/f"seed_{s}.json") for s in SEEDS},
                training_matching=digest(OUT/"matching.json"), replay=digest(WEIGHTS/"anchor_replay.json"))


def validation(models,stamp):
    earlier = read(OLD_OUT/"selection.json")
    scenes = read(PREVIOUS/"uhdm.json")["splits"]["val"]
    if list(scenes)!=earlier["validation_ids"] or len(scenes)!=28:
        raise ValueError("Validation content differs")
    rows = {}
    for i,(key,pair) in enumerate(scenes.items(),1):
        filename = key.replace("/","-")+".json"
        path, old_path = OUT/"validation"/filename, OLD_OUT/"validation"/filename
        prior = read(old_path)
        if (prior["source"]["weight_manifests"]!=earlier["weight_manifests"] or prior["id"]!=key or
                prior["source"]["training_lock_sha256"]!=earlier["training_lock_sha256"]):
            raise ValueError("Previous validation score provenance mismatch")
        if not path.exists():
            image,gt,_ = read_real(pair)
            features = observed_features(image)
            values = {arm:prior["scores"][k] for arm,k in OLD.items()}
            for arm in NEW:
                f = features[arm.rsplit("_",1)[1]]
                values[arm] = {str(seed):psnr8(predict(models[arm,seed],f),gt) for seed in SEEDS}
            if i==1:
                for arm in OLD:
                    score = psnr8(predict(models[arm,511],features[arm.rsplit("_",1)[1]]),gt)
                    if abs(score-values[arm]["511"])>1e-8:
                        raise ValueError("Historical validation anchor cannot be reproduced")
            write_json(path,dict(id=key,stamp=stamp,previous_sha256=digest(old_path),scores=values))
        row = read(path)
        if row["stamp"]!=stamp or row["id"]!=key or row["previous_sha256"]!=digest(old_path):
            raise ValueError("Cached validation score differs")
        rows[key] = row["scores"]
        if i%7==0:
            print("Validation",i,"/",len(scenes),flush=True)
    means = {arm:float(np.mean([row[arm][str(s)] for row in rows.values() for s in SEEDS])) for arm in ARMS}
    winner = sorted(ARMS,key=lambda k:(-means[k],k))[0]
    path,hashed = weights_info(winner,511)
    choice = dict(stamp=stamp,selected=winner,deployment_seed=511,weights_path=path.relative_to(ROOT).as_posix(),
                  weights_sha256=hashed,validation_psnr=means,ids=list(scenes))
    pin(OUT/"selection.json",choice)
    print("Validation-only selection",winner,means[winner],flush=True)
    return choice


def case_stamp(choice):
    manifest = fresh_test()
    if choice!=read(OUT/"selection.json"):
        raise ValueError("Validation winner must be locked before test scoring")
    path = OUT/"evaluation_lock.json"
    pin(path,dict(scoring_plan=scoring_plan(),selection_sha256=digest(OUT/"selection.json"),
                  test_sha256=digest(DATA/"test_manifest.json"),candidate_sha256=manifest["order_sha256"]))
    return digest(path)


def real_test(records,models,stamp):
    base = load_arm("B",511)
    for i,(key,pair) in enumerate(records.items(),1):
        path = OUT/"test"/key/"scores.json"
        if not path.exists():
            rgb,gt,box = read_real(pair)
            gt_float = gt.astype(np.float32)/255
            edge = gradients(gt)>=12
            feats = observed_features(rgb)
            def score(image):
                return scores(image,gt,gt_float,edge,"uhdm")
            baselines = dict(input=score(rgb),B_511=score(predict(base,feats["raw"])))
            results = {}
            for arm in ARMS:
                f = feats[arm.rsplit("_",1)[1]]
                results[arm] = {str(s):score(predict(models[arm,s],f)) for s in SEEDS}
            write_json(path,dict(id=key,stamp=stamp,crop=list(box),target_hash=pixel_hash(gt),
                                 edge_pixels=int(edge.sum()),baselines=baselines,arms=results))
        row = read(path)
        if row["stamp"]!=stamp or row["id"]!=key or set(row["arms"])!=set(ARMS):
            raise ValueError("Stale test result")
        if i%6==0:
            print("Fresh UHDM",i,"/",len(records),flush=True)


def diagnostic_arms(choice):
    return list(dict.fromkeys([arm for arm in ARMS if arm.endswith("_fft")]+[choice["selected"]]))


def reused_ui(models,choice,stamp):
    panel = read(PREVIOUS/"sources.json")["ui"]
    original_signature = digest(OLD_OUT/"evaluation_lock.json")
    methods = diagnostic_arms(choice)
    for domain in ("ui","clean_ui"):
        for i,(key,scene) in enumerate(panel.items(),1):
            path = OUT/"controls"/domain/(key+".json")
            old_file = OLD_OUT/"test"/domain/key/"scores.json"
            old = read(old_file)
            if old["id"]!=key or old["domain"]!=domain or old["evaluation_sha256"]!=original_signature:
                raise ValueError("Wrong historical screen control")
            if not path.exists():
                rgb,gt,box = screen_inputs(domain,scene)
                if (old["target_pixel_sha256"]!=pixel_hash(gt) or old["baselines"]["input"]["pixel_sha256"]!=pixel_hash(rgb)
                        or old["crop"]!=list(box)):
                    raise ValueError("Screen control rasters differ")
                feat, gt_float, edge = observed_features(rgb), gt.astype(np.float32)/255, gradients(gt)>=12
                values = {k:old["baselines"][k] for k in ("input","bounded_ui")}
                for arm in methods:
                    f = feat[arm.rsplit("_",1)[1]]
                    if arm in OLD:
                        values[arm] = old["arms"][OLD[arm]]["511"]
                        if i==1 and pixel_hash(predict(models[arm,511],f))!=values[arm]["pixel_sha256"]:
                            raise ValueError("Frozen UI anchor differs")
                    else:
                        values[arm] = scores(predict(models[arm,511],f),gt,gt_float,edge,domain)
                write_json(path,dict(id=key,domain=domain,stamp=stamp,old_sha256=digest(old_file),scores=values))
            row=read(path)
            if row["stamp"]!=stamp or row["old_sha256"]!=digest(old_file) or row["id"]!=key:
                raise ValueError("Stale screen control score")
            if i%8==0:
                print("Reused control",domain,i,"/",len(panel),flush=True)


def captures(models,choice,stamp):
    records = read(OLD_PHOTOS/"summary.json")["rows"]
    results={}
    for key,rec in records.items():
        source = ROOT/"results/photo_cases/inputs"/CASES[key]["source"]
        if digest(source)!=rec["input_sha256"]:
            raise ValueError("Classroom capture changed")
        image,_ = native_srgb(source,central=False)
        a,d,c,e = rec["context"]
        x,y,r,b = rec["detail"]
        features = observed_features(image[d:e,a:c])
        observed = image[y:b,x:r]
        folder = OUT/"captures"/key
        folder.mkdir(parents=True,exist_ok=True)
        values={}
        for name,method in (("input","input"),("bounded_ui","screen")):
            original=OLD_PHOTOS/key/(method+".png")
            if digest(original)!=rec["outputs_sha256"][method]:
                raise ValueError("Earlier capture changed")
            with Image.open(original) as im:
                arr=np.array(im)
            if method=="input" and not np.array_equal(observed,arr):
                raise ValueError("Classroom control context differs")
            values[name]=measure_capture(observed,arr,rec["flat_boxes_local"],rec["text_boxes_local"])
        hashes={}
        for arm in diagnostic_arms(choice):
            predicted=predict(models[arm,511],features[arm.rsplit("_",1)[1]])[y-d:b-d,x-a:r-a]
            path=folder/(arm+".png")
            Image.fromarray(predicted).save(path)
            values[arm]=measure_capture(observed,predicted,rec["flat_boxes_local"],rec["text_boxes_local"])
            hashes[arm]=pixel_hash(predicted)
        results[key]=dict(input_sha256=rec["input_sha256"],context=rec["context"],detail=rec["detail"],
                          figure=rec["figure_box_local"],measurements=values,output_pixel_hashes=hashes)
    write_json(OUT/"captures"/"summary.json",dict(stamp=stamp,rows=results))


def restore(source, destination):
    choice=read(OUT/"selection.json")
    path,expected=weights_info(choice["selected"],choice["deployment_seed"])
    if expected!=choice["weights_sha256"] or destination.suffix.lower()!=".png" or source.resolve()==destination.resolve():
        raise ValueError("Check the selected weights and give the restored image a distinct PNG filename")
    rgb,_=native_srgb(source,central=False)
    if min(rgb.shape[:2])<2:
        raise ValueError("The Haar estimate needs at least two pixels on each axis")
    net=load_arm("B",511)
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
    image=frequency_input(rgb) if choice["selected"].endswith("_fft") else rgb
    out=predict(net,(image,sigma(image)))
    destination.parent.mkdir(parents=True,exist_ok=True)
    temp=destination.with_suffix(".part")
    Image.fromarray(out).save(temp,format="PNG",icc_profile=SRGB_BYTES)
    temp.replace(destination)


def assess():
    stamp=source_lock()
    models=load_models()
    choice=validation(models,stamp)
    stamp=case_stamp(choice)
    real_test(fresh_test()["pairs"],models,stamp)
    reused_ui(models,choice,stamp)
    captures(models,choice,stamp)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    sub.add_parser("register")
    sub.add_parser("assess")
    infer=sub.add_parser("restore")
    infer.add_argument("--input",type=Path,required=True)
    infer.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    with torch.inference_mode(), threadpool_limits(limits=1,user_api="blas"):
        if args.action=="register":
            print("Scoring protocol",scoring_plan(),flush=True)
        elif args.action=="restore":
            restore(args.input,args.output)
        else:
            assess()
