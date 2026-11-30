"""Evaluate the locked course-model ablation on fresh paired images and clean controls."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import cv2
import numpy as np
from PIL import Image
import torch
from threadpoolctl import threadpool_limits

from compare_esdnet_captures import measure as capture_measure
from compare_paired_esdnet import PUBLIC, RESULT
from evaluate_paired_moire import lock_evaluation
from factorial_infer import load_arm
from fetch_paired_moire import digest, pin, write_json
from prepare_screen_pairs import contaminate
from restore_photo import restore_screen_moire
from review_ui_moire import CASES, gradients, pixels
from third_party.esdnet.nets import my_model
from train_moire_ablation import (ARMS, DATA, OUT, ROOT, SEEDS, WEIGHTS, center_box, checked, load_fits,
                                  lock_fit, native_srgb, observed_features, predict, read_real, sources)
from utils.metrics import calculate_ssim


OLD_PHOTOS=ROOT/"results/paired_moire/user_captures"


def register_scores():
    path=OUT/"scoring_plan.json"
    pin(path,dict(design_sha256=digest(DATA/"design.json"),scorer_sha256=digest(Path(__file__)),
                  metrics_sha256=digest(ROOT/"utils/metrics.py"),
                  source_sha256=digest(DATA/"sources.json"),
                  primary="real_fft minus synthetic_fft, paired by UHDM scene then averaged over the three schedules",
                  color="Per-scene RGB mean bias RMSE and spatially centered RGB RMSE versus the reference",
                  clean="Absolute RGB and edge error, fraction changed by >=5 levels, exact pass-through"))
    return digest(path)


def evaluation_lock():
    choice=json.loads((OUT/"selection.json").read_bytes())
    manifests={str(s):digest(WEIGHTS/f"seed_{s}.json") for s in SEEDS}
    if choice["training_lock_sha256"]!=lock_fit() or choice["weight_manifests"]!=manifests:
        raise ValueError("Selection was not produced by these fits")
    public=json.loads((PUBLIC/"sources.json").read_bytes())
    if any(digest(PUBLIC/name)!=s["sha256"] for name,s in public["files"].items()):
        raise ValueError("External comparator changed")
    old=lock_evaluation()
    release=json.loads((RESULT/"protocol.json").read_bytes())
    if old!=release["course_evaluation_lock_sha256"] or release["source_sha256"]!=digest(PUBLIC/"sources.json"):
        raise ValueError("Earlier baselines disagree with their published experiment")
    path=OUT/"evaluation_lock.json"
    pin(path,dict(scoring_plan_sha256=register_scores(),selection_sha256=digest(OUT/"selection.json"),train_lock_sha256=lock_fit(),
                  evaluation_sha256=digest(Path(__file__)),previous_lock_sha256=old,
                  public_protocol_sha256=digest(RESULT/"protocol.json"),photo_summary_sha256=digest(OLD_PHOTOS/"summary.json"),
                  capture_measure_code_sha256=digest(ROOT/"compare_esdnet_captures.py"),
                  primary="real_fft - synthetic_fft in RGB PSNR. Average schedules within scene, then bootstrap scenes.",
                  secondary_ui="Generate the full native Enrico observation, then score the central crop in display sRGB.",
                  color_diagnostic="Descriptive, fixed before validation/test scoring. Decompose a scene's RGB MSE into "
                  "mean squared channel biases and residual spatial MSE; report their square roots in 8-bit levels.",
                  negative_control="Evaluate each model on the same 24 uncorrupted native Enrico crops. RGB MAE on 0..255, "
                  "edge RGB MAE on reference luma Sobel magnitude >=12 and fraction with any channel changed by >=5."))
    return digest(path),choice


def external_model():
    cfg=json.loads((RESULT/"protocol.json").read_bytes())["model"]
    model=my_model(**cfg)
    state=torch.load(PUBLIC/"uhdm_checkpoint.pth",map_location="cpu",weights_only=True)
    model.load_state_dict(state,strict=True)
    return model.to(memory_format=torch.channels_last).eval()


@torch.inference_mode()
def external_predict(model,rgb):
    tensor=torch.from_numpy(rgb.astype(np.float32)/255).permute(2,0,1).unsqueeze(0).contiguous(memory_format=torch.channels_last)
    result=model(tensor)[0][0].permute(1,2,0).numpy()
    if result.shape!=rgb.shape or not np.isfinite(result).all():
        raise ValueError("Invalid ESDNet output")
    return pixels(result)


def pixel_hash(rgb):
    return sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()


def inputs(domain,record):
    if domain=="uhdm":
        return read_real(record)
    full,_=native_srgb(checked(record["screen"]),central=False)
    x,y,r,b=box=center_box((full.shape[1],full.shape[0]))
    gt=np.ascontiguousarray(full[y:b,x:r])
    if domain=="clean_ui":
        return gt,gt,box
    image,_=contaminate(full,checked(record["layer"]))
    return np.ascontiguousarray(image[y:b,x:r]),gt,box


def scores(result,gt,gt_float,edges,domain):
    if result.shape!=gt.shape or result.dtype!=np.uint8:
        raise ValueError("Invalid scored raster")
    signed=np.subtract(result,gt,dtype=np.int16)
    errors=np.abs(signed)
    exact=not bool(errors.any())
    edge_mae=float(errors[edges].mean()) if np.any(edges) else None
    values=dict(pixel_sha256=pixel_hash(result),rgb_mae=float(errors.mean()),edge_mae=edge_mae,
                fraction_ge5=float(np.any(errors>=5,axis=2).mean()),exact=exact)
    if domain!="clean_ui":
        mse=float(np.mean(np.square(signed,dtype=np.int32),dtype=np.float64))
        channel_bias=[float(signed[:,:,c].mean()) for c in range(3)]
        bias_mse=float(np.mean(np.square(channel_bias)))
        values.update(psnr=None if exact else 10*math.log10(255**2/mse),channel_bias=channel_bias,
                      mean_color_rmse=math.sqrt(bias_mse),spatial_rmse=math.sqrt(max(0.,mse-bias_mse)))
    values["ssim"]=1.0 if exact else calculate_ssim(result.astype(np.float32)/255,gt_float)
    return values


def run_domain(domain,records,models,base,public,lock):
    for i,(key,record) in enumerate(records.items(),1):
        folder=OUT/"test"/domain/key
        path=folder/"scores.json"
        if path.exists():
            row=json.loads(path.read_bytes())
            if row["id"]!=key or row["evaluation_sha256"]!=lock or row["domain"]!=domain:
                raise ValueError(f"Stale scores for {domain}/{key}")
        else:
            rgb,gt,box=inputs(domain,record)
            gt_float=gt.astype(np.float32)/255
            edge=gradients(gt)>=12
            feats=observed_features(rgb)
            def score(result):
                return scores(result,gt,gt_float,edge,domain)
            baseline={"input":score(rgb),"B_511":score(predict(base,feats["raw"]))}
            restored,_=restore_screen_moire(rgb.astype(np.float32)/255)
            baseline["bounded_ui"]=score(pixels(restored))
            if domain=="uhdm":
                baseline["esdnet"]=score(external_predict(public,rgb))
            arms={}
            for arm in ARMS:
                features=feats[arm.rsplit("_",1)[1]]
                arms[arm]={str(seed):score(predict(models[arm,seed],features)) for seed in SEEDS}
            write_json(path,dict(id=key,domain=domain,crop=list(box),evaluation_sha256=lock,
                                 target_pixel_sha256=pixel_hash(gt),edge_pixels=int(edge.sum()),
                                 baselines=baseline,arms=arms))
        if i%4==0 or i==len(records):
            print(domain,i,"/",len(records),flush=True)


def user_captures(choice,models,lock):
    historical=json.loads((OLD_PHOTOS/"summary.json").read_bytes())["rows"]
    rows={}
    arm,seed=choice["selected"],choice["deployment_seed"]
    for key,rec in historical.items():
        orig=ROOT/"results/photo_cases/inputs"/CASES[key]["source"]
        if digest(orig)!=rec["input_sha256"]:
            raise ValueError("User photo changed")
        full,_=native_srgb(orig,central=False)
        a,d,c,e=rec["context"]
        x,y,r,b=rec["detail"]
        feats=observed_features(full[d:e,a:c])
        image=predict(models[arm,seed],feats[arm.rsplit("_",1)[1]])[y-d:b-d,x-a:r-a]
        dst=OUT/"captures"/key
        dst.mkdir(exist_ok=True,parents=True)
        imgpath=dst/"selected.png"
        Image.fromarray(image).save(imgpath)
        rasters={}
        for mode in ("input","screen","esdnet"):
            path=OLD_PHOTOS/key/(mode+".png")
            if digest(path)!=rec["outputs_sha256"][mode]:
                raise ValueError("Earlier capture detail changed")
            with Image.open(path) as im:
                rasters[mode]=np.array(im)
        if not np.array_equal(rasters["input"],full[y:b,x:r]):
            raise ValueError("sRGB capture input or score coordinates differ")
        rasters["selected"]=image
        metrics={m:capture_measure(rasters["input"],arr,rec["flat_boxes_local"],rec["text_boxes_local"])
                 for m,arr in rasters.items()}
        rows[key]=dict(source_sha256=rec["input_sha256"],crop=rec["detail"],context=rec["context"],
                       flat=rec["flat_boxes_local"],text=rec["text_boxes_local"],figure=rec["figure_box_local"],
                       selected_png_sha256=digest(imgpath),measurements=metrics)
    write_json(OUT/"captures"/"summary.json",dict(evaluation_sha256=lock,selected=arm,seed=seed,rows=rows))


def main():
    lock,choice=evaluation_lock()
    splits,extra=sources()
    models=load_fits()
    base=load_arm("B",511)
    public=external_model()
    for domain,recs in (("uhdm",splits["test"]),("ui",extra["ui"]),("clean_ui",extra["ui"])):
        run_domain(domain,recs,models,base,public,lock)
    user_captures(choice,models,lock)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register",action="store_true",help="Freeze the score definitions before validation and testing")
    args=parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    with torch.inference_mode(),threadpool_limits(limits=1,user_api="blas"):
        if args.register:
            print("Scoring plan",register_scores())
        else:
            main()
