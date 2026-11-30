"""Evaluate every locked network on one decoding of each synthetic observation."""
import argparse
import hashlib
import json
import os
os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import time
from itertools import product

import cv2
import numpy as np
import torch
from PIL import Image
from benchmark_final import matching
from benchmark_refined import digest, metrics
from demo_restoration import save
from factorial_protocol import DATA, lock
from factorial_train import ARMS, SEEDS, OUT, infer, input_array
from jpeg_restoration import make_model, tensor_features
from joint_spectral import estimate_interference_joint
from restoration import suppress_periodic
from train_jpeg_course import encode, write_json


def reference(scene):
    path=DATA/scene["path"]
    if digest(path)!=scene["sha256"]:
        raise RuntimeError("Reference changed")
    with Image.open(path) as source:
        image=np.asarray(source.convert("RGB"),dtype=np.float32)/255
    scale=min(1.,256/max(image.shape[:2]))
    return cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA) if scale<1 else image


def fields(clean,index,draw,stress=False):
    seed=np.random.SeedSequence([63218311,index,draw,int(stress)])
    noise_seed,phase_seed=seed.spawn(2)
    unit=np.random.default_rng(noise_seed).standard_normal(clean.shape).astype("float32")
    rng=np.random.default_rng(phase_seed)
    h,w=clean.shape[:2]
    y,x=np.mgrid[:h,:w]; y,x=y/h-.5,x/w-.5
    center=rng.uniform(10,32,2)*rng.choice([-1,1],2)
    angle=rng.uniform(0,2*np.pi)
    centers=[center,center+rng.uniform(1,3.5)*np.array([np.cos(angle),np.sin(angle)])]
    if index%3==0:
        centers.append(center+[-12,10])
    stripe=np.zeros_like(clean)
    truth=[]
    for ky,kx in centers:
        qyy,qxx=rng.uniform(-3,3,2);qxy=rng.uniform(-1.5,1.5)
        cycles=ky*y+kx*x+qyy*y*y+qxx*x*x+qxy*x*y
        amplitude=rng.uniform(.08,.2,3)
        phase=rng.uniform(-np.pi,np.pi,3)
        envelope=1.
        if stress:
            cycles+=9*x**3-7*y**3
            envelope=(.7+.45*np.cos(2*np.pi*(.7*x+.45*y)))[:,:,None]
        stripe+=(envelope*amplitude*np.cos(2*np.pi*cycles[:,:,None]+phase)).astype("float32")
        truth.append(dict(ky=float(ky),kx=float(kx),qyy=qyy,qxx=qxx,qxy=qxy))
    return unit,stripe,truth


def load_models():
    models={}
    for seed,arm in product(SEEDS,ARMS):
        model=make_model("adapted_rgb")
        checkpoint=torch.load(OUT/f"{arm}_{seed}.pt",map_location="cpu",weights_only=True)
        model.load_state_dict(checkpoint["model"])
        models[f"{arm}_{seed}"]=model.to(memory_format=torch.channels_last).eval()
    return models


def score(output,clean):
    output=output.clip(0,1)
    base=metrics(output,clean)
    error=(output-clean)*255
    y=error@np.array([.299,.587,.114],np.float32)
    c1=.564*(error[:,:,2]-y);c2=.713*(error[:,:,0]-y)
    return dict(**base,y_rmse=float(np.sqrt(np.mean(y*y))),cbcr_rmse=float(np.sqrt((np.mean(c1*c1)+np.mean(c2*c2))/2)))


def compose(clean,noise,stripe,sigma,striped):
    z=clean+noise*(sigma/255)
    if striped:
        z=z+stripe
    return np.rint(z.clip(0,1)*255)/255


def run_case(clean,decoded,truth,models):
    start=time.perf_counter()
    joint,peaks=estimate_interference_joint(decoded)
    joint_sec=time.perf_counter()-start
    start=time.perf_counter()
    bins,_=suppress_periodic(decoded)
    bin_sec=time.perf_counter()-start
    tensors=[tensor_features(input_array(z)).contiguous(memory_format=torch.channels_last) for z in (decoded,joint,bins)]
    scores={k:score(z,clean) for k,z in (("input",decoded),("joint_only",joint),("bins_only",bins))}
    samples={}
    times={}
    for key,model in models.items():
        arm=key[0]
        tx=tensors[0 if arm in ("A","B") else (2 if arm=="E" else 1)]
        start=time.perf_counter()
        output=infer(model,tx)
        times[key]=time.perf_counter()-start
        scores[key]=score(output,clean)
        if key in ("B_511","D_511","E_511"):
            samples[key]=output
    return dict(scores=scores,detection=matching(truth,peaks),seconds=dict(joint=joint_sec,bins=bin_sec,cnn=times)),samples


def evaluate(scene,draw,models,signature):
    index=scene["id"]
    dest=OUT/"cases"/f"{index:02}_{draw}.json"
    if dest.exists():
        prior=json.loads(dest.read_text())
        if prior["signature"]!=signature or len(prior["rows"])!=(1 if draw==2 else 16):
            raise ValueError("Invalid saved scene")
        return
    clean=reference(scene)
    stress=draw==2
    noise,stripe,truth=fields(clean,index,draw,stress)
    conditions=[(25,True,75,2)] if stress else product((25,50),(False,True),(55,85),(0,2))
    rows=[]
    worst=float("inf")
    for sig,is_striped,q,sub in conditions:
        plain=compose(clean,noise,stripe,sig,is_striped)
        decoded,stream=encode(plain,q,sub)
        result,samples=run_case(clean,decoded,truth if is_striped else [],models)
        row=dict(scene=index,draw=draw,stress=stress,stripes=is_striped,sigma=sig,quality=q,sampling=sub,
                 input_sha256=hashlib.sha256(stream).hexdigest(),**result)
        rows.append(row)
        diff=np.mean([row["scores"][f"D_{seed}"]["psnr"]-row["scores"][f"B_{seed}"]["psnr"] for seed in SEEDS])
        fixed=draw==0 and (sig,is_striped,q,sub)==(25,True,55,2)
        failed=not is_striped and diff<worst
        if failed:
            worst=diff
        if fixed or failed:
            kind="fixed" if fixed else f"control_draw{draw}"
            folder=OUT/"samples"/f"{index:02}"/kind
            folder.mkdir(exist_ok=True,parents=True)
            (folder/"input.jpg").write_bytes(stream)
            for k,z in dict(reference=clean,**samples).items():
                save(folder/(k+".png"),z)
            write_json(folder/"case.json",{k:row[k] for k in ("scene","draw","stripes","sigma","quality","sampling","input_sha256")})
    write_json(dest,dict(signature=signature,rows=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("start",type=int);p.add_argument("end",type=int)
    a=p.parse_args()
    if not 0<=a.start<a.end<=30:
        p.error("Use a half-open scene range within 0..30")
    torch.set_num_threads(4)
    protocol=lock()
    models=load_models()
    (OUT/"cases").mkdir(exist_ok=True)
    signature=digest(OUT/"frozen_weights.json")
    for scene in protocol["scenes"][a.start:a.end]:
        for draw in range(3):
            evaluate(scene,draw,models,signature)
        print("Scored scene",scene["id"]+1,"/ 30",flush=True)
