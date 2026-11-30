"""Matched four-cell CourseCNN experiment plus an integer-FFT control."""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import argparse
import json
import time

import numpy as np
import torch

from benchmark_refined import digest, resize
from jpeg_restoration import ROOT, make_model, tensor_features
from joint_spectral import estimate_interference_joint
from restoration import estimate_sigma, suppress_periodic
from train_jpeg_course import cache_path, encode, observe, write_json
from utils.metrics import calculate_psnr

OUT = ROOT / "results/factorial"
ARMS = ("A", "B", "C", "D", "E")
SEEDS = (511, 733, 947)
STEPS = 900


def input_array(rgb):
    return np.dstack((rgb, np.full_like(rgb[:, :, 0], estimate_sigma(rgb))))


@torch.inference_mode()
def infer(model, tensor):
    return model(tensor)[0].permute(1, 2, 0).clamp(0, 1).numpy()


def prepare(start, end):
    folder = OUT/"training_cache"
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(start, end):
        path = ROOT/f"data/test_clean/{i:04}.png"
        clean = resize(path)
        for j in range(3 if i < 30 else 2):
            dest = folder/f"{i:02}_{j}.npz"
            if dest.exists():
                continue
            with np.load(cache_path(i,j)) as old:
                if str(old["source_sha256"]) != digest(path):
                    raise ValueError("Source changed")
                plain,_ = observe(clean,int(old["seed"]),i,int(old["repeat"]),bool(old["stripes"]))
                jpeg,_ = encode(plain,int(old["quality"]),int(old["sampling"]))
                if not np.array_equal(np.rint(jpeg*255).astype("uint8"), old["decoded"]):
                    raise ValueError("Training degradation differs")
                # All validation arms are evaluated in the target JPEG domain.
                joint_jpeg = old["filtered"]
                joint_plain = estimate_interference_joint(plain)[0] if i < 30 else joint_jpeg
                notch = suppress_periodic(jpeg)[0]
                with dest.with_suffix(".tmp").open("wb") as f:
                    np.savez(f, A=input_array(plain if i < 30 else jpeg), B=input_array(jpeg),
                             C=input_array(joint_plain), D=input_array(joint_jpeg), E=input_array(notch))
                dest.with_suffix(".tmp").replace(dest)
        print("Prepared", i+1, "/ 40", flush=True)


def dataset(indices, draws):
    cases=[]
    for i in indices:
        target=resize(ROOT/f"data/test_clean/{i:04}.png")
        for j in range(draws):
            with np.load(OUT/f"training_cache/{i:02}_{j}.npz") as data:
                cases.append((target,{k:data[k] for k in ARMS}))
    return cases


def crop_batch(cases, seed, step):
    rng=np.random.default_rng(np.random.SeedSequence([seed,step]))
    tensors={k:[] for k in (*ARMS,"target")}
    for _ in range(8):
        target, inputs=cases[rng.integers(len(cases))]
        h,w=target.shape[:2]
        y,x=rng.integers(h-47),rng.integers(w-47)
        n,flip=rng.integers(4),rng.random()<.5
        for k, image in {**inputs,"target":target}.items():
            patch=np.rot90(image[y:y+48,x:x+48],n)
            tensors[k].append((patch[:,::-1] if flip else patch).transpose(2,0,1))
    return {k:torch.from_numpy(np.stack(items)) for k,items in tensors.items()}


def train(seed):
    done=OUT/f"seed_{seed}.json"
    if done.exists():
        record=json.loads(done.read_text())
        if any(digest(OUT/f"{k}_{seed}.pt")!=record["weights"][k] for k in ARMS):
            raise ValueError("Saved model changed")
        return
    train_set=dataset(range(30),3)
    val_set=dataset(range(30,40),2)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    models={k:make_model("adapted_rgb") for k in ARMS}
    optim={k:torch.optim.AdamW(model.parameters(),lr=.00035) for k,model in models.items()}
    best=dict.fromkeys(ARMS,-100.0)
    history=[]
    start=time.perf_counter()
    for step in range(1,STEPS+1):
        batch=crop_batch(train_set,seed,step)
        lr=float(.00004+.00031*(1+np.cos(np.pi*step/STEPS))/2)
        for k,model in models.items():
            opt=optim[k]
            opt.param_groups[0]["lr"]=lr
            opt.zero_grad(set_to_none=True)
            loss=(model(batch[k])-batch["target"]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        if step%150==0:
            scores={}
            for k,model in models.items():
                scores[k]=float(np.mean([calculate_psnr(infer(model,tensor_features(inputs[k])),target)
                                         for target,inputs in val_set]))
                if scores[k]>best[k]:
                    best[k]=scores[k]
                    dest=OUT/f"{k}_{seed}.pt"
                    torch.save(dict(model=model.state_dict(),step=step),dest.with_suffix(".tmp"))
                    dest.with_suffix(".tmp").replace(dest)
            history.append(dict(step=step,validation=scores))
            print(seed,step, {k:round(v,2) for k,v in scores.items()},flush=True)
    write_json(done,dict(seed=seed,steps=STEPS,history=history,seconds=time.perf_counter()-start,
                         weights={k:digest(OUT/f"{k}_{seed}.pt") for k in ARMS}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["prepare","train"])
    p.add_argument("indices",nargs="+",type=int)
    a=p.parse_args()
    torch.set_num_threads(4)
    if a.stage=="prepare" and len(a.indices)==2 and 0<=a.indices[0]<a.indices[1]<=40:
        prepare(*a.indices)
    elif a.stage=="train" and len(a.indices)==1 and a.indices[0] in SEEDS:
        train(a.indices[0])
    else:
        p.error("Invalid range or seed")
