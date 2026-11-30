"""Matched real/synthetic training and validation-only selection for CourseCNN."""
import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import cv2
import numpy as np
from PIL import Image
import torch
from threadpoolctl import threadpool_limits

from factorial_infer import load_arm
from fetch_paired_moire import digest, pin, write_json
from optimized_tiling import _axis_cores
from prepare_moire_ablation import DATA, DESIGN, OUT, PLAN, ROOT, center_box, sources
from prepare_screen_pairs import contaminate
from restoration import estimate_sigma
from restore_photo import SRGB_BYTES, read_photo, render_srgb
from review_ui_moire import pixels
from screen_moire import suppress_ui_moire


SEEDS = PLAN["seeds"]
REGIMES = PLAN["factors"]["training_source"]
MODES = PLAN["factors"]["preprocessing"]
ARMS = [f"{regime}_{mode}" for regime in REGIMES for mode in MODES]
INPUTS = [f"{source}_{mode}" for source in ("synthetic","real") for mode in MODES]
CACHE = DATA/"training_crops"
WEIGHTS = OUT/"weights"


def lock_fit():
    tracked=("train_moire_ablation.py","prepare_moire_ablation.py","fetch_paired_moire.py","prepare_screen_pairs.py",
             "restore_photo.py","screen_moire.py","review_ui_moire.py","optimized_tiling.py","restoration.py",
             "factorial_infer.py","jpeg_restoration.py","tiny_cnn.py","results/checkpoints/course_cnn.pth",
             PLAN["initial_weights"])
    files={name:digest(ROOT/name) for name in tracked}
    if files[PLAN["initial_weights"]]!=PLAN["initial_sha256"]:
        raise ValueError("Initial CourseCNN weights differ")
    lock=OUT/"training_lock.json"
    pin(lock,dict(design_sha256=digest(DESIGN),source_manifest_sha256=digest(DATA/"sources.json"),
        uhdm_manifest_sha256=digest(DATA/"uhdm.json"),files=files,opencv=cv2.__version__,
        versions={k:importlib.metadata.version(k) for k in ("numpy","torch","scipy","Pillow")}))
    return digest(lock)


def native_srgb(path, *, central=True):
    im,profile,info=read_photo(path,allow_png=True)
    box=center_box(im.size) if central else (0,0,*im.size)
    crop=im.crop(box)
    if info["embedded_icc_sha256"] is not None:
        crop=render_srgb(crop,profile)
    return np.array(crop),box


def checked(info):
    path=ROOT/info["path"]
    if digest(path)!=info["sha256"]:
        raise ValueError(f"Source changed: {path}")
    return path


def read_real(pair):
    rgb,box=native_srgb(checked(pair["moire"]))
    gt,target_box=native_srgb(checked(pair["gt"]))
    if box!=target_box or rgb.shape!=gt.shape:
        raise ValueError("Registered raster geometry differs")
    return rgb,gt,box


def frequency_input(image):
    filtered,_,_=suppress_ui_moire(image.astype(np.float32)/255)
    return pixels(filtered)


def sigma(image):
    return estimate_sigma(image.astype(np.float32)/255)


def psnr8(image,reference):
    diff=image.astype(np.float32)-reference
    mse=float(np.mean(np.square(diff),dtype=np.float64))
    if mse==0:
        raise ValueError("Exact input/reference requires explicit infinite PSNR handling")
    return 10*math.log10(255**2/mse)


def training_data(train,extra,signature):
    CACHE.mkdir(parents=True,exist_ok=True)
    arrays=[]
    measurements={}
    for idx,(key,pair) in enumerate(train.items(),1):
        path=CACHE/(key.replace("/","-")+".npz")
        meta=path.with_suffix(".json")
        if not meta.exists():
            real,gt,box=read_real(pair)
            synthetic,_=contaminate(gt,checked(extra["train_layers"][key]))
            values=dict(target=gt,real_raw=real,synthetic_raw=synthetic,
                        real_fft=frequency_input(real),synthetic_fft=frequency_input(synthetic))
            levels=np.asarray([sigma(values[k]) for k in INPUTS],np.float32)
            temp=path.with_suffix(".part")
            with temp.open("wb") as stream:
                np.savez(stream,**values,levels=levels)
            temp.replace(path)
            write_json(meta,dict(lock=signature,cache_sha256=digest(path),box=list(box),id=key,
                                 input_psnr={k:psnr8(values[k],gt) for k in INPUTS}))
        row=json.loads(meta.read_bytes())
        if row["lock"]!=signature or row["id"]!=key or digest(path)!=row["cache_sha256"]:
            raise ValueError(f"Cached training raster differs: {key}")
        with np.load(path,allow_pickle=False) as npz:
            arrays.append({k:npz[k] for k in ("target",*INPUTS,"levels")})
        measurements[key]=row
        if idx%20==0:
            print("Training contexts ready",idx,"/",len(train),flush=True)
    pin(OUT/"training_inputs.json",dict(lock=signature,scenes=measurements))
    return arrays


def rgb_tensor(batch):
    return torch.from_numpy(np.stack(batch)).permute(0,3,1,2).to(torch.float32).div_(255)


def batch_for_step(cases, indices, seed, step):
    rng=np.random.default_rng(np.random.SeedSequence([seed,step,157]))
    side=PLAN["patch"]
    patches={k:[] for k in ("target",*INPUTS)}
    levels=[]
    for index in indices:
        case=cases[index]
        h,w=case["target"].shape[:2]
        x,y=int(rng.integers(w-side+1)),int(rng.integers(h-side+1))
        rotation=int(rng.integers(4))
        flip=bool(rng.integers(2))
        for name in patches:
            patch=np.rot90(case[name][y:y+side,x:x+side],rotation)
            patches[name].append(patch[:,::-1] if flip else patch)
        levels.append(case["levels"])
    batch={}
    all_levels=np.stack(levels)
    for j,name in enumerate(INPUTS):
        rgb=rgb_tensor(patches[name])
        channel=torch.from_numpy(all_levels[:,j]).reshape(-1,1,1,1).expand(-1,1,side,side)
        batch[name]=torch.cat((rgb,channel),1).contiguous(memory_format=torch.channels_last)
    mask=torch.from_numpy(rng.permutation(len(indices))<len(indices)//2).reshape(-1,1,1,1)
    for mode in MODES:
        batch["mixed_"+mode]=torch.where(mask,batch["real_"+mode],batch["synthetic_"+mode])
    return batch,rgb_tensor(patches["target"])


def atomic_save(path,value):
    temp=path.with_suffix(".part")
    torch.save(value,temp)
    temp.replace(path)


def weight_path(seed,arm):
    return WEIGHTS/f"{arm}_{seed}.pt"


def fit_seed(cases,seed,signature):
    record=WEIGHTS/f"seed_{seed}.json"
    if record.exists():
        old=json.loads(record.read_bytes())
        if old["lock"]!=signature or any(digest(weight_path(seed,k))!=h for k,h in old["weights"].items()):
            raise ValueError("Finished weights differ")
        return
    steps,bsize=PLAN["steps"],PLAN["batch"]
    torch.manual_seed(seed)
    nets={arm:load_arm("B",511).train() for arm in ARMS}
    if any(sum(p.numel() for p in m.parameters())!=57539 for m in nets.values()):
        raise ValueError("CourseCNN parameter count differs")
    opts={k:torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.01) for k,m in nets.items()}
    rng=np.random.default_rng(np.random.SeedSequence([seed,814]))
    indices=np.concatenate([rng.permutation(len(cases)) for _ in range(math.ceil(steps*bsize/len(cases)))])
    start=1
    trace=[]
    partial=WEIGHTS/f"resume_{seed}.pt"
    if partial.exists():
        saved=torch.load(partial,weights_only=True,map_location="cpu")
        if saved["lock"]!=signature or saved["seed"]!=seed:
            raise ValueError("Partial fit does not match the frozen experiment")
        for arm in ARMS:
            nets[arm].load_state_dict(saved["nets"][arm])
            opts[arm].load_state_dict(saved["opts"][arm])
        start=saved["step"]+1
        trace=saved["trace"]
    sums=dict.fromkeys(ARMS,0.)
    timer=time.perf_counter()
    for step in range(start,steps+1):
        batch,target=batch_for_step(cases,indices[(step-1)*bsize:step*bsize],seed,step)
        lr=.00004+.00026*(1+math.cos(math.pi*(step-1)/(steps-1)))/2
        for arm,model in nets.items():
            opt=opts[arm]
            opt.param_groups[0]["lr"]=lr
            opt.zero_grad(set_to_none=True)
            loss=(model(batch[arm])-target).square().mean()
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss at {seed}/{arm}/{step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sums[arm]+=float(loss.detach())
        if step%80==0:
            trace.append(dict(step=step,mean_mse={k:v/80 for k,v in sums.items()}))
            sums=dict.fromkeys(ARMS,0.)
            atomic_save(partial,dict(lock=signature,seed=seed,step=step,trace=trace,
                nets={k:v.state_dict() for k,v in nets.items()},opts={k:v.state_dict() for k,v in opts.items()}))
            print(f"Schedule {seed}: {step}/{steps} steps in all six arms",flush=True)
    for arm,model in nets.items():
        atomic_save(weight_path(seed,arm),dict(model=model.state_dict(),seed=seed,arm=arm,step=steps,lock=signature))
    write_json(record,dict(seed=seed,lock=signature,steps=steps,trace=trace,
                           seconds_this_session=time.perf_counter()-timer,
                           weights={k:digest(weight_path(seed,k)) for k in ARMS}))
    partial.unlink(missing_ok=True)


def fit():
    splits,extra=sources()
    signature=lock_fit()
    WEIGHTS.mkdir(parents=True,exist_ok=True)
    cases=training_data(splits["train"],extra,signature)
    torch.use_deterministic_algorithms(True)
    for seed in SEEDS:
        fit_seed(cases,seed,signature)


def load_fits():
    signature=lock_fit()
    models={}
    for seed in SEEDS:
        summary=json.loads((WEIGHTS/f"seed_{seed}.json").read_bytes())
        if summary["lock"]!=signature or set(summary["weights"])!=set(ARMS):
            raise ValueError("Incomplete training manifest")
        for arm in ARMS:
            path=weight_path(seed,arm)
            if digest(path)!=summary["weights"][arm]:
                raise ValueError(f"Trained weights changed: {path.name}")
            state=torch.load(path,map_location="cpu",weights_only=True)
            if (state["seed"],state["arm"],state["step"],state["lock"])!=(seed,arm,PLAN["steps"],signature):
                raise ValueError("Training state identity mismatch")
            net=load_arm("B",511)
            net.load_state_dict(state["model"])
            models[arm,seed]=net.eval()
    return models


def observed_features(image):
    fourier=frequency_input(image)
    return {k:(rgb,sigma(rgb)) for k,rgb in (("raw",image),("fft",fourier))}


@torch.inference_mode()
def predict(model, features):
    image,level=features
    h,w=image.shape[:2]
    output=np.empty_like(image)
    # Eight 3x3 convolutions give an eight-pixel receptive-field radius.
    for sy,ey,y0,y1 in _axis_cores(h,512,8):
        for sx,ex,x0,x1 in _axis_cores(w,512,8):
            patch=image[y0:y1,x0:x1].astype(np.float32)/255
            inputs=np.dstack((patch,np.full(patch.shape[:2],level,np.float32)))
            tensor=torch.from_numpy(inputs).permute(2,0,1).unsqueeze(0).contiguous(memory_format=torch.channels_last)
            rgb=model(tensor)[0].permute(1,2,0).numpy()
            output[sy:ey,sx:ex]=pixels(rgb[sy-y0:ey-y0,sx-x0:ex-x0])
    return output


def selection():
    models=load_fits()
    splits,_=sources()
    signature=lock_fit()
    weights={str(seed):digest(WEIGHTS/f"seed_{seed}.json") for seed in SEEDS}
    stamp=dict(training_lock_sha256=signature,weight_manifests=weights)
    rows={}
    for i,(key,pair) in enumerate(splits["val"].items(),1):
        path=OUT/"validation"/(key.replace("/","-")+".json")
        if not path.exists():
            image,gt,_=read_real(pair)
            feats=observed_features(image)
            values={arm:{str(seed):psnr8(predict(models[arm,seed],feats[arm.split("_")[-1]]),gt)
                         for seed in SEEDS} for arm in ARMS}
            write_json(path,dict(id=key,source=stamp,scores=values))
        row=json.loads(path.read_bytes())
        if row["source"]!=stamp or row["id"]!=key:
            raise ValueError("Validation row differs")
        rows[key]=row["scores"]
        if i%7==0:
            print("Validation",i,"/",len(splits["val"]),flush=True)
    means={arm:float(np.mean([r[arm][str(seed)] for r in rows.values() for seed in SEEDS])) for arm in ARMS}
    winner=sorted(ARMS,key=lambda k:(-means[k],k))[0]
    pin(OUT/"selection.json",dict(**stamp,validation_mean_psnr=means,selected=winner,deployment_seed=511,
        selected_weight_sha256=digest(weight_path(511,winner)),validation_ids=list(rows)))
    print("Validation-only selection",winner,means,flush=True)


def restore_one(input_path, output_path):
    choice=json.loads((OUT/"selection.json").read_bytes())
    arm,seed=choice["selected"],choice["deployment_seed"]
    path=weight_path(seed,arm)
    if digest(path)!=choice["selected_weight_sha256"]:
        raise ValueError("Selected checkpoint differs")
    if input_path.resolve()==output_path.resolve() or output_path.suffix.lower()!=".png":
        raise ValueError("Choose a separate .png output")
    model=load_arm("B",511)
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
    rgb,_=native_srgb(input_path,central=False)
    if min(rgb.shape[:2])<2:
        raise ValueError("The Haar noise estimate requires at least two pixels in each dimension")
    source=frequency_input(rgb) if arm.endswith("_fft") else rgb
    prediction=predict(model,(source,sigma(source)))
    output_path.parent.mkdir(exist_ok=True,parents=True)
    tmp=output_path.with_suffix(".part")
    Image.fromarray(prediction).save(tmp,format="PNG",icc_profile=SRGB_BYTES)
    tmp.replace(output_path)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    sub.add_parser("fit")
    sub.add_parser("select")
    infer=sub.add_parser("restore")
    infer.add_argument("--input",type=Path,required=True)
    infer.add_argument("--output",type=Path,required=True)
    opt=parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    with threadpool_limits(limits=1,user_api="blas"):
        if opt.action=="fit":
            fit()
        elif opt.action=="select":
            selection()
        else:
            restore_one(opt.input,opt.output)
