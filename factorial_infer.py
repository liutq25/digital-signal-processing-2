"""Run exactly one experimental arm on an observed image without a reference."""
import argparse
import os
os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
from pathlib import Path
import torch
from benchmark_refined import digest
from demo_restoration import save
from factorial_train import OUT,SEEDS,ARMS,infer,input_array
from factorial_protocol import lock
from jpeg_decode import read_observation
from jpeg_restoration import make_model,tensor_features
from joint_spectral import estimate_interference_joint
from restoration import suppress_periodic
from train_jpeg_course import write_json


def load_arm(arm,seed):
    path=OUT/f"{arm}_{seed}.pt"
    model=make_model("adapted_rgb")
    state=torch.load(path,weights_only=True,map_location="cpu")
    model.load_state_dict(state["model"])
    return model.to(memory_format=torch.channels_last).eval()


def restore(decoded,arm,model):
    if arm in ("C","D"):
        filtered,peaks=estimate_interference_joint(decoded)
    elif arm=="E":
        filtered,peaks=suppress_periodic(decoded)
    else:
        filtered,peaks=decoded,[]
    tensor=tensor_features(input_array(filtered)).contiguous(memory_format=torch.channels_last)
    return infer(model,tensor),peaks


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--noisy",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,default="D")
    p.add_argument("--seed",choices=SEEDS,type=int,default=511)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.noisy.resolve()==(a.out/"restored.png").resolve():
        p.error("Choose a different output directory")
    torch.set_num_threads(4)
    lock()
    decoded=read_observation(a.noisy)
    if min(decoded.shape[:2])<16:
        p.error("Input dimensions must be at least 16")
    output,peaks=restore(decoded,a.arm,load_arm(a.arm,a.seed))
    a.out.mkdir(parents=True,exist_ok=True)
    save(a.out/"restored.png",output)
    write_json(a.out/"inference.json",dict(arm=a.arm,seed=a.seed,peaks=peaks,
               input_sha256=digest(a.noisy),weights_sha256=digest(OUT/f"{a.arm}_{a.seed}.pt")))
    print(a.out/"restored.png")
