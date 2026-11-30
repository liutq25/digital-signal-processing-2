"""Measure one deployed arm in a fresh CPU process on the same stored JPEGs."""
import argparse
import json
import os
os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import time
import numpy as np
import psutil
import torch
from jpeg_decode import read_observation
from jpeg_restoration import make_model, tensor_features
from factorial_train import ARMS, OUT, infer, input_array
from factorial_protocol import lock
from joint_spectral import estimate_interference_joint
from restoration import suppress_periodic
from train_jpeg_course import write_json


def profile(arm):
    lock()
    model=make_model("adapted_rgb")
    model.load_state_dict(torch.load(OUT/f"{arm}_511.pt",weights_only=True,map_location="cpu")["model"])
    model.to(memory_format=torch.channels_last).eval()
    def process(path):
        image=read_observation(path)
        if arm in ("C","D"):
            image=estimate_interference_joint(image)[0]
        elif arm=="E":
            image=suppress_periodic(image)[0]
        tensor=tensor_features(input_array(image)).contiguous(memory_format=torch.channels_last)
        return infer(model,tensor)
    paths=[OUT/f"samples/{i:02}/fixed/input.jpg" for i in (0,15,29)]
    process(paths[0])
    durations=[]
    for _ in range(3):
        for path in paths:
            start=time.perf_counter()
            process(path)
            durations.append(time.perf_counter()-start)
    memory=psutil.Process().memory_info()
    write_json(OUT/f"profile_{arm}.json",dict(seconds=durations,median=float(np.median(durations)),
               p90=float(np.percentile(durations,90)),peak_process_MiB=getattr(memory,"peak_wset",memory.rss)/2**20,
               parameters=sum(m.numel() for m in model.parameters()),cnn_calls=1,threads=4,
               scope="Fresh process per arm; whole process peak including imports and warm-up. JPEG file read to float output, no save."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("arm",choices=ARMS)
    torch.set_num_threads(4)
    profile(p.parse_args().arm)
