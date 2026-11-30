"""Register scene selection and hypotheses before scoring held-out images."""
import hashlib
import json
import os
import platform
import sysconfig
from pathlib import Path
os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import cv2
import numpy as np
import PIL
from PIL import Image, ImageDraw
import scipy
import skimage
import torch

from benchmark_refined import digest
from factorial_train import OUT, ROOT, SEEDS, ARMS
from train_jpeg_course import cache_path, write_json

DATA = Path(os.environ.get("DSP_INSECT_DATA", "D:/hymenoptera_data/val"))
SITE = Path(sysconfig.get_path("purelib"))
CODE = ("factorial_train.py","factorial_protocol.py","factorial_confirm.py","factorial_stats.py",
        "benchmark_refined.py","benchmark_final.py","train_jpeg_course.py","jpeg_restoration.py",
        "joint_spectral.py","restoration.py","tiny_cnn.py","robust_spectral.py","demo_restoration.py","utils/metrics.py")


def thumbnail(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB").resize((32,32),Image.Resampling.BOX),dtype=np.float32)/255


def select():
    old=list((ROOT/"data").rglob("*.png"))+list(ROOT.glob("*.png"))
    old+=list((SITE/"sklearn/datasets/images").glob("*.jpg"))
    old+=[SITE/"matplotlib/mpl-data/sample_data/grace_hopper.jpg"]
    old+=list((SITE/"skimage/data").glob("*.png"))+list((SITE/"skimage/data").glob("*.jpg"))
    earlier=[thumbnail(p) for p in old]
    scenes=[]
    for group in ("ants","bees"):
        candidates=sorted((DATA/group).glob("*.jpg"),key=lambda p:hashlib.sha256(
            ("course-factorial-v1/"+p.name).encode()).digest())
        chosen=0
        for p in candidates:
            with Image.open(p) as im:
                w,h=im.size
                if im.mode!="RGB" or max(w,h)<256 or min(w,h)/max(w,h)<.50:
                    continue
            small=thumbnail(p)
            refs=np.stack(earlier)
            dist=min(float(np.abs(refs-a).mean(axis=(1,2,3)).min()) for a in
                     (small,small[:,::-1],np.rot90(small),np.rot90(small,2),np.rot90(small,3)))
            if dist<.045:
                continue
            earlier.append(small)
            scenes.append(dict(id=len(scenes),category=group,path=p.relative_to(DATA).as_posix(),
                               sha256=digest(p),nearest_thumbnail_distance=dist))
            chosen+=1
            if chosen==15:
                break
        if chosen!=15:
            raise ValueError(f"Missing 15 eligible {group} photos at {DATA}")
    return scenes


def fixed_json(path, expected):
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8"))!=json.loads(json.dumps(expected)):
            raise RuntimeError(f"Frozen manifest changed: {path}")
    else:
        write_json(path, expected)


def register():
    OUT.mkdir(exist_ok=True)
    scenes=select()
    spec=dict(scenes=scenes,design="A raw/lossless, B raw/JPEG, C joint/lossless, D joint/JPEG, E FFT bins/JPEG",
              init_sha256=digest(ROOT/"results/checkpoints/course_cnn.pth"),
              fine_tune_seeds=list(SEEDS),steps=900,crop=48,batch=8,train_images=30,val_images=10,
              input_source_hashes={f"{i:04}":digest(ROOT/f"data/test_clean/{i:04}.png") for i in range(40)},
              paired_cache_hashes={f"{i:02}_{j}":digest(cache_path(i,j)) for i in range(40) for j in range(3 if i<30 else 2)},
              test="long side 256; two unit noise fields and chirps per scene, each reused at both sigmas and all encodings",
              root_test_seed=63218311,sigma=[25,50],quality=[55,85],sampling=[0,2],stripes=[False,True],draws=2,
              scope="30 previously unused local JPEG references, 15 per insect category, one scene proxy per file",
              primary="D-B RGB PSNR on stripes. Average conditions and paired fine-tuning seeds within each scene. Equal scene weights.",
              practical_gain_db=.3,primary_rule="mean >= 0.3 dB AND lower endpoint of paired scene bootstrap 95% > 0",
              control_rule="D-B on stripe-free controls: lower endpoint > -0.2 dB",bootstrap_seed=71124,
              bootstrap="10000 paired stratified scene resamples (15 per category), conditional on three fine-tuning seeds",
              secondary="D-C, B-A, (D-B)-(C-A), D-E, DSP only, input, SSIM, Y and CbCr RMSE in 8-bit units, paired seed spread, detection",
              stress="one extra Q75/420 sigma25 observation per scene, cubic phase plus smoothly varying amplitude; exploratory",
              display="fixed Q55/420 sigma25 draw0; median/best/worst by whole-scene primary gain. Also worst stripe-free case by D-B across weights.",
              versions=dict(python=platform.python_version(),torch=str(torch.__version__),opencv=cv2.__version__,pillow=PIL.__version__,
                            scipy=scipy.__version__,numpy=np.__version__,skimage=skimage.__version__,threads=4),
              scripts={name:digest(ROOT/name) for name in CODE})
    fixed_json(OUT/"protocol.json",spec)
    sheet=Image.new("RGB",(6*150,5*120),"white")
    painter=ImageDraw.Draw(sheet)
    for s in scenes:
        with Image.open(DATA/s["path"]) as im:
            im.thumbnail((145,91))
            x,y=s["id"]%6*150,s["id"]//6*120
            sheet.paste(im,(x,y));painter.text((x,y+93),f'{s["id"]:02} {s["category"]}',fill="black")
    sheet.save(OUT/"source_contact.jpg",quality=85)


def lock():
    p=json.loads((OUT/"protocol.json").read_text())
    for name,sha in p["scripts"].items():
        if digest(ROOT/name)!=sha:
            raise RuntimeError("Changed code "+name)
    models={}
    for seed in SEEDS:
        meta=json.loads((OUT/f"seed_{seed}.json").read_text())
        for arm in ARMS:
            path=OUT/f"{arm}_{seed}.pt"
            sha=digest(path)
            if sha!=meta["weights"][arm]:
                raise RuntimeError("Weight mismatch")
            models[path.name]=sha
    fixed_json(OUT/"frozen_weights.json",dict(protocol=digest(OUT/"protocol.json"),weights=models))
    return p


if __name__=="__main__":
    import sys
    if sys.argv[1:] == ["lock"]:
        lock()
    else:
        register()
