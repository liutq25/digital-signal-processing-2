"""Development checks and a locked paired study of blind cubic stripe recovery."""
import argparse
from hashlib import sha256
import json
import os
import platform
import time

os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import cv2
import numpy as np
import PIL
from PIL import Image, ImageDraw
import scipy
import skimage
import torch
from scipy.optimize import check_grad

from benchmark_final import matching
from benchmark_refined import digest, metrics, resize
from cubic_spectral import KEYS, coordinates, extend_cubic, objective
from demo_restoration import save
from factorial_confirm import compose, reference
from factorial_infer import load_arm
from factorial_protocol import DATA, SITE, fixed_json
from factorial_train import ROOT, SEEDS, infer, input_array
from jpeg_restoration import RUN, features, load_model, predict, tensor_features
from joint_spectral import estimate_interference_joint
import stripe_ablation as previous
from train_jpeg_course import encode, write_json


OUT = ROOT/"results/cubic"
CONDITIONS = ("none","QF","QV","CF","CV")
TEXTURES = {
    "brick":SITE/"skimage/data/brick.png","grass":SITE/"skimage/data/grass.png",
    "gravel":SITE/"skimage/data/gravel.png","text":SITE/"skimage/data/text.png",
    "page":SITE/"skimage/data/page.png","architecture":SITE/"sklearn/datasets/images/china.jpg",
    "masonry":ROOT/"data/final_kodak/kodim01.png","house":ROOT/"kodim08_house.png",
}
FILES = ("cubic_spectral.py","cubic_study.py","cubic_analysis.py","restore_image.py")


def stimuli(shape, index, draw):
    shared = previous.fields(shape,index,draw)
    x,y = shared["plane"][:,:,1],shared["plane"][:,:,2]
    rng = np.random.default_rng(np.random.SeedSequence([8846013,index,draw]))
    n = len(shared["truth"])
    axial = rng.uniform(4,12,(n,2))*rng.choice([-1,1],(n,2))
    mixed = rng.uniform(-5,5,(n,2))
    coefs = np.column_stack((axial,mixed))
    cubic_phase = np.stack((y**3,x**3,y*y*x,y*x*x),axis=-1)@coefs.T
    result = {}
    result["none"] = (np.zeros(shape,"float32"),[])
    powers = {}
    for cell in CONDITIONS[1:]:
        cubic,variable = previous.CELLS[cell]
        phase = shared["base"]+cubic_phase if cubic else shared["base"]
        stripe = (np.cos(2*np.pi*phase[:,:,:,None]+shared["phases"])*shared["amplitudes"]).sum(axis=2)
        if variable:
            stripe *= shared["envelope"][:,:,None]
        powers[cell] = previous.rms(stripe)
        truth = [dict(t,**dict(zip(KEYS[5:],c if cubic else np.zeros(4)))) for t,c in zip(shared["truth"],coefs)]
        result[cell] = ((stripe*(powers["QF"]/powers[cell])).astype("float32"),truth)
    return shared["noise"],result


def development():
    if (OUT/"protocol.json").exists():
        checked()
        print("Development record already frozen and verified.")
        return
    scenes = previous.checked_protocol()["scenes"]
    rng = np.random.default_rng(2)
    f = coordinates(*rng.uniform(-.5,.5,(2,550)))
    rgb = rng.uniform(-.3,.3,(550,3))
    p = np.array([14.,-18.,.4,-.3,0.,.1,.7,0,.4,16.,-17.,.6,-.2,0.,.5,.4,.2,0.])
    w = rng.uniform(.5,1.,550)
    grad = check_grad(lambda z: objective(z,f,rgb,w)[0],lambda z: objective(z,f,rgb,w)[1],p)
    if grad>1e-6:
        raise ValueError("Variable projection gradient mismatch")
    rows = []
    for idx,cell in ((0,"CF"),(1,"CV"),(9,"CF"),(16,"CV"),(1,"QF"),(0,"none")):
        clean = reference(scenes[idx])
        noise,conditions = stimuli(clean.shape,1500+idx,0)
        stripe,truth = conditions[cell]
        raw = compose(clean,noise,stripe,25,bool(truth))
        obs,_ = encode(raw,75,2)
        old,pk = estimate_interference_joint(obs)
        start = time.perf_counter()
        new,peaks,info = extend_cubic(obs,old,pk)
        row = dict(scene=idx,cell=cell,decision=info,old=metrics(old,clean),new=metrics(new,clean),
                   expected=len(truth),old_matched=matching(truth,pk)["matched"],
                   matched=matching(truth,peaks)["matched"],peaks=peaks,extra_seconds=time.perf_counter()-start)
        rows.append(row)
        print(idx,cell,info["selected"],row["matched"],len(truth),
              round(row["old"]["psnr"],2),round(row["new"]["psnr"],2),round(row["extra_seconds"],2),flush=True)
    OUT.mkdir(exist_ok=True)
    write_json(OUT/"development.json",dict(gradient_error=grad,estimator_sha256=digest(ROOT/"cubic_spectral.py"),rows=rows))


def release_model():
    selection = json.loads((RUN/"selection.json").read_text())
    return selection["selected"]


def register():
    parent = previous.checked_protocol()
    first = json.loads((previous.PARENT/"protocol.json").read_text())
    old = first["scenes"]+parent["scenes"]
    scenes = previous.select_scenes(dict(scenes=old))
    if any(digest(DATA/s["path"])!=s["sha256"] for s in old):
        raise ValueError("Earlier reference changed")
    dev = json.loads((OUT/"development.json").read_text())
    if dev["estimator_sha256"]!=digest(ROOT/"cubic_spectral.py"):
        raise ValueError("Run the development checks for the final implementation")
    variant = release_model()
    spec = dict(
        scenes=scenes,old_source_hashes=[s["sha256"] for s in old],
        code={k:digest(ROOT/k) for k in FILES},prior=digest(previous.OUT/"protocol.json"),
        old_weights=digest(previous.PARENT/"frozen_weights.json"),development=digest(OUT/"development.json"),
        released_variant=variant,released_weight=digest(RUN/f"{variant}.pt"),
        textures={k:digest(v) for k,v in TEXTURES.items()},
        plan="30 new files, 15 ants and 15 bees; same frozen B and D weights, seeds 511/733/947. "
             "Draws 0 and 1; seed index 9000+scene; all five cells share Gaussian noise and carriers. "
             "Sigma 25/255, JPEG 75/420, 256 long side. Match pre-clipping stripe RMS across positive cells.",
        generation="Each component independently draws both axial cubic signed magnitudes uniform [4,12] and both "
                   "mixed coefficients uniform [-5,5]. Four independent third-order coefficients; flat or spatial envelope.",
        endpoints="Primary: new D minus quadratic D on both cubic cells. Mean >= 0.50 dB and lower 95% CI > 0. "
                  "Then compare new D against raw B on cubic inputs (lower CI > 0). Noninferiority controls: lower CI "
                  "> -0.20 dB versus quadratic D on quadratic and no-stripe inputs separately. Mean draws, cells "
                  "and fixed seeds within scenes, 10000 paired stratified percentile bootstrap (seed 930751).",
        textures_rule="Eight fixed unstriped texture/structure sources at sigma 0 and 25 with JPEG75/420. "
                      "Absolute DSP removal must be <=1/255 RMS for each of the 16 cases. "
                      "Additionally show two intentional globally colored cubic grating counterexamples separately.",
        secondary="Same-input comparison to current default JPEG CLI, metrics, center matching at 0.5 cycles/image, "
                  "cubic coefficient error of matched pairs up to conjugacy, CPU time. No real-camera paired data.",
        display="scene 00, draw 0, CF and CV plus brick at sigma25 and intentional colored grating at sigma25, seed 511.",
        environment=dict(python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__,pillow=PIL.__version__,
                         scipy=scipy.__version__,skimage=skimage.__version__,torch=str(torch.__version__),threads=4))
    fixed_json(OUT/"protocol.json",spec)
    contact = Image.new("RGB",(6*142,5*112),"white")
    pen = ImageDraw.Draw(contact)
    for scene in scenes:
        with Image.open(DATA/scene["path"]) as im:
            im.thumbnail((138,85))
            x,y = scene["id"]%6*142,scene["id"]//6*112
            contact.paste(im,(x,y))
            pen.text((x+2,y+87),f'{scene["id"]:02} {scene["category"]}',fill="black")
    contact.save(OUT/"source_contact.jpg",quality=88)
    print("Registered:",len(scenes),digest(OUT/"protocol.json"),flush=True)


def checked():
    previous.checked_protocol()
    spec = json.loads((OUT/"protocol.json").read_text())
    for name,h in spec["code"].items():
        if digest(ROOT/name)!=h:
            raise ValueError("Frozen source changed: "+name)
    if (digest(OUT/"development.json")!=spec["development"] or
            digest(previous.PARENT/"frozen_weights.json")!=spec["old_weights"] or
            digest(previous.OUT/"protocol.json")!=spec["prior"] or
            digest(RUN/f'{spec["released_variant"]}.pt')!=spec["released_weight"] or
            spec["released_variant"]!=release_model()):
        raise ValueError("Prerequisite manifest changed")
    return spec


def measure(clean, obs, bitstream, truth, models, folder=None):
    start = time.perf_counter()
    old,pk = estimate_interference_joint(obs)
    mid = time.perf_counter()
    new,peaks,decision = extend_cubic(obs,old,pk)
    stop = time.perf_counter()
    scores = {k:metrics(image,clean) for k,image in (("input",obs),("old_front",old),("new_front",new))}
    images = dict(reference=clean)
    cache = {}
    for key,arm,image in (("B","B",obs),("old","D",old),("new","D",new)):
        tx = tensor_features(input_array(image)).contiguous(memory_format=torch.channels_last)
        for seed in SEEDS:
            if key=="new" and new is old:
                output = cache[seed]
            else:
                output = infer(models[arm,seed],tx)
            if key=="old":
                cache[seed] = output
            scores[f"{key}_{seed}"] = metrics(output,clean)
            if folder and seed==511:
                images[key] = output
    release = models["release"]
    standard = predict(release,tensor_features(features(obs,old)),models["variant"])
    scores["released"] = metrics(standard,clean)
    if folder:
        folder.mkdir(parents=True,exist_ok=True)
        (folder/"input.jpg").write_bytes(bitstream)
        for name,a in images.items():
            save(folder/f"{name}.png",a)
    return dict(input_sha256=sha256(bitstream).hexdigest(),scores=scores,decision=decision,truth=truth,
                old_peaks=pk,new_peaks=peaks,old_match=matching(truth,pk),new_match=matching(truth,peaks),
                old_removed_rms=previous.rms(obs-old),new_removed_rms=previous.rms(obs-new),
                old_seconds=mid-start,extra_seconds=stop-mid)


def texture_ref(name):
    if name in TEXTURES:
        return resize(TEXTURES[name])
    if name!="intentional_grating":
        raise ValueError("Unknown texture")
    # The grating belongs to the clean target. Its appearance can also be explained as interference.
    y,x = np.mgrid[:192,:256]
    y,x = y/192-.5,x/256-.5
    cycles = 14.3*y-22.5*x+.7*x*y+5.8*y**3+10.3*x**3-2.6*y*y*x
    return (.54+.17*np.cos(2*np.pi*cycles[:,:,None]+np.array([.15,1.7,-1.2]))).astype("float32")


def texture_observation(clean,index,sigma):
    noise = np.random.default_rng(520817+index).standard_normal(clean.shape).astype("float32")
    raw = compose(clean,noise,np.zeros_like(clean),sigma,False)
    return encode(raw,75,2)


def evaluate():
    spec = checked()
    signature = digest(OUT/"protocol.json")
    models = {(arm,seed):load_arm(arm,seed) for arm in ("B","D") for seed in SEEDS}
    models.update(variant=spec["released_variant"],release=load_model(spec["released_variant"]))
    directory = OUT/"cases"
    directory.mkdir(exist_ok=True)
    for scene in spec["scenes"]:
        idx = scene["id"]
        clean = reference(scene)
        for draw in (0,1):
            dst = directory/f"{idx:02}_{draw}.json"
            if dst.exists():
                old = json.loads(dst.read_text())
                if (old["protocol"],old["scene"],old["draw"],list(old["rows"]))!=(signature,idx,draw,list(CONDITIONS)):
                    raise ValueError("Incompatible paired record")
                continue
            noise,cases = stimuli(clean.shape,9000+idx,draw)
            rows = {}
            for mode,(stripe,truth) in cases.items():
                obs,stream = encode(compose(clean,noise,stripe,25,bool(truth)),75,2)
                folder = OUT/"examples"/mode if idx==draw==0 and mode in ("CF","CV") else None
                rows[mode] = measure(clean,obs,stream,truth,models,folder)
            write_json(dst,dict(protocol=signature,scene=idx,draw=draw,source=scene["sha256"],rows=rows))
        print(f"Scored scene {idx+1}/30",flush=True)
    texture_rows = []
    for i,name in enumerate([*TEXTURES,"intentional_grating"]):
        if name in TEXTURES and digest(TEXTURES[name])!=spec["textures"][name]:
            raise ValueError("Texture changed")
        clean = texture_ref(name)
        for sigma in (0,25):
            obs,stream = texture_observation(clean,i,sigma)
            folder = OUT/"examples"/name if sigma==25 and name in ("brick","intentional_grating") else None
            texture_rows.append(dict(name=name,sigma=sigma,**measure(clean,obs,stream,[],models,folder)))
    write_json(OUT/"textures.json",dict(protocol=signature,rows=texture_rows))
    print("All texture controls completed.",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("develop","register","evaluate"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    {"develop":development,"register":register,"evaluate":evaluate}[args.stage]()
