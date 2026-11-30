"""Paired phase-order and amplitude-envelope experiment with frozen B and D networks."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import os
import platform
import sys

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
import torch
import cv2
import PIL
import scipy
import skimage
from PIL import Image, ImageDraw

from benchmark_final import matching
from benchmark_refined import digest, metrics
from demo_restoration import save
from factorial_confirm import compose, reference
from factorial_infer import load_arm
from factorial_protocol import DATA, SITE, fixed_json, lock, thumbnail
from factorial_train import OUT as PARENT, ROOT, SEEDS, infer, input_array
from jpeg_restoration import tensor_features
from joint_spectral import _validate_model, estimate_interference_joint
from train_jpeg_course import encode, write_json


OUT = ROOT/"results/stripe_ablation"
PER_CLASS = 15
DRAWS = 2
ROOT_SEED = 4417621
SIGMA, QUALITY, SAMPLING = 25, 75, 2
CELLS = {"QF": (False, False), "QV": (False, True), "CF": (True, False), "CV": (True, True)}
PLAN_FILES = ("stripe_ablation.py", "stripe_ablation_stats.py", "factorial_infer.py", "jpeg_decode.py")


def select_scenes(previous):
    old = list((ROOT/"data").rglob("*.png")) + list(ROOT.glob("*.png"))
    old += list((SITE/"sklearn/datasets/images").glob("*.jpg"))
    old += [SITE/"matplotlib/mpl-data/sample_data/grace_hopper.jpg"]
    old += list((SITE/"skimage/data").glob("*.png")) + list((SITE/"skimage/data").glob("*.jpg"))
    old += [DATA/scene["path"] for scene in previous["scenes"]]
    used = {digest(path) for path in old}
    thumbs = [thumbnail(path) for path in old]
    selected = []
    for category in ("ants", "bees"):
        candidates = sorted((DATA/category).glob("*.jpg"), key=lambda path:
                            sha256(("phase-amp-v1/" + path.relative_to(DATA).as_posix()).encode()).digest())
        count = 0
        for path in candidates:
            hsh = digest(path)
            if hsh in used:
                continue
            with Image.open(path) as im:
                w, h = im.size
                if im.mode != "RGB" or max(w,h) < 256 or min(w,h)/max(w,h) < .5:
                    continue
            small = thumbnail(path)
            refs = np.stack(thumbs)
            distance = min(float(np.abs(refs-variant).mean(axis=(1,2,3)).min())
                           for k in range(4) for variant in (np.rot90(small,k),np.rot90(small,k)[:,::-1]))
            if distance < .045:
                continue
            selected.append(dict(id=len(selected), category=category, path=path.relative_to(DATA).as_posix(),
                                 sha256=hsh, nearest_thumbnail_mae=distance))
            thumbs.append(small)
            used.add(hsh)
            count += 1
            if count == PER_CLASS:
                break
        if count != PER_CLASS:
            raise ValueError(f"Too few unused eligible photos in {category}")
    return selected


def register():
    parent = lock()
    if any(digest(DATA/s["path"]) != s["sha256"] for s in parent["scenes"]):
        raise ValueError("Previous reference collection changed")
    scenes = select_scenes(parent)
    OUT.mkdir(exist_ok=True)
    spec = dict(
        scenes=scenes, root_seed=ROOT_SEED, draws=DRAWS, cells=CELLS,
        fixed=dict(sigma_8bit=SIGMA, jpeg_quality=QUALITY, jpeg_subsampling=SAMPLING, long_side=256),
        pairing="One clean reference, Gaussian field, centers, curvatures, RGB coefficients and phases per scene/draw. "
                "Match the pre-clipping global RGB RMS of the sum of stripes to its quadratic/flat version.",
        interventions="Cubic adds 9*x^3 - 7*y^3 cycles. Variable envelope is 0.7+0.45*cos(2*pi*(0.7*x+0.45*y)). "
                      "x and y are centered normalized image coordinates. No tuning, training or model selection.",
        networks=["B","D"], fine_tune_seeds=list(SEEDS), parent_lock=digest(PARENT/"frozen_weights.json"),
        code={name:digest(ROOT/name) for name in PLAN_FILES},
        population="15 files from each insect category, excluding prior benchmark files and thumbnail near-duplicates. "
                   "One file is a scene proxy. Generalization is conditional on this source and frozen checkpoints.",
        endpoint="g = PSNR(D joint) - PSNR(B raw); mean paired seeds and draws within each scene.",
        primary="g(QV)-g(CF): excess loss of raising phase order versus introducing the envelope, "
                "equivalently the difference of the two losses from QF. "
                "Declare phase first if lower CI > 0.30 dB, envelope first if upper CI < -0.30, otherwise unresolved.",
        interval="10000 percentile bootstrap resamples of paired scenes, stratified 15/15; RNG 88217. "
                 "Only the primary interval drives the priority decision. All other intervals descriptive.",
        secondary="Four gains, within-factor simple effects, balanced main effects and interaction. Input, front, "
                  "B, D, D with the front bypassed, SSIM, center matching <=0.5 cycles/image, validation stages. "
                  "Known-geometry projections fit RGB coefficients to the JPEG itself. They are diagnostic only.",
        display="Scene 00, draw 0, frozen fine-tuning seed 511 for all four conditions; no ranking by outcome.",
        environment=dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                         opencv=cv2.__version__, pillow=PIL.__version__, scipy=scipy.__version__,
                         skimage=skimage.__version__, threads=torch.get_num_threads()),
    )
    fixed_json(OUT/"protocol.json", spec)
    sheet = Image.new("RGB", (6*148,5*117), "white")
    pen = ImageDraw.Draw(sheet)
    for scene in scenes:
        with Image.open(DATA/scene["path"]) as im:
            im.thumbnail((144,91))
            x, y = scene["id"]%6*148, scene["id"]//6*117
            sheet.paste(im,(x,y))
            pen.text((x+2,y+92), f'{scene["id"]:02}  {scene["category"]}', fill="black")
    sheet.save(OUT/"source_contact.jpg", quality=88)
    print("Registered", len(scenes), "scenes", digest(OUT/"protocol.json"), flush=True)


def checked_protocol():
    lock()
    spec = json.loads((OUT/"protocol.json").read_text(encoding="utf-8"))
    if digest(PARENT/"frozen_weights.json") != spec["parent_lock"]:
        raise ValueError("Parent checkpoints differ from registration")
    for name, hsh in spec["code"].items():
        if digest(ROOT/name) != hsh:
            raise ValueError(f"Registered source changed: {name}")
    return spec


def rms(a):
    return float(np.sqrt(np.mean(np.square(a, dtype=np.float64))))


def fields(shape, scene, draw):
    noise_seed, geometry_seed = np.random.SeedSequence([ROOT_SEED,scene,draw]).spawn(2)
    noise = np.random.default_rng(noise_seed).standard_normal(shape).astype(np.float32)
    rng = np.random.default_rng(geometry_seed)
    h, w = shape[:2]
    y, x = np.mgrid[:h,:w]
    x, y = x/w-.5, y/h-.5
    center = rng.uniform(10,32,2)*rng.choice([-1,1],2)
    angle = rng.uniform(0,2*np.pi)
    centers = [center,center+rng.uniform(1,3.5)*np.array([np.cos(angle),np.sin(angle)])]
    if scene%3 == 0:
        centers.append(center + [-12,10])
    truth = []
    cycles, amplitudes, phases = [], [], []
    for ky,kx in centers:
        qyy,qxx = rng.uniform(-3,3,2)
        qxy = rng.uniform(-1.5,1.5)
        truth.append(dict(ky=ky,kx=kx,qxx=qxx,qyy=qyy,qxy=qxy))
        cycles.append(ky*y+kx*x+qyy*y*y+qxx*x*x+qxy*x*y)
        amplitudes.append(rng.uniform(.08,.2,3))
        phases.append(rng.uniform(-np.pi,np.pi,3))
    return dict(noise=noise, truth=truth, base=np.stack(cycles,axis=-1), cubic=9*x**3-7*y**3,
                envelope=.7+.45*np.cos(2*np.pi*(.7*x+.45*y)), plane=np.stack([np.ones_like(x),x,y],axis=-1),
                amplitudes=np.array(amplitudes), phases=np.array(phases))


def phase_field(shared, cubic):
    phase = shared["base"]
    if cubic:
        phase = phase + shared["cubic"][:,:,None]
    return 2*np.pi*phase


def make_stripes(shared):
    stripes = {}
    for cell,(cubic,variable) in CELLS.items():
        phase = phase_field(shared,cubic)
        waves = np.cos(phase[:,:,:,None]+shared["phases"])*shared["amplitudes"]
        stripe = waves.sum(axis=2)
        if variable:
            stripe *= shared["envelope"][:,:,None]
        raw_rms = rms(stripe)
        if cell == "QF":
            target_rms = raw_rms
        scale = target_rms/raw_rms
        stripes[cell] = ((scale*stripe).astype(np.float32), scale)
    return stripes


def trace_front(decoded):
    """Read actual validation returns of the locked estimator, without changing its decisions."""
    counts = Counter()
    code = _validate_model.__code__
    def observe(frame,event,result):
        if event != "return" or frame.f_code is not code:
            return
        local = frame.f_locals
        if result is not None:
            counts["accepted"] += 1
        elif "benefit" not in local:
            counts["amplitude_condition_or_spacing"] += 1
        elif "block_benefits" not in local:
            counts["global_gain"] += 1
        elif "coherence" not in local:
            counts["regional_gain"] += 1
        else:
            counts["coherence_or_support"] += 1
    previous = sys.getprofile()
    sys.setprofile(observe)
    try:
        filtered, peaks = estimate_interference_joint(decoded)
    finally:
        sys.setprofile(previous)
    return filtered, peaks, dict(counts)


def supplied_geometry_fit(decoded, shared, cubic, variable):
    """Use supplied phase and optional envelope. Estimate all RGB coefficients from the decoded observation."""
    phase = phase_field(shared,cubic)
    periodic = np.stack([np.cos(phase),np.sin(phase)], axis=-1)
    if variable:
        periodic *= shared["envelope"][:,:,None,None]
    h,w = decoded.shape[:2]
    periodic = periodic.reshape(h*w,-1)
    design = np.column_stack([shared["plane"].reshape(-1,3),periodic])
    weight = (np.hanning(h)[:,None]*np.hanning(w)[None,:]).reshape(-1,1)
    gram = design.T@(weight*design)
    coeff = np.linalg.solve(gram + 1e-10*np.eye(len(gram)), design.T@(weight*decoded.reshape(-1,3)))
    return (decoded.reshape(-1,3) - periodic@coeff[3:]).reshape(h,w,3).astype(np.float32)


def run_cell(clean, shared, stripe, scale, cell, control, models, folder):
    raw = compose(clean, shared["noise"], stripe, SIGMA, True)
    decoded, stream = encode(raw,QUALITY,SAMPLING)
    filtered, peaks, attempts = trace_front(decoded)
    detected = matching(shared["truth"],peaks)
    cubic, variable = CELLS[cell]
    fixed_geometry = supplied_geometry_fit(decoded, shared, False, False)
    phase_geometry = supplied_geometry_fit(decoded, shared, True, False) if cubic else fixed_geometry
    full_geometry = supplied_geometry_fit(decoded, shared, cubic, True) if variable else phase_geometry
    scores = {k:metrics(a,clean) for k,a in (("input",decoded),("front",filtered),("known_quadratic",fixed_geometry),
                                            ("known_phase",phase_geometry),("known_full",full_geometry))}
    def features(image):
        return tensor_features(input_array(image)).contiguous(memory_format=torch.channels_last)
    inputs = {"B":features(decoded), "D":features(filtered), "oracle_D":features(full_geometry)}
    inputs["raw_D"] = inputs["B"]
    images = {"front":filtered}
    for label,tensor in inputs.items():
        arm = "B" if label=="B" else "D"
        for seed in SEEDS:
            output = infer(models[arm,seed],tensor)
            scores[f"{label}_{seed}"] = metrics(output,clean)
            if folder and label in ("B","D") and seed==511:
                images[label] = output
    if folder:
        folder.mkdir(parents=True,exist_ok=True)
        (folder/"input.jpg").write_bytes(stream)
        for name,arr in images.items():
            save(folder/f"{name}.png",arr)
    before = clean + shared["noise"]*(SIGMA/255) + stripe
    effective = rms(decoded-control)
    return dict(cell=cell, jpeg_sha256=sha256(stream).hexdigest(), stripe_rms=rms(stripe), energy_scale=scale,
                clipped_fraction=float(((before<0)|(before>1)).mean()), effective_stripe_rms=effective,
                counterfactual_energy_reduction=1-(rms(filtered-control)/effective)**2,
                attempts=attempts, detection=detected, peaks=peaks, scores=scores)


def run(start, stop):
    spec = checked_protocol()
    if not 0 <= start < stop <= len(spec["scenes"]):
        raise ValueError("Invalid half-open scene range")
    signature = digest(OUT/"protocol.json")
    models = {(arm,s):load_arm(arm,s) for arm,s in product(("B","D"),SEEDS)}
    (OUT/"cases").mkdir(exist_ok=True)
    for scene in spec["scenes"][start:stop]:
        idx = scene["id"]
        clean = reference(scene)
        for draw in range(DRAWS):
            dest = OUT/"cases"/f"{idx:02}_{draw}.json"
            if dest.exists():
                old = json.loads(dest.read_text())
                if (old["protocol"], old["scene"], old["draw"], [r["cell"] for r in old["rows"]]) != (
                        signature,idx,draw,list(CELLS)):
                    raise ValueError(f"Incompatible existing scores: {dest}")
                continue
            shared = fields(clean.shape,idx,draw)
            stripes = make_stripes(shared)
            base = compose(clean,shared["noise"],stripes["QF"][0],SIGMA,False)
            control, stream = encode(base,QUALITY,SAMPLING)
            rows = []
            for cell,(stripe,scale) in stripes.items():
                folder = OUT/"example"/cell if (idx,draw)==(0,0) else None
                rows.append(run_cell(clean,shared,stripe,scale,cell,control,models,folder))
            if (idx,draw)==(0,0):
                save(OUT/"example/reference.png",clean)
            write_json(dest, dict(protocol=signature,scene=idx,draw=draw,category=scene["category"],
                                  reference_sha256=scene["sha256"],control_jpeg_sha256=sha256(stream).hexdigest(),
                                  gaussian_sha256=sha256(shared["noise"].tobytes()).hexdigest(),truth=shared["truth"],rows=rows))
        print(f"Finished {idx+1} / {len(spec['scenes'])} scenes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("register")
    run_args = sub.add_parser("run")
    run_args.add_argument("--start", type=int, default=0)
    run_args.add_argument("--stop", type=int, default=2*PER_CLASS)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.command == "register":
        register()
    else:
        run(args.start,args.stop)
