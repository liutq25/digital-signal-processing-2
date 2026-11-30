"""Calibrate both training severity tiers per scene and fit the missing factorial cells."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import cv2
import numpy as np
from PIL import Image
import torch
from threadpoolctl import threadpool_limits

from factorial_infer import load_arm
from fetch_paired_moire import digest, pin, write_json
from prepare_moire_strength import DATA, DESIGN, OUT, PLAN, PREVIOUS, ROOT
from train_moire_ablation import (CACHE as OLD_CACHE, INPUTS, OUT as OLD_OUT, PLAN as OLD_PLAN,
                                  atomic_save, batch_for_step, checked, frequency_input,
                                  lock_fit as old_fit_lock, psnr8, sigma)


MODES = PLAN["modes"]
SEEDS = PLAN["seeds"]
ARMS = [f"{arm}_{mode}" for arm in PLAN["arms"] for mode in MODES]
NEW = {f"{arm}_{mode}": f"{source}_{mode}" for arm, source in
       (("synthetic_high", "synthetic"), ("real_low", "real")) for mode in MODES}
OLD = {f"{arm}_{mode}": f"{source}_{mode}" for arm, source in
       (("real_high", "real"), ("synthetic_low", "synthetic")) for mode in MODES}
WEIGHTS = OUT / "weights"


def read(path):
    return json.loads(path.read_bytes())


def training_lock():
    origin = old_fit_lock()
    manifests = {}
    for seed in SEEDS:
        record = OLD_OUT / "weights" / f"seed_{seed}.json"
        state = read(record)
        if state["lock"] != origin:
            raise ValueError("Different historical training run")
        for arm in OLD.values():
            if digest(OLD_OUT / "weights" / f"{arm}_{seed}.pt") != state["weights"][arm]:
                raise ValueError("Historical anchor weights changed")
        manifests[str(seed)] = digest(record)
    path = OUT / "training_lock_v2.json"
    pin(path, dict(design_sha256=digest(DESIGN), code_sha256=digest(Path(__file__)), origin=origin,
                   training_inputs_sha256=digest(OLD_OUT / "training_inputs.json"), anchors=manifests,
                   source_sha256=digest(PREVIOUS / "sources.json"), original_plan_sha256=digest(PREVIOUS / "design.json"),
                   quantization="If a shared half-level crossing prevents the 0.05 dB match, split only its one-code ties in a fixed pseudorandom order. Initial failure on training scene pair_02/0063 before any model fitting.",
                   reproducibility="Replay all 480 updates of the original real_fft seed 511 before fitting; compare tensors."))
    return digest(path)


def linear_generator(target, layer_path):
    h, w = target.shape[:2]
    with Image.open(layer_path) as layer:
        lw, lh = layer.size
        scale = max(w/lw, h/lh)
        width, height = max(w, round(lw*scale)), max(h, round(lh*scale))
        x, y = (width-w)//2, (height-h)//2
        field = np.array(layer.convert("RGB").resize((width,height), Image.Resampling.BILINEAR)
                         .crop((x,y,x+w,y+h)), dtype=np.float64)
    field -= field.mean(axis=(0,1))
    rms = np.sqrt(np.mean(field**2))
    if not rms:
        raise ValueError("Constant moire pattern")
    field = np.clip(field/rms, -3, 3)
    encoded = target.astype(np.float64)/255
    linear = np.where(encoded <= .04045, encoded/12.92, ((encoded+.055)/1.055)**2.4)

    def render(gain):
        signal = np.clip(linear*(1+gain*field), 0, 1)
        rgb = np.where(signal <= .0031308, 12.92*signal, 1.055*signal**(1/2.4)-.055)
        return np.rint(rgb*255).astype(np.uint8)
    return render


def residual_generator(target, image):
    delta = np.subtract(image, target, dtype=np.float64)

    def render(gain):
        return np.rint(np.clip(target + gain*delta, 0, 255)).astype(np.uint8)
    return render


def match(target, render, target_db):
    # Absolute quantized error is monotone for both a positive gain and a fixed residual direction.
    target_mse = 255**2 * 10**(-target_db/10)
    lower, upper = 0., 1.
    best, best_gain, best_error = None, None, math.inf
    gain = upper
    bracketed = False
    for _ in range(48):
        candidate = render(gain)
        residual = np.subtract(candidate, target, dtype=np.float32)
        mse = float(np.mean(residual*residual, dtype=np.float64))
        distance = abs(10*math.log10(mse/target_mse)) if mse else math.inf
        if distance < best_error:
            best, best_gain, best_error = candidate, gain, distance
        if distance <= .0025:
            break
        if mse >= target_mse:
            upper, bracketed = gain, True
        else:
            lower = gain
        if not bracketed:
            upper *= 2
        gain = (lower+upper)/2 if bracketed else upper
    tie_count = 0
    if best_error > PLAN["match_tolerance_db"] and bracketed:
        below, above = render(lower), render(upper)
        lo_error = np.subtract(below,target,dtype=np.int32).ravel()
        hi_error = np.subtract(above,target,dtype=np.int32).ravel()
        jumps = hi_error**2 - lo_error**2
        changed = np.flatnonzero(jumps)
        if not len(changed) or np.any(jumps[changed]<0) or np.max(np.abs(hi_error[changed]-lo_error[changed]))!=1:
            raise ValueError("Expected adjacent monotone 8-bit quantization ties")
        order = np.random.default_rng(739391).permutation(changed)
        cumulative = np.r_[0,np.cumsum(jumps[order],dtype=np.int64)]
        required = target_mse*target.size - np.sum(lo_error**2,dtype=np.int64)
        stop = int(np.searchsorted(cumulative,required))
        tie_count = min((max(0,min(len(order),i)) for i in (stop-1,stop)),key=lambda i:abs(cumulative[i]-required))
        best = below.copy()
        take = order[:tie_count]
        best.ravel()[take] = above.ravel()[take]
        best_gain = (lower+upper)/2
        best_error = abs(psnr8(best,target)-target_db)
    if best is None or best_error > PLAN["match_tolerance_db"]:
        raise ValueError(f"Quantized energy match missed target {target_db:.4f} dB by {best_error:.4f} dB")
    return best, best_gain, tie_count


def error_profile(image, target):
    residual = np.subtract(image, target, dtype=np.float32)
    square = residual*residual
    h, w = square.shape[:2]
    patch_mse = square.reshape(h//64,64,w//64,64,3).mean(axis=(1,3,4),dtype=np.float64)
    mse = float(patch_mse.mean())
    bias = residual.mean(axis=(0,1), dtype=np.float64)
    bias_mse = float(np.mean(bias*bias))
    clipped = ((image==0)&(target!=0)) | ((image==255)&(target!=255))
    return (dict(psnr=10*math.log10(255**2/mse), mean_color_rmse=math.sqrt(bias_mse),
                 spatial_rmse=math.sqrt(max(0.,mse-bias_mse)), newly_at_endpoint=float(clipped.mean())),
            np.sqrt(patch_mse))


def calibrate(target, original, layer):
    render = linear_generator(target, layer)
    if not np.array_equal(render(.15), original["synthetic_raw"]):
        raise ValueError("Original synthetic pixels do not reproduce at gain 0.15")
    obs = {name: original[k] for name, k in OLD.items()}
    target_db = {k: psnr8(im,target) for k,im in obs.items()}
    if target_db["real_high_raw"] >= target_db["synthetic_low_raw"]:
        raise ValueError("Severity tiers are reversed on this training scene")
    ties = {}
    obs["synthetic_high_raw"], strong_gain, ties["synthetic_high_raw"] = match(target,render,target_db["real_high_raw"])
    obs["real_low_raw"], attenuation, ties["real_low_raw"] = match(target,residual_generator(target,obs["real_high_raw"]),target_db["synthetic_low_raw"])
    post = {}
    for arm, anchor in (("synthetic_high","real_high"),("real_low","synthetic_low")):
        filtered = frequency_input(obs[arm+"_raw"])
        post_target = target_db[anchor+"_fft"]
        calibrated, factor, ties[arm+"_fft"] = match(target,residual_generator(target,filtered),post_target)
        obs[arm+"_fft"] = calibrated
        post[arm] = dict(gain=factor, before_psnr=psnr8(filtered,target), anchor_psnr=post_target)
    profiles, patches = {}, {}
    for key, im in obs.items():
        profiles[key], patches[key] = error_profile(im,target)
    patch_checks = {}
    for tier in ("high","low"):
        for mode in MODES:
            name = tier+"_"+mode
            a, b = "real_"+name, "synthetic_"+name
            deviation = np.abs(patches[a]-patches[b])
            patch_checks[name] = dict(scene_gap_db=profiles[a]["psnr"]-profiles[b]["psnr"],
                                      patch_abs_rmse_median=float(np.median(deviation)),
                                      patch_abs_rmse_p90=float(np.percentile(deviation,90)))
    if any(abs(r["scene_gap_db"])>PLAN["match_tolerance_db"] for r in patch_checks.values()):
        raise ValueError("Calibration does not reproduce on saved 8-bit arrays")
    arrays = {slot: obs[arm] for arm, slot in NEW.items()}
    arrays["levels"] = np.array([sigma(arrays[slot]) for slot in INPUTS], np.float32)
    return arrays, dict(linear_light_gain=strong_gain, capture_residual_fraction=attenuation,
                        after_fft=post, profiles=profiles, matches=patch_checks,upper_tie_counts=ties)


def training_data(lock):
    cache = DATA / "training_crops_v2"
    cache.mkdir(parents=True, exist_ok=True)
    scenes = read(OLD_OUT/"training_inputs.json")["scenes"]
    layers = read(PREVIOUS/"sources.json")["train_layers"]
    if len(scenes)!=84 or set(scenes)!=set(layers):
        raise ValueError("Training scenes and layers differ")
    cases, anchors, measurements = [], [], {}
    for i, (key, meta) in enumerate(scenes.items(),1):
        filename = key.replace("/","-")+".npz"
        source, dest = OLD_CACHE/filename, cache/filename
        if digest(source)!=meta["cache_sha256"]:
            raise ValueError(f"Historical training crop changed: {key}")
        info_path = dest.with_suffix(".json")
        with np.load(source, allow_pickle=False) as original:
            target, real_fft = original["target"], original["real_fft"]
            if not info_path.exists():
                original_images = {name: original[name] for name in INPUTS}
                additions, log = calibrate(target,original_images,checked(layers[key]))
                tmp = dest.with_suffix(".part")
                with tmp.open("wb") as stream:
                    np.savez(stream,**additions)
                tmp.replace(dest)
                write_json(info_path,dict(id=key, lock=lock, cache_sha256=digest(dest), **log))
            metadata = read(info_path)
            if metadata["lock"]!=lock or metadata["id"]!=key or digest(dest)!=metadata["cache_sha256"]:
                raise ValueError("New training cache changed")
            with np.load(dest, allow_pickle=False) as saved:
                cases.append(dict(target=target, **{k:saved[k] for k in (*INPUTS,"levels")}))
            anchor_level = original["levels"][INPUTS.index("real_fft")]
            anchors.append(dict(target=target, levels=np.full(len(INPUTS),anchor_level,dtype=np.float32),
                                **dict.fromkeys(INPUTS,real_fft)))
        measurements[key] = metadata
        if i%14==0:
            print("Calibrated training scenes",i,"/",len(scenes),flush=True)
    pin(OUT/"matching.json",dict(training_lock=lock,scenes=measurements))
    return cases, anchors


def run_schedule(cases, mapping, seed, lock, *, replay=False):
    tag = "anchor_replay" if replay else f"seed_{seed}"
    result = WEIGHTS / (tag+".json")
    if result.exists():
        record = read(result)
        if record["lock"]!=lock or set(record["weights"])!=(set() if replay else set(mapping)):
            raise ValueError("Different completed training schedule")
        if replay and record.get("max_parameter_difference",1)>1e-5:
            raise ValueError("Invalid historical replay")
        if any(digest(WEIGHTS/f"{arm}_{seed}.pt")!=h for arm,h in record["weights"].items()):
            raise ValueError("Trained checkpoint differs from record")
        return
    torch.manual_seed(seed)
    nets = {arm:load_arm("B",511).train() for arm in mapping}
    opts = {arm:torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01) for arm,net in nets.items()}
    steps, batch_size = OLD_PLAN["steps"], OLD_PLAN["batch"]
    rng = np.random.default_rng(np.random.SeedSequence([seed,814]))
    order = np.concatenate([rng.permutation(len(cases)) for _ in range(math.ceil(steps*batch_size/len(cases)))])
    partial = WEIGHTS / (tag+"_resume.pt")
    first, trace = 1, []
    if partial.exists():
        saved = torch.load(partial,weights_only=True,map_location="cpu")
        if saved["lock"]!=lock or saved["tag"]!=tag:
            raise ValueError("Different interrupted schedule")
        for arm in mapping:
            nets[arm].load_state_dict(saved["models"][arm])
            opts[arm].load_state_dict(saved["optimizers"][arm])
        first, trace = saved["step"]+1, saved["trace"]
    sums = dict.fromkeys(mapping,0.)
    for step in range(first,steps+1):
        batch,target = batch_for_step(cases,order[(step-1)*batch_size:step*batch_size],seed,step)
        lr = .00004+.00026*(1+math.cos(math.pi*(step-1)/(steps-1)))/2
        for arm,slot in mapping.items():
            model,opt = nets[arm],opts[arm]
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss = (model(batch[slot])-target).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sums[arm] += float(loss.detach())
        if step%80==0:
            trace.append(dict(step=step,mean_mse={k:v/80 for k,v in sums.items()}))
            sums = dict.fromkeys(mapping,0.)
            atomic_save(partial,dict(tag=tag,lock=lock,step=step,trace=trace,
                models={k:v.state_dict() for k,v in nets.items()},optimizers={k:v.state_dict() for k,v in opts.items()}))
            if step%160==0:
                print(tag,step,"/",steps,flush=True)
    record = dict(lock=lock, seed=seed, steps=steps, weights={}, trace=trace)
    if replay:
        trained = nets["real_high_fft"].state_dict()
        old = torch.load(OLD_OUT/"weights/real_fft_511.pt",weights_only=True,map_location="cpu")["model"]
        gap = max(float((trained[k]-old[k]).abs().max()) for k in old)
        prior_loss = read(OLD_OUT/"weights/seed_511.json")["trace"]
        loss_gap = max(abs(a["mean_mse"]["real_high_fft"]-b["mean_mse"]["real_fft"]) for a,b in zip(trace,prior_loss))
        if gap>1e-5 or loss_gap>1e-7:
            raise ValueError(f"Historical recipe failed to reproduce: parameters {gap}, loss {loss_gap}")
        record.update(max_parameter_difference=gap,max_trace_mse_difference=loss_gap)
    else:
        for arm, net in nets.items():
            path = WEIGHTS / f"{arm}_{seed}.pt"
            atomic_save(path,dict(model=net.state_dict(),arm=arm,seed=seed,step=steps,lock=lock))
            record["weights"][arm] = digest(path)
    write_json(result,record)
    partial.unlink(missing_ok=True)


def weights_info(arm, seed):
    if arm in OLD:
        key,folder = OLD[arm], OLD_OUT/"weights"
    else:
        key,folder = arm, WEIGHTS
    path = folder/f"{key}_{seed}.pt"
    record = read(folder/f"seed_{seed}.json")
    if digest(path)!=record["weights"][key]:
        raise ValueError(f"Weight mismatch for {arm}/{seed}")
    return path, record["weights"][key]


def load_models():
    lock = training_lock()
    if any(read(WEIGHTS/f"seed_{seed}.json")["lock"]!=lock for seed in SEEDS):
        raise ValueError("Training lock changed")
    models = {}
    for arm in ARMS:
        for seed in SEEDS:
            path,_ = weights_info(arm,seed)
            state = torch.load(path,map_location="cpu",weights_only=True)
            if (state["arm"],state["seed"],state["step"])!=(OLD.get(arm,arm),seed,OLD_PLAN["steps"]):
                raise ValueError("Wrong arm, seed or training budget")
            net = load_arm("B",511)
            net.load_state_dict(state["model"])
            models[arm,seed] = net.eval()
    return models


def fit():
    lock = training_lock()
    WEIGHTS.mkdir(parents=True,exist_ok=True)
    cases,anchors = training_data(lock)
    torch.use_deterministic_algorithms(True)
    run_schedule(anchors,{"real_high_fft":"real_fft"},511,lock,replay=True)
    del anchors
    for seed in SEEDS:
        run_schedule(cases,NEW,seed,lock)


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    with threadpool_limits(limits=1,user_api="blas"):
        fit()
