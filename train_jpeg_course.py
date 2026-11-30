"""Prepare real DSP features, then fine-tune three matched local CourseCNNs."""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import argparse
import io
import json

import numpy as np
from PIL import Image
import torch

from benchmark_final import synthesize
from benchmark_refined import digest, resize
from jpeg_restoration import RUN, ROOT, VARIANTS, features, make_model, predict, select_channels, tensor_features
from joint_spectral import estimate_interference_joint
from utils.metrics import calculate_psnr


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def encode(obs, quality, sampling):
    memory = io.BytesIO()
    Image.fromarray(np.rint(obs.clip(0, 1)*255).astype("uint8")).save(
        memory, format="JPEG", quality=quality, subsampling=sampling)
    memory.seek(0)
    with Image.open(memory) as image:
        decoded = np.asarray(image.convert("RGB"), dtype="float32") / 255
    return decoded, memory.getvalue()


def observe(clean, seed, index, repeat, stripes):
    target = "clipped_close" if stripes else "gaussian"
    _, obs, meta = next(case for case in synthesize(clean, seed, index, repeat) if case[0] == target)
    return np.rint(obs.clip(0, 1)*255)/255, meta


def cache_path(i, j):
    return RUN / "cache" / f"{i:02}_{j}.npz"


def prepare(start, stop):
    for i in range(start, stop):
        path = ROOT / f"data/test_clean/{i:04}.png"
        clean = resize(path)
        for j in range(3 if i < 30 else 2):
            output = cache_path(i, j)
            if output.exists():
                continue
            seed = 241100+i*101+j
            rng = np.random.default_rng(seed)
            repeat = (i+j)%2
            stripes = (i+3*j)%7 != 0
            obs, _ = observe(clean, seed, i, repeat, stripes)
            quality = int(rng.choice([50, 60, 70, 80, 90, 95]))
            sampling = int(rng.choice([0, 2, 2, 2]))
            decoded, _ = encode(obs, quality, sampling)
            filtered, _ = estimate_interference_joint(decoded)
            tmp = output.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(f, decoded=np.rint(decoded*255).astype("uint8"), filtered=filtered,
                         quality=quality, sampling=sampling, stripes=stripes, seed=seed, repeat=repeat,
                         source_sha256=digest(path))
            tmp.replace(output)
        print("Prepared", path.name, flush=True)


def dataset(indices, count):
    data = []
    for i in indices:
        path = ROOT / f"data/test_clean/{i:04}.png"
        clean = resize(path)
        for j in range(count):
            with np.load(cache_path(i, j)) as sample:
                assert str(sample["source_sha256"]) == digest(path)
                data.append((features(sample["decoded"].astype("float32")/255, sample["filtered"]), clean))
    return data


def train(start, stop):
    training = dataset(range(30), 3)
    validation = dataset(range(30, 40), 2)
    state_path = RUN / "training_state.pt"
    if bool(start) != state_path.exists():
        raise ValueError("Use the next step from the saved training state")
    torch.manual_seed(2411)
    torch.use_deterministic_algorithms(True)
    history = []
    models = {v:make_model(v) for v in VARIANTS}
    optimizers = {v:torch.optim.AdamW(m.parameters(), lr=.00035) for v,m in models.items()}
    best = dict.fromkeys(VARIANTS, -100.)
    best_states = {}
    if start:
        state = torch.load(state_path, weights_only=True, map_location="cpu")
        assert state["step"] == start
        history, best, best_states = state["history"], state["best"], state["best_states"]
        for v in VARIANTS:
            models[v].load_state_dict(state["models"][v])
            optimizers[v].load_state_dict(state["optimizers"][v])
    for step in range(start+1, stop+1):
        rng = np.random.default_rng(24110000 + step)
        inputs, targets = [], []
        for k in range(8):
            feat, clean = training[rng.integers(len(training))]
            h,w = clean.shape[:2]
            y,x = rng.integers(h-47),rng.integers(w-47)
            rotations, flip = rng.integers(4), rng.random()<.5
            for a, dest in ((feat,inputs), (clean,targets)):
                crop = np.rot90(a[y:y+48,x:x+48], rotations)
                dest.append((crop[:,::-1] if flip else crop).transpose(2,0,1))
        inputs = torch.from_numpy(np.stack(inputs))
        targets = torch.from_numpy(np.stack(targets))
        for v, model in models.items():
            optim = optimizers[v]
            optim.param_groups[0]["lr"] = float(.00004 + .00031 * (1+np.cos(np.pi*step/900))/2)
            optim.zero_grad(set_to_none=True)
            loss = (model(select_channels(inputs, v))-targets).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optim.step()
        if step % 150 == 0:
            scores = {}
            for v, model in models.items():
                scores[v] = float(np.mean([calculate_psnr(predict(model, tensor_features(f), v), c)
                                            for f,c in validation]))
                if scores[v] > best[v]:
                    best[v] = scores[v]
                    best_states[v] = dict(model={k:a.clone() for k,a in model.state_dict().items()},
                                          variant=v, step=step, validation_psnr=best[v])
            history.append(dict(step=step, scores=scores))
            print(history[-1], flush=True)
    tmp = state_path.with_suffix(".tmp")
    torch.save(dict(step=stop, history=history, best=best, best_states=best_states,
                    models={v:m.state_dict() for v,m in models.items()},
                    optimizers={v:o.state_dict() for v,o in optimizers.items()}), tmp)
    tmp.replace(state_path)
    if stop == 900:
        for v in VARIANTS:
            path = RUN / (v+".pt")
            tmp = path.with_suffix(".tmp")
            torch.save(best_states[v], tmp)
            tmp.replace(path)
        write_json(RUN / "selection.json", dict(selected=max(best, key=best.get), best=best, history=history,
                   training_images=30, train_observations=len(training), validation_images=10,
                   validation_observations=len(validation), steps=900, batch_size=8, patch=48,
                   checkpoint_hashes={v:digest(RUN/(v+".pt")) for v in VARIANTS}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare","train"])
    p.add_argument("start", type=int)
    p.add_argument("stop", type=int)
    args = p.parse_args()
    torch.set_num_threads(4)
    (RUN/"cache").mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare" and 0 <= args.start < args.stop <= 40:
        prepare(args.start,args.stop)
    elif args.stage == "train" and 0 <= args.start < args.stop <= 900 and args.start%150==args.stop%150==0:
        train(args.start,args.stop)
    else:
        p.error("prepare ranges use indices 0..40; train ranges use multiples of 150 up to 900")
