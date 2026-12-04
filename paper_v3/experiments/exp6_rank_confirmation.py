"""Confirm the rank-dependent estimator on new photo identities and a separate stripe generator."""
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path

from paper_v3.experiments import exp1_positive_cone_ablation as exp
from paper_v3.experiments.exp4_regional_amplitude import score
from paper_v3.experiments.exp5_context_study import load_cnn, summarize
from paper_v3.src.adaptive_varpro import FROZEN_CONTEXT, estimate_rank_adaptive
from paper_v3.src.setup_workspace import compute_dhash
from fetch_paired_moire import digest, pin, write_json
from PIL import Image
import numpy as np
from scipy.ndimage import gaussian_filter


OUT = exp.V3_ROOT / "results/exp6"
ROOT = exp.REPO_ROOT
SEED = 360871


def choose_sources(folder):
    previous = set()
    thumbs = []
    def remember(path):
        with Image.open(path) as im:
            fp = int(compute_dhash(im), 16)
        previous.add(digest(path))
        thumbs.append(fp)
    for study in ("factorial","stripe_ablation","cubic"):
        for row in json.loads((ROOT / f"results/{study}/protocol.json").read_bytes())["scenes"]:
            if row["sha256"] not in previous:
                remember(folder / row["path"])
    data = json.loads((exp.V3_ROOT / "results/dataset_manifest.json").read_bytes())["splits"]
    for rows in data.values():
        for row in rows:
            if "sha256" in row:
                previous.add(row["sha256"])
            if row.get("dhash"):
                thumbs.append(int(row["dhash"], 16))
    prior = json.loads((exp.V3_ROOT / "results/exp5/protocol.json").read_bytes())["sources"]
    for phase in prior.values():
        for path in phase:
            remember(ROOT / path)
    for i in range(40):
        remember(ROOT / f"data/test_clean/{i:04}.png")
    def order(p):
        return sha256(("exp6-v1/" + p.relative_to(folder).as_posix()).encode()).digest()
    pools = [sorted((folder / category).glob("*.jpg"), key=order) for category in ("ants","bees")]
    candidates = [pool[i] for i in range(max(map(len,pools))) for pool in pools if i < len(pool)]
    chosen = []
    for path in candidates:
        hashed = digest(path)
        if hashed in previous:
            continue
        with Image.open(path) as im:
            if min(im.size) < 160:
                continue
            fp = int(compute_dhash(im),16)
        if any((fp ^ other).bit_count() <= 6 for other in thumbs):
            continue
        chosen.append({"path":path.relative_to(folder).as_posix(),"sha256":hashed,"dhash":f"{fp:016x}"})
        previous.add(hashed)
        thumbs.append(fp)
        if len(chosen) == 32:
            break
    if len(chosen) != 32:
        raise ValueError(f"Need 32 distinct fresh photos; found {len(chosen)} in {folder}")
    return chosen


def wave_field(y, x, rng):
    theta = rng.uniform(0, 2*np.pi)
    u = np.cos(theta)*y + np.sin(theta)*x
    v = np.cos(theta)*x - np.sin(theta)*y
    cycles = rng.uniform(13,26)*u + rng.uniform(-3,3)*u*v + rng.uniform(-7,7)*u**3
    phase = 2*np.pi*cycles + rng.uniform(0.15,0.90)*np.sin(2*np.pi*v) + rng.uniform(0,2*np.pi)
    axis = rng.uniform(0,2*np.pi)
    rgb = np.cos(axis + np.arange(3)*2*np.pi/3) + rng.uniform(-0.26,0.26)
    amp = rng.uniform(0.14,0.22) * (0.85+0.15*np.cos(2*np.pi*v + theta))
    return ((amp*np.cos(phase))[...,None] * rgb / np.linalg.norm(rgb)).astype(np.float32)


def cases(clean, i):
    rng = np.random.default_rng(np.random.SeedSequence([SEED,i]))
    yy, xx = np.mgrid[:256,:256]
    y, x = yy/256-0.5, xx/256-0.5
    size = (144, 168, 192)[i%3]
    top, left = rng.integers(0,257-size,size=2)
    if i % 2:
        mask = ((yy-top-size/2)**2+(xx-left-size/2)**2 <= (size/2)**2)
    else:
        mask = (yy>=top) & (yy<top+size) & (xx>=left) & (xx<left+size)
    envelope = gaussian_filter(mask.astype(np.float32), float(rng.uniform(1,4)))[...,None]
    material, artifact = wave_field(y,x,rng), wave_field(y,x,rng)
    shade = 1 + rng.uniform(-0.17,0.17)*x + rng.uniform(-0.17,0.17)*y
    wall = (shade[...,None] * rng.uniform(0.28,0.72,3) + material).clip(0,1).astype(np.float32)
    embedded = clean * (1-envelope) + wall * envelope
    zero = np.zeros_like(clean)
    noise, cubic = exp.stimuli(clean.shape, SEED+i, 0)
    sigma = int(rng.choice([12,18,25]))
    quality = int(rng.choice([70,80,90]))
    groups = (("plain",clean,zero),("full_texture",wall,zero),("embedded_texture",embedded,zero),
              ("global",clean,artifact),("mixed",embedded,artifact),("local",clean,envelope*material),
              ("CF",clean,cubic["CF"][0]),("CV",clean,cubic["CV"][0]))
    for group, target, signal in groups:
        obs, _ = exp.encode(exp.compose(target,noise,signal,sigma,True), quality, 2)
        yield group, target, obs, mask


def main():
    folder = Path(os.environ.get("DSP_INSECT_DATA", "D:/hymenoptera_data/val"))
    selected = choose_sources(folder)
    selection = json.loads((exp.V3_ROOT / "results/exp5/selection.json").read_bytes())
    if selection["config"] != asdict(FROZEN_CONTEXT):
        raise ValueError("Context thresholds differ from Exp5 selection")
    protocol = {"seed":SEED, "sources":selected,"inference":digest(exp.V3_ROOT/"src/adaptive_varpro.py"),
                "code":digest(Path(__file__)), "context":FROZEN_CONTEXT.__dict__,
                "criteria":"Mixed full and local ROI lower paired 95% bounds versus CNN > 0, local full mean > 0; "
                           "no full PSNR loss >1 dB on the three negatives; CF and CV separately have lower "
                           "95% paired bounds above -0.20 dB versus Exp4."}
    pin(OUT/"protocol.json",protocol)
    model = load_cnn()
    groups = {}
    for i, source in enumerate(selected):
        clean = exp.center_crop_256(folder / source["path"], 256)
        for group, target, obs, mask in cases(clean, i):
            out, peaks, info = estimate_rank_adaptive(obs, compare=True)
            alternatives = info.pop("alternatives")
            scores = {"input":score(obs,target,mask)}
            inputs = {"cnn":obs, **alternatives}
            for name, frame in inputs.items():
                if name != "cnn" and np.array_equal(frame,obs):
                    scores[name] = scores["cnn"]
                else:
                    rec = exp.infer(model, exp.tensor_features(exp.input_array(frame)))
                    scores[name] = score(rec,target,mask)
            branch = "previous" if info["branch"] == "rank2" else "context"
            np.testing.assert_array_equal(out, alternatives[branch])
            scores["adaptive"] = scores[branch]
            groups.setdefault(group,[]).append({"scene":source["path"],"branch":info["branch"],"peaks":len(peaks),
                                                "scores":scores})
        if (i+1)%8 == 0:
            print("Rank confirmation",i+1,"scenes",flush=True)
    result = {g:{"summary":summarize(rows),"rows":rows} for g,rows in groups.items()}
    summaries = {g:r["summary"]["adaptive"] for g,r in result.items()}
    passed = {
        "protection":all(summaries[g]["full_vs_cnn"]["worst"] >= -1 for g in ("plain","full_texture","embedded_texture")),
        "mixed":summaries["mixed"]["full_vs_cnn"]["ci95"][0] > 0,
        "local":summaries["local"]["inside_vs_cnn"]["ci95"][0] > 0 and summaries["local"]["full_vs_cnn"]["mean"] > 0,
        "cubic":all(summaries[g]["full_vs_previous"]["ci95"][0] > -0.20 for g in ("CF","CV")),
    }
    write_json(OUT/"confirmation.json",{"protocol_sha256":digest(OUT/"protocol.json"),"passed":passed,"groups":result})
    print("Rank-adaptive criteria",passed,flush=True)


if __name__ == "__main__":
    main()
