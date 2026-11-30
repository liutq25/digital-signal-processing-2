"""Replay the paired stimuli, primary comparison and classroom example from saved records."""
from hashlib import sha256
import json
import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
from PIL import Image
import torch

from benchmark_final import matching
from factorial_confirm import reference
from factorial_infer import load_arm, restore
from jpeg_decode import read_observation
from stripe_ablation import CELLS, DRAWS, OUT, PARENT, QUALITY, ROOT_SEED, SAMPLING, SEEDS, SIGMA, digest, fields
from stripe_ablation_stats import load_packets
from train_jpeg_course import encode, write_json


def reconstruct(clean, params, cell):
    cubic, variable = CELLS[cell]
    h,w = clean.shape[:2]
    y,x = np.ogrid[:h,:w]
    y,x = y/h-.5,x/w-.5
    stripe = np.zeros_like(clean,dtype=np.float64)
    for i,p in enumerate(params["truth"]):
        cycles = p["ky"]*y + p["kx"]*x + p["qyy"]*y**2 + p["qxx"]*x**2 + p["qxy"]*x*y
        if cubic:
            cycles = cycles + (9*x**3-7*y**3)
        for channel in range(3):
            stripe[:,:,channel] += params["amplitudes"][i,channel]*np.cos(2*np.pi*cycles + params["phases"][i,channel])
    if variable:
        stripe *= (.7+.45*np.cos(2*np.pi*(.7*x+.45*y)))[:,:,None]
    return stripe


def replay_example(rows):
    models = {(arm,seed):load_arm(arm,seed) for arm in ("B","D") for seed in SEEDS}
    for row in rows:
        folder = OUT/"example"/row["cell"]
        if digest(folder/"input.jpg") != row["jpeg_sha256"]:
            raise ValueError("Incorrect displayed input")
        image = read_observation(folder/"input.jpg")
        for (arm,seed),model in models.items():
            output, peaks = restore(image,arm,model)
            if arm=="D" and peaks!=row["peaks"]:
                raise ValueError("Deployment and instrumented estimator differ")
            if seed==511:
                with Image.open(folder/f"{arm}.png") as im:
                    np.testing.assert_array_equal(np.asarray(im),np.rint(output.clip(0,1)*255).astype("uint8"))
            yield row, arm, seed, output


def main():
    spec,packets = load_packets()
    summary = json.loads((OUT/"summary.json").read_text())
    if summary["protocol"] != digest(OUT/"protocol.json"):
        raise ValueError("Analysis signature differs")
    old = json.loads((PARENT/"protocol.json").read_text())
    new_hashes = {s["sha256"] for s in spec["scenes"]}
    if (len(new_hashes)!=len(spec["scenes"]) or new_hashes.intersection(s["sha256"] for s in old["scenes"])
            or new_hashes.intersection(old["input_source_hashes"].values())):
        raise ValueError("Overlapping image files")
    direct = []
    seen_noise = set()
    cases, replayed = 0, 0
    replay_error = 0.
    same_front = {}
    input_error = 0.
    for scene in spec["scenes"]:
        idx = scene["id"]
        clean = reference(scene)
        scene_gaps = []
        for draw in range(DRAWS):
            packet = packets[idx*DRAWS+draw]
            shared = fields(clean.shape,idx,draw)
            if packet["truth"] != shared["truth"]:
                raise ValueError("Changed carrier parameters")
            seed = np.random.SeedSequence([ROOT_SEED,idx,draw]).spawn(2)[0]
            noise = np.random.default_rng(seed).standard_normal(clean.shape).astype("float32")
            noise_hash = sha256(noise.tobytes()).hexdigest()
            if noise_hash != packet["gaussian_sha256"] or noise_hash in seen_noise:
                raise ValueError("Unexpected Gaussian field")
            seen_noise.add(noise_hash)
            noisy = clean + noise*(SIGMA/255)
            base = np.rint(np.clip(noisy,0,1)*255)/255
            _,stream = encode(base,QUALITY,SAMPLING)
            if sha256(stream).hexdigest() != packet["control_jpeg_sha256"]:
                raise ValueError("Counterfactual JPEG differs")
            raw = {k:reconstruct(clean,shared,k) for k in CELLS}
            power = np.mean(raw["QF"]**2)
            gaps = {}
            for row in packet["rows"]:
                cell = row["cell"]
                scale = np.sqrt(power/np.mean(raw[cell]**2))
                np.testing.assert_allclose(scale,row["energy_scale"],rtol=1e-10)
                stripe = (scale*raw[cell]).astype("float32")
                measured = np.rint(np.clip(noisy+stripe,0,1)*255)/255
                image,stream = encode(measured,QUALITY,SAMPLING)
                if sha256(stream).hexdigest() != row["jpeg_sha256"]:
                    raise ValueError(f"Stimulus bytes differ: {idx}/{draw}/{cell}")
                mse = np.mean((image.astype(float)-clean)**2)
                psnr = -10*np.log10(mse)
                input_error = max(input_error,abs(psnr-row["scores"]["input"]["psnr"]))
                if matching(shared["truth"],row["peaks"]) != row["detection"]:
                    raise ValueError("Center matching differs")
                scores = row["scores"]
                gaps[cell] = np.mean([scores[f"D_{s}"]["psnr"]-scores[f"B_{s}"]["psnr"] for s in SEEDS])
                if not row["peaks"]:
                    if any(scores[f"D_{s}"]!=scores[f"raw_D_{s}"] for s in SEEDS) or scores["front"]!=scores["input"]:
                        raise ValueError("No-peak paths must agree")
                    same_front[cell] = same_front.get(cell,0)+1
                if not CELLS[cell][0] and scores["known_phase"]!=scores["known_quadratic"]:
                    raise ValueError("Phase diagnostic mismatch")
                if not CELLS[cell][1] and scores["known_full"]!=scores["known_phase"]:
                    raise ValueError("Envelope diagnostic mismatch")
                cases += 1
            scene_gaps.append(gaps["QV"]-gaps["CF"])
            if (idx,draw)==(0,0):
                with Image.open(OUT/"example/reference.png") as im:
                    np.testing.assert_array_equal(np.asarray(im),np.rint(clean*255).astype("uint8"))
                for row,arm,s,out in replay_example(packet["rows"]):
                    psnr = -10*np.log10(np.mean((out.astype(np.float64)-clean)**2))
                    replay_error = max(replay_error,abs(psnr-row["scores"][f"{arm}_{s}"]["psnr"]))
                    replayed += 1
        direct.append(np.mean(scene_gaps))
    values = np.array(direct)
    reported = summary["effects"]["phase_loss_minus_envelope_loss"]
    np.testing.assert_allclose(values,reported["by_scene"],rtol=0,atol=1e-10)
    rng = np.random.default_rng(88217)
    resamples = [rng.choice(values[[s["category"]==cat for s in spec["scenes"]]],
                            (10000,sum(s["category"]==cat for s in spec["scenes"])),replace=True)
                 for cat in ("ants","bees")]
    ci = np.percentile(np.hstack(resamples).mean(axis=1),[2.5,97.5])
    np.testing.assert_allclose(ci,reported["ci95"],rtol=0,atol=1e-10)
    np.testing.assert_allclose(values.mean(),reported["mean"],rtol=0,atol=1e-10)
    if replay_error > 1e-4 or input_error > 1e-4:
        raise ValueError("PSNR replay exceeds numerical tolerance")
    result = dict(passed=True,protocol_sha256=digest(OUT/"protocol.json"),summary_sha256=digest(OUT/"summary.json"),
                  regenerated_jpegs=cases,matched_control_jpegs=len(seen_noise),distinct_sources=len(new_hashes),
                  max_recomputed_input_psnr_error_db=input_error,standalone_example_forwards=replayed,
                  max_deployment_psnr_error_db=replay_error,primary_and_interval_recomputed=True,
                  decoded_no_peak_bypass_identity_cases=same_front)
    write_json(OUT/"audit.json",result)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
