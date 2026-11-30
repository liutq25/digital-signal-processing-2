"""Independently check saved input bytes, pairing, checkpoints and primary contrasts."""
import hashlib
import json
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import torch
from PIL import Image

from benchmark_refined import digest, resize
from factorial_confirm import fields, reference, compose
from factorial_infer import load_arm, restore
from jpeg_decode import read_observation
from factorial_protocol import lock
from factorial_train import OUT, ROOT, SEEDS, ARMS, input_array
from joint_spectral import estimate_interference_joint
from restoration import suppress_periodic
from train_jpeg_course import cache_path, observe, encode, write_json


def check_training(protocol):
    """Verify the paired training inputs and the all-JPEG validation domain."""
    if digest(ROOT/"results/checkpoints/course_cnn.pth") != protocol["init_sha256"]:
        raise ValueError("Changed initial course checkpoint")
    count = 0
    rerun = []
    for i in range(40):
        path = ROOT / f"data/test_clean/{i:04}.png"
        if digest(path) != protocol["input_source_hashes"][f"{i:04}"]:
            raise ValueError("Changed training or validation image")
        clean = resize(path)
        for j in range(3 if i < 30 else 2):
            name = f"{i:02}_{j}"
            if digest(cache_path(i,j)) != protocol["paired_cache_hashes"][name]:
                raise ValueError("Changed original degradation")
            with np.load(cache_path(i,j)) as old, np.load(OUT/f"training_cache/{name}.npz") as new:
                raw,_ = observe(clean,int(old["seed"]),i,int(old["repeat"]),bool(old["stripes"]))
                jpeg,_ = encode(raw,int(old["quality"]),int(old["sampling"]))
                np.testing.assert_array_equal(np.rint(jpeg*255).astype("uint8"),old["decoded"])
                for k,a in (("A",raw if i<30 else jpeg),("B",jpeg),("D",old["filtered"])):
                    np.testing.assert_array_equal(new[k],input_array(a))
                if i>=30:
                    np.testing.assert_array_equal(new["C"],new["D"])
                if j == 0 and i in (0, 10, 20, 30, 39):
                    joint = estimate_interference_joint(raw if i<30 else jpeg)[0]
                    np.testing.assert_array_equal(input_array(joint),new["C"])
                    np.testing.assert_array_equal(input_array(suppress_periodic(jpeg)[0]),new["E"])
                    rerun.append(name)
            count += 1
    return dict(regenerated_pairs=count, checked_all_raw_inputs_and_joint_jpeg=True,
                checked_validation_target_domain=True, reexecuted_joint_and_bins=rerun)


def replay_models(scene, row):
    """Exercise the standalone deployment path against one previously scored JPEG."""
    folder = OUT/f"samples/{scene['id']:02}/fixed"
    if digest(folder/"input.jpg") != row["input_sha256"]:
        raise ValueError("Replay input differs")
    image = read_observation(folder/"input.jpg")
    clean = reference(scene).astype(np.float64)
    errors = {}
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}_{seed}"
            restored, _ = restore(image, arm, load_arm(arm, seed))
            mse = np.mean((restored.astype(np.float64)-clean)**2)
            errors[name] = abs(float(-10*np.log10(mse))-row["scores"][name]["psnr"])
            if errors[name] > 1e-4:
                raise ValueError(f"Independent inference PSNR differs for {name}")
    return dict(scene=scene["id"], input_sha256=row["input_sha256"], models=len(errors),
                max_psnr_difference_db=max(errors.values()))


def audit():
    protocol = lock()
    training = check_training(protocol)
    summary = json.loads((OUT/"summary.json").read_text())
    expected_signature = digest(OUT/"frozen_weights.json")
    level_differences = {label: [] for label in ("primary", "control", "stress")}
    cases_checked = 0
    image_files_checked = 0
    audit_rows = []
    for scene in protocol["scenes"]:
        idx = scene["id"]
        clean = reference(scene)
        paired = {key: [] for key in level_differences}
        indexed = {}
        for draw in range(3):
            record = json.loads((OUT/f"cases/{idx:02}_{draw}.json").read_text())
            if record["signature"] != expected_signature:
                raise ValueError("Wrong weight or protocol hash")
            stress = draw == 2
            noise, stripe, _ = fields(clean,idx,draw,stress)
            for row in record["rows"]:
                sigma, stripes = row["sigma"], row["stripes"]
                key = (draw,sigma,stripes,row["quality"],row["sampling"])
                if key in indexed or idx != row["scene"] or draw != row["draw"]:
                    raise ValueError("Duplicate or mislabeled observation")
                indexed[key] = row
                raw = compose(clean,noise,stripe,sigma,stripes)
                pixels, stream = encode(raw,row["quality"],row["sampling"])
                if hashlib.sha256(stream).hexdigest() != row["input_sha256"]:
                    raise ValueError(f"JPEG mismatch: {idx}, {key}")
                mse = np.mean((pixels.astype(np.float64)-clean)**2)
                if abs(-10*np.log10(mse)-row["scores"]["input"]["psnr"]) > 1e-4:
                    raise ValueError("Input PSNR mismatch")
                group = "stress" if stress else ("primary" if stripes else "control")
                paired[group].append([row["scores"][f"D_{s}"]["psnr"]-row["scores"][f"B_{s}"]["psnr"] for s in SEEDS])
                cases_checked += 1
        if len(indexed) != 33:
            raise ValueError("Missing scene observations")
        if idx == 0:
            replay = replay_models(scene, indexed[(0,25,True,55,2)])
        for label, counts in (("primary",16), ("control",16), ("stress",1)):
            matrix = np.array(paired[label])
            if matrix.shape != (counts,3):
                raise ValueError("Unbalanced data")
            level_differences[label].append(matrix.mean(axis=0))
        for name in ("fixed", "control_draw0", "control_draw1"):
            folder = OUT/f"samples/{idx:02}/{name}"
            tag = json.loads((folder/"case.json").read_text())
            key = tuple(tag[k] for k in ("draw","sigma","stripes","quality","sampling"))
            expected = indexed[key]
            if digest(folder/"input.jpg") != expected["input_sha256"]:
                raise ValueError("Figure displays the wrong input")
            for arm in ("B_511", "D_511", "E_511"):
                with Image.open(folder/(arm+".png")) as im:
                    image = np.asarray(im.convert("RGB"),dtype=np.float64)/255
                float_rmse = 10**(-expected["scores"][arm]["psnr"]/20)
                display_rmse = np.sqrt(np.mean((image-clean)**2))
                if abs(float_rmse-display_rmse) > .5/255+1e-6:
                    raise ValueError("Display fails the quantization error bound")
                image_files_checked += 1
        audit_rows.append(dict(scene=idx, observations=len(indexed)))
    for label, raw in level_differences.items():
        values = np.array(raw)
        ref = summary[label]["contrasts"]["D-B"]
        np.testing.assert_allclose(values.mean(axis=0),ref["by_seed"], atol=1e-10)
        np.testing.assert_allclose(values.mean(axis=1),ref["by_scene"], atol=1e-10)
        np.testing.assert_allclose(values.mean(),ref["mean"],atol=1e-10)
    steps = {}
    for s in SEEDS:
        record = json.loads((OUT/f"seed_{s}.json").read_text())
        if record["steps"] != 900 or [r["step"] for r in record["history"]] != list(range(150,901,150)):
            raise ValueError("Unequal training budget")
        steps[str(s)] = {k:max(record["history"],key=lambda r:r["validation"][k])["step"] for k in ARMS}
        for arm, selected_step in steps[str(s)].items():
            checkpoint = torch.load(OUT/f"{arm}_{s}.pt", map_location="cpu", weights_only=True)
            if checkpoint["step"] != selected_step:
                raise ValueError(f"Validation selection mismatch: {arm}, {s}")
    report = dict(passed=True,training_check=training,scene_zero_model_replay=replay,
                  scenes=len(audit_rows),observations=cases_checked,
                  models=len(SEEDS)*len(ARMS), paired_network_scores=cases_checked*len(SEEDS)*len(ARMS),
                  verified_input_hashes=cases_checked, checked_display_images=image_files_checked,
                  recomputed_primary_control_stress=True,best_validation_steps=steps,
                  summary_sha256=digest(OUT/"summary.json"), weights_signature=expected_signature)
    write_json(OUT/"audit.json",report)
    print(report)


if __name__ == "__main__":
    torch.set_num_threads(4)
    audit()
