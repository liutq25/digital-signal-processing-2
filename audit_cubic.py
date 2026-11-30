"""Reconstruct inputs, verify paired inference, statistics and normal CLI dispatch."""
from hashlib import sha256
import json
import os
import sys
from unittest.mock import patch

os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import numpy as np
from PIL import Image
import torch

from benchmark_final import matching
from benchmark_refined import metrics
from cubic_analysis import records
from cubic_study import CONDITIONS, KEYS, OUT, SEEDS, TEXTURES, digest, texture_ref
from factorial_confirm import reference
from factorial_infer import load_arm
from factorial_train import infer, input_array
from jpeg_decode import read_observation
from jpeg_restoration import tensor_features
from restore_image import main as restore_cli
from stripe_ablation import fields
from train_jpeg_course import encode, write_json


def independent_stripes(clean,idx,draw):
    seed_index = 9000+idx
    scene_fields = fields(clean.shape,seed_index,draw)
    n = len(scene_fields["truth"])
    rng = np.random.default_rng(np.random.SeedSequence([8846013,seed_index,draw]))
    axial = rng.uniform(4,12,(n,2))*rng.choice([-1,1],(n,2))
    cubic = np.hstack((axial,rng.uniform(-5,5,(n,2))))
    h,w = clean.shape[:2]
    y,x = np.ogrid[:h,:w]
    y,x = y/h-.5,x/w-.5
    envelope = .7+.45*np.cos(2*np.pi*(.7*x+.45*y))
    sums = {}
    for key in ("QF","CF"):
        signal = np.zeros_like(clean,dtype=np.float64)
        for j,p in enumerate(scene_fields["truth"]):
            cycles = p["ky"]*y+p["kx"]*x+p["qyy"]*y*y+p["qxx"]*x*x+p["qxy"]*x*y
            if key=="CF":
                a,b,c,d = cubic[j]
                cycles += a*y**3+b*x**3+c*y*y*x+d*y*x*x
            for ch in range(3):
                signal[:,:,ch] += scene_fields["amplitudes"][j,ch]*np.cos(2*np.pi*cycles+scene_fields["phases"][j,ch])
        sums[key],sums[key[0]+"V"] = signal,signal*envelope[:,:,None]
    target = np.mean(sums["QF"]**2)
    stripes = {k:(a*np.sqrt(target/np.mean(a**2))).astype("float32") for k,a in sums.items()}
    stripes["none"] = np.zeros_like(clean)
    return scene_fields["noise"],cubic,stripes


def confirm_input(clean,observed,stream,row):
    if sha256(stream).hexdigest()!=row["input_sha256"]:
        raise ValueError("Encoded observation differs")
    for label in ("new","old"):
        if matching(row["truth"],row[f"{label}_peaks"])!=row[f"{label}_match"]:
            raise ValueError("Recomputed one-to-one matching differs")
    psnr = -10*np.log10(np.mean((observed.astype(np.float64)-clean)**2))
    return abs(float(psnr)-row["scores"]["input"]["psnr"])


def cli_example(name,args):
    src = OUT/"examples"/name/"input.jpg"
    folder = OUT/"cli"/(name+("_"+args[-1].removeprefix("--") if args else "_default"))
    with patch.object(sys,"argv",["restore_image.py","--noisy",str(src),"--out",str(folder),*args]):
        restore_cli()
    return folder


def main():
    spec,packets,textures = records()
    summary = json.loads((OUT/"summary.json").read_text())
    if summary["protocol"]!=digest(OUT/"protocol.json"):
        raise ValueError("Analysis is not for this run")
    sources = {s["sha256"] for s in spec["scenes"]}
    if len(sources)!=30 or sources.intersection(spec["old_source_hashes"]):
        raise ValueError("Reuse of earlier sources")
    count, fallback = 0,0
    max_input_error = 0.
    scene_deltas = {}
    for s in spec["scenes"]:
        idx = s["id"]
        clean = reference(s)
        deltas = []
        for draw in (0,1):
            noise,coefs,stripes = independent_stripes(clean,idx,draw)
            rows = packets[idx*2+draw]["rows"]
            for cell in CONDITIONS:
                row = rows[cell]
                quantized = np.rint(np.clip(clean+noise*(25/255)+stripes[cell],0,1)*255)/255
                obs,stream = encode(quantized,75,2)
                max_input_error = max(max_input_error,confirm_input(clean,obs,stream,row))
                if cell in ("CF","CV"):
                    np.testing.assert_array_equal([[t[k] for k in KEYS[5:]] for t in row["truth"]],coefs)
                    deltas.extend([row["scores"][f"new_{seed}"]["psnr"]-row["scores"][f"old_{seed}"]["psnr"] for seed in SEEDS])
                fallback += int(row["decision"]["selected"]=="quadratic")
                count += 1
        scene_deltas[idx] = np.mean(deltas)
    from demo_restoration import read
    np.testing.assert_array_equal(read(TEXTURES["page"]),read_observation(TEXTURES["page"]))
    bypass = []
    preview_pixels = {}
    model = load_arm("D",511)
    for i,name in enumerate([*TEXTURES,"intentional_grating"]):
        clean = texture_ref(name)
        noise = np.random.default_rng(520817+i).standard_normal(clean.shape).astype("float32")
        for j,sigma in enumerate((0,25)):
            pixels = np.rint(np.clip(clean+noise*(sigma/255),0,1)*255)/255
            obs,stream = encode(pixels,75,2)
            row = textures[2*i+j]
            max_input_error = max(max_input_error,confirm_input(clean,obs,stream,row))
            if row["new_removed_rms"]>1/255 or name=="intentional_grating":
                tx = tensor_features(input_array(obs)).contiguous(memory_format=torch.channels_last)
                out = infer(model,tx)
                bypass.append(dict(name=name,sigma=sigma,automatic=row["scores"]["new_511"]["psnr"],
                                   bypass=metrics(out,clean)["psnr"]))
                if sigma==25 and name in ("brick","intentional_grating"):
                    preview_pixels[name]=np.rint(out*255).astype("uint8")
    if max_input_error>1e-4:
        raise ValueError("Input PSNR exceeded numeric tolerance")
    primary = summary["groups"]["cubic"]["difference"]["old"]
    np.testing.assert_allclose(list(scene_deltas.values()),primary["by_scene"],atol=1e-10,rtol=0)
    rng = np.random.default_rng(930751)
    samples = []
    for cat in ("ants","bees"):
        part = [scene_deltas[s["id"]] for s in spec["scenes"] if s["category"]==cat]
        samples.append(rng.choice(part,(10000,len(part)),replace=True))
    ci = np.percentile(np.concatenate(samples,axis=1).mean(axis=1),[2.5,97.5])
    np.testing.assert_allclose(ci,primary["ci95"],atol=1e-10,rtol=0)
    first = packets[0]["rows"]["CV"]
    folder = cli_example("CV",["--cubic-stripes"])
    info = json.loads((folder/"inference.json").read_text())
    if (digest(folder/"restored.png")!=digest(OUT/"examples/CV/new.png") or info["peaks"]!=first["new_peaks"]
            or info["phase"]!=first["decision"]):
        raise ValueError("Normal CLI and benchmark disagree")
    regular = cli_example("CV",[])
    with Image.open(regular/"restored.png") as im:
        pixels = np.asarray(im,dtype=np.float64)/255
    gap = abs(np.sqrt(np.mean((pixels-reference(spec["scenes"][0]))**2))-10**(-first["scores"]["released"]["psnr"]/20))
    if gap>.5/255+1e-6:
        raise ValueError("Existing default CLI differs from default baseline")
    for name,pixels in preview_pixels.items():
        keep = cli_example(name,["--cubic-stripes","--no-periodic"])
        with Image.open(keep/"restored.png") as img:
            np.testing.assert_array_equal(np.asarray(img),pixels)
    report = dict(passed=True,locked_sha256=digest(OUT/"protocol.json"),summary_sha256=digest(OUT/"summary.json"),
                  unique_new_sources=len(sources),prior_sources_excluded=len(spec["old_source_hashes"]),
                  regenerated_inputs=count+len(textures),max_input_psnr_error_db=max_input_error,
                  primary_and_interval_recomputed=True,fallback_predictions_checked=fallback,
                  normal_cli_bit_identical=True,default_cli_rmse_gap=gap,texture_bypass_bit_identical=True,
                  printed_page_opencv_pillow_pixels_identical=True,bypass_diagnostics=bypass,
                  restored_png_sha256=digest(folder/"restored.png"),cli_folder=folder.relative_to(OUT).as_posix())
    write_json(OUT/"audit.json",report)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    torch.set_num_threads(4)
    main()
