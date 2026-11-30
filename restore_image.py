"""Restore one RGB image using the course project's appropriate measurement model."""
import argparse
import json
import os
os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
from pathlib import Path
from PIL import Image
import torch

from censored_restoration import OptimizedRestorer, refine_censored
from demo_restoration import read, save
from jpeg_restoration import ROOT, RUN, features, load_model, predict, tensor_features
from jpeg_decode import read_observation
from joint_spectral import estimate_interference_joint
from phase_candidate import refine_phase


def resolve_mode(request, image_format):
    if request=="auto":
        return "jpeg" if image_format=="JPEG" else "standard"
    return request


def restore_cubic_jpeg(observation, periodic=True):
    from benchmark_refined import digest
    from cubic_spectral import estimate_cubic
    from factorial_infer import load_arm
    from factorial_train import OUT, infer, input_array
    name = "D_511.pt"
    signature = json.loads((OUT/"frozen_weights.json").read_text())["weights"][name]
    if digest(OUT/name) != signature:
        raise ValueError("The cubic JPEG checkpoint differs from the evaluated weights")
    if periodic:
        filtered, peaks, decision = estimate_cubic(observation)
    else:
        filtered, peaks, decision = observation, [], {"selected":"disabled"}
    tensor = tensor_features(input_array(filtered)).contiguous(memory_format=torch.channels_last)
    output = infer(load_arm("D",511),tensor)
    return output, dict(model=name, weights_sha256=signature, peaks=peaks, phase=decision)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noisy",type=Path,required=True)
    parser.add_argument("--out",type=Path,default=ROOT/"results/my_restoration")
    parser.add_argument("--mode",choices=("auto","standard","clipped","jpeg"),default="auto",
                        help="Read JPEG format from the file header. Specify clipped for known clipped non-JPEG observations.")
    parser.add_argument("--cnn",choices=("course","drunet"),help="Standard or clipped mode. JPEG uses the adapted CourseCNN.")
    parser.add_argument("--no-periodic",action="store_true",help="Preserve natural periodic patterns")
    parser.add_argument("--phase-check",action="store_true",help="Optional near-frequency check in clipped mode")
    parser.add_argument("--local-stripes",action="store_true",help="Apply the validation-selected local correction in JPEG mode")
    parser.add_argument("--cubic-stripes",action="store_true",
                        help="Compare quadratic and cubic color stripe fits in JPEG mode, using the evaluated D_511 CNN")
    a=parser.parse_args()
    if a.noisy.resolve()==(a.out/"restored.png").resolve():
        parser.error("Choose a different output directory to keep the input image")
    with Image.open(a.noisy) as im:
        fmt=im.format
    mode=resolve_mode(a.mode,fmt)
    if a.phase_check and mode!="clipped":
        parser.error("--phase-check requires --mode clipped")
    if a.local_stripes and mode!="jpeg":
        parser.error("--local-stripes requires a JPEG input or --mode jpeg")
    if a.cubic_stripes and (mode!="jpeg" or a.local_stripes):
        parser.error("--cubic-stripes requires JPEG mode and is incompatible with the quadratic-only local correction")
    if a.cnn=="drunet" and mode=="jpeg":
        parser.error("JPEG adaptation uses the course CNN; omit --cnn or select course")
    obs=read_observation(a.noisy) if mode=="jpeg" else read(a.noisy)
    if min(obs.shape[:2])<16:
        parser.error("Input must be at least 16 by 16 pixels")
    torch.set_num_threads(4)
    if a.cubic_stripes:
        output,info=restore_cubic_jpeg(obs,periodic=not a.no_periodic)
    elif mode=="jpeg":
        variant=json.loads((RUN/"selection.json").read_text())["selected"]
        filtered,peaks=(obs,[]) if a.no_periodic else estimate_interference_joint(obs)
        output=predict(load_model(variant),tensor_features(features(obs,filtered)),variant)
        info=dict(model=variant,peaks=peaks)
        if a.local_stripes:
            from jpeg_local import correct, residual_stripes
            rule=json.loads((RUN/"local_rule.json").read_text())["selected"]
            output=correct(output,residual_stripes(output,peaks),**rule)
            info["local_rule"]=rule
    else:
        backend=OptimizedRestorer(a.cnn or "drunet")
        if a.phase_check:
            filtered,peaks=(obs,[]) if a.no_periodic else estimate_interference_joint(obs)
            filtered,peaks,decision=refine_phase(obs,filtered,peaks)
            output,record=refine_censored(obs,filtered,peaks,backend.denoise)
            info=dict(cnn=backend.cnn,peaks=peaks,phase=decision,refinement=record)
        else:
            output,info=backend.restore(obs,periodic=not a.no_periodic,clipped=mode=="clipped")
    a.out.mkdir(exist_ok=True,parents=True)
    save(a.out/"restored.png",output)
    info.update(mode=mode,file_format=fmt,periodic=not a.no_periodic)
    (a.out/"inference.json").write_text(json.dumps(info,indent=2,allow_nan=False),encoding="utf-8")
    print(a.out/"restored.png")


if __name__=="__main__":
    main()
