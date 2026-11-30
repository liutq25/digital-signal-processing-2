"""Estimate slowly varying residual chirp amplitudes after JPEG-specific CNN inference."""
import os
os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
import torch

from demo_restoration import read, save
from jpeg_restoration import RUN, features, load_model, predict, tensor_features
from joint_spectral import estimate_interference_joint
from phase_candidate import KEYS


def residual_stripes(restored, peaks):
    if not peaks:
        return np.zeros_like(restored)
    h,w = restored.shape[:2]
    yy,xx = np.mgrid[:h,:w]
    y,x = yy/h-.5,xx/w-.5
    params = np.array([[p[k] for k in KEYS] for p in peaks])
    angle = 2*np.pi*(np.stack([y,x,y*y,x*x,y*x],axis=-1) @ params.T)
    basis = np.stack([np.cos(angle),np.sin(angle)],axis=-1).reshape(h,w,-1)
    # Enclose multiple periods while allowing the RGB amplitudes to drift.
    carrier = np.linalg.norm(params[:,:2]/[h,w],axis=1).min()
    scale = float(np.clip(1.5/max(carrier,1e-6),6,32))
    stride = max(4,round(scale))
    radius = int(np.ceil(2.5*scale))
    rows = np.unique(np.r_[np.arange(0,h,stride), h-1])
    cols = np.unique(np.r_[np.arange(0,w,stride), w-1])
    coeffs = np.empty((len(rows),len(cols),basis.shape[-1],3))
    for iy, cy in enumerate(rows):
        for ix, cx in enumerate(cols):
            box = np.s_[max(0,cy-radius):min(h,cy+radius+1),max(0,cx-radius):min(w,cx+radius+1)]
            dy=(yy[box]-cy).ravel()/scale
            dx=(xx[box]-cx).ravel()/scale
            weight=np.exp(-.5*(dx*dx+dy*dy))
            design=np.column_stack([np.ones(len(dx)),dy,dx,basis[box].reshape(len(dx),-1)])
            gram=design.T@(weight[:,None]*design)
            # Ridge on periodic amplitudes stabilizes nearly coincident local waves.
            diagonal=np.r_[np.full(3,1e-8),np.full(basis.shape[-1],.06)]
            gram.flat[::len(gram)+1]+=weight.sum()*diagonal
            rhs=design.T@(weight[:,None]*restored[box].reshape(-1,3))
            coeffs[iy,ix]=np.linalg.solve(gram,rhs)[3:]
    field=RegularGridInterpolator((rows,cols),coeffs)
    # Interpolate one strip at a time to avoid a full H x W x components x RGB tensor.
    residual=np.empty_like(restored)
    for start in range(0,h,32):
        section=slice(start,start+32)
        coords=np.stack([yy[section],xx[section]],axis=-1)
        residual[section]=np.einsum("hwk,hwkc->hwc",basis[section],field(coords))
    return residual


def correct(restored, residual, mode, strength):
    if mode=="chroma":
        luminance=residual @ np.array([.299,.587,.114],np.float32)
        residual=residual-luminance[:,:,None]
    elif mode!="rgb":
        raise ValueError("Use rgb or chroma")
    return np.clip(restored-strength*residual,0,1)


def main():
    from jpeg_decode import read_observation
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--noisy",required=True,type=Path)
    p.add_argument("--out",type=Path,default=RUN/"local_inference")
    p.add_argument("--no-periodic",action="store_true",help="Preserve natural repeating patterns")
    a=p.parse_args()
    torch.set_num_threads(4)
    obs=read_observation(a.noisy)
    if min(obs.shape[:2])<16:
        p.error("Image dimensions must be at least 16")
    filtered,peaks=(obs,[]) if a.no_periodic else estimate_interference_joint(obs)
    variant=json.loads((RUN/"selection.json").read_text())["selected"]
    base=predict(load_model(variant),tensor_features(features(obs,filtered)),variant)
    rule=json.loads((RUN/"local_rule.json").read_text())["selected"]
    result=correct(base,residual_stripes(base,peaks),**rule)
    a.out.mkdir(exist_ok=True,parents=True)
    save(a.out/"restored.png",result)
    (a.out/"inference.json").write_text(json.dumps(dict(model=variant, rule=rule, peaks=peaks),indent=2),encoding="utf-8")
    print(a.out/"restored.png")


if __name__=="__main__":
    main()
