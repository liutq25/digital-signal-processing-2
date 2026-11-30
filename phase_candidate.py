"""Validate a second phase estimate against the high-pass observation."""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
from scipy.ndimage import gaussian_filter
from joint_spectral import _basis, _fit
from robust_spectral import _joint_projection

KEYS = ("ky", "kx", "qyy", "qxx", "qxy")


def refine_phase(image, filtered, peaks):
    """Use only the received observation and its initial blind DSP fit."""
    if len(peaks) < 2:
        return filtered, peaks, dict(accepted=False, reason="no close pair")
    original = np.array([[p[key] for key in KEYS] for p in peaks])
    centers = original[:, :2]
    distances = np.minimum(np.linalg.norm(centers[:, None]-centers[None],axis=2),
                           np.linalg.norm(centers[:, None]+centers[None],axis=2))
    np.fill_diagonal(distances, np.inf)
    pair = np.unravel_index(np.argmin(distances), distances.shape)
    if distances[pair] > 4:
        return filtered, peaks, dict(accepted=False, reason="no close pair")

    h,w = image.shape[:2]
    yy,xx = np.mgrid[:h, :w]
    y,x = yy.ravel()/h-.5, xx.ravel()/w-.5
    features = np.column_stack((y,x,y*y,x*x,y*x))
    plane = np.column_stack((np.ones(h*w),x,y))
    rgb = image.astype(np.float64)
    # Scale the high-pass cutoff using the slowest fitted carrier.
    cycles_per_pixel = np.linalg.norm(centers / [h,w], axis=1).min()
    width = np.clip(.40/max(cycles_per_pixel,1e-8), 1, 12)
    detail = (rgb-gaussian_filter(rgb, sigma=(width,width,0))).reshape(-1,3)
    interior = np.minimum.reduce([yy, xx, h-1-yy, w-1-xx]).ravel() >= np.ceil(width*2)
    ids = np.random.default_rng(171).permutation(np.flatnonzero(interior))
    n = min(18000, len(ids)*2//3)
    train, valid = ids[:n], ids[n:n+10000]
    if len(valid) < 128:
        return filtered, peaks, dict(accepted=False,reason="insufficient validation pixels")
    weights = np.ones(n)
    args = (features[train], plane[train], detail[train], weights)
    def errors(params):
        _, coeff, _ = _joint_projection(*args, params)
        residual = detail[valid] - _basis(features[valid], plane[valid], params) @ coeff
        return np.mean(residual**2, axis=1)
    initial = errors(original)
    # Two nearly merged chirps can trade frequency separation against curvature.
    # Explore both directions and select on the fit split before validating.
    proposals = [original]
    close_ids = list(pair)
    aligned = original[close_ids].copy()
    orientation = 1 if np.dot(aligned[0,:2],aligned[1,:2])>=0 else -1
    aligned[1] *= orientation
    middle = aligned.mean(axis=0)
    for center_scale, curve_scale in ((.55,1.7),(1.5,.55)):
        start = original.copy()
        perturb = aligned.copy()
        perturb[:,:2] = middle[:2] + center_scale*(aligned[:,:2]-middle[:2])
        perturb[:,2:] = np.clip(middle[2:] + curve_scale*(aligned[:,2:]-middle[2:]), -6, 6)
        perturb[1] *= orientation
        start[close_ids] = perturb
        proposals.append(start)
    fits = [_fit(*args, start, len(start))[0] for start in proposals]
    candidate = min(fits,key=lambda f:_joint_projection(*args, f)[0])
    improvement = initial - errors(candidate)
    quadrants = (y[valid]>=0).astype(int)*2+(x[valid]>=0)
    deltas = [float(np.mean(improvement[quadrants==q])) if np.any(quadrants==q) else 0 for q in range(4)]
    gain = float(improvement.mean())
    info = dict(accepted=False, validation_mse_gain=gain, quadrant_gains=deltas)
    # Changes must improve enough held-out pixels to justify refitting.
    if gain < 5e-5 or sum(v>0 for v in deltas)<3:
        return filtered, peaks, info
    window = np.outer(np.hanning(h), np.hanning(w)).ravel()
    _, coeff, basis = _joint_projection(features,plane,rgb.reshape(-1,3),window,candidate)
    result = rgb.reshape(-1,3) - basis[:,3:] @ coeff[3:]
    updated = []
    for j, (peak, params) in enumerate(zip(peaks,candidate)):
        updated.append(dict(peak, **dict(zip(KEYS,params.tolist())), fy=params[0]/h, fx=params[1]/w,
                            amplitude_rgb=np.hypot(coeff[3+2*j],coeff[4+2*j]).tolist()))
    info["accepted"] = True
    return result.reshape(h,w,3).astype("float32"), updated, info


def main():
    import argparse
    import json
    from pathlib import Path
    from demo_restoration import read, save
    from joint_spectral import estimate_interference_joint
    from censored_restoration import OptimizedRestorer, refine_censored
    from restoration import ROOT
    parser = argparse.ArgumentParser(description="Experimental phase correction for clipped, uncompressed observations")
    parser.add_argument("--noisy", required=True, type=Path)
    parser.add_argument("--cnn", choices=["course","drunet"], default="drunet")
    parser.add_argument("--out", type=Path, default=ROOT/"results/phase_inference")
    args = parser.parse_args()
    obs = read(args.noisy)
    filtered, peaks = estimate_interference_joint(obs)
    filtered, peaks, decision = refine_phase(obs, filtered, peaks)
    result, info = refine_censored(obs, filtered, peaks, OptimizedRestorer(args.cnn).denoise)
    args.out.mkdir(exist_ok=True,parents=True)
    save(args.out/"restored.png", result)
    (args.out/"inference.json").write_text(json.dumps(dict(cnn=args.cnn,phase=decision,peaks=peaks,
                                           refinement=info),indent=2,allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
