"""Blind outer-ring fit for spatially coherent stationary color interference at crop center."""
import cv2
import numpy as np
from scipy.optimize import minimize

from paper_v3.src.outer_periodic import robust_fit
from paper_v3.src.structured_rank2 import estimate_structured_rank2


def candidate(tile):
    if tile.shape != (512, 512, 3) or not np.isfinite(tile).all() or tile.min()<0 or tile.max()>1:
        raise ValueError("Expected 512x512 float RGB in [0,1]")
    yy, xx = np.indices(tile.shape[:2])
    radius = np.maximum(abs(xx-255.5), abs(yy-255.5))
    kernel = cv2.getGaussianKernel(49, 6)
    slow = cv2.sepFilter2D(tile, -1, kernel, kernel)
    band = tile-slow
    valid = (radius>=192)&(radius<235)&np.all((tile>12/255)&(tile<243/255),axis=2)
    # Detect on color-opponent energy, and fit only if the outer sectors corroborate it.
    chroma = band - band.mean(axis=2,keepdims=True)
    taper = np.minimum(np.clip((radius-192)/6,0,1), np.clip((235-radius)/6,0,1))
    spectrum = np.fft.rfft2(chroma*(valid*taper)[...,None], axes=(0,1))
    power = np.sum(abs(spectrum)**2,axis=2)
    ky = np.fft.fftfreq(512)*512
    kx = np.arange(power.shape[1])
    length = np.hypot(kx[None,:],ky[:,None])
    power[(length<6)|(length>128)] = 0
    iy, ix = np.unravel_index(np.argmax(power),power.shape)
    if power[iy,ix] <= 0 or valid.sum() < 4096:
        return None
    start = np.array([kx[ix],ky[iy]])
    idx = np.random.default_rng(1729).choice(np.flatnonzero(valid), size=4096, replace=False)
    points = np.column_stack((xx.ravel()[idx], yy.ravel()[idx]))*(2*np.pi/512)
    values = band.reshape(-1,3)[idx]
    def loss(k):
        phase = points@k
        basis = np.column_stack((np.cos(phase),np.sin(phase)))
        coef = np.linalg.lstsq(basis,values,rcond=None)[0]
        err = np.sum((values-basis@coef)**2,axis=1)
        return np.minimum(err, np.quantile(err,0.9)).mean()
    fit = minimize(loss, start, method="Nelder-Mead", bounds=[(k-1,k+1) for k in start],
        options=dict(initial_simplex=[start,start+[0.15,0],start+[0,0.15]],maxiter=60,xatol=0.001,fatol=1e-10))
    k = fit.x
    phase = (2*np.pi/512)*(k[0]*xx+k[1]*yy)
    carrier = np.stack((np.cos(phase),np.sin(phase)),axis=2)
    basis = carrier-cv2.sepFilter2D(carrier,-1,kernel,kernel)
    sectors = [(xx<256)&(yy<256),(xx>=256)&(yy<256),(xx<256)&(yy>=256),(xx>=256)&(yy>=256)]
    coeffs = []
    for sector in sectors:
        mask = sector & valid
        if mask.sum()<256:
            return None
        coeffs.append(robust_fit(basis[mask],band[mask]))
    # Each held-out sector must be predicted from the other three.
    for j, sector in enumerate(sectors):
        coef = np.median(np.delete(coeffs,j,axis=0),axis=0)
        mask = sector & valid
        observed, correction = band[mask], basis[mask]@coef
        energy = np.mean(observed**2)
        if energy < 1e-8 or np.mean((observed-correction)**2) > 0.65*energy:
            return None
    coef = robust_fit(basis[valid],band[valid])
    singular = np.linalg.svd(coef-coef.mean(axis=1,keepdims=True),compute_uv=False)
    if singular[0] < 3/255 or singular[1] < 0.12*singular[0]:
        return None
    return np.clip(tile-carrier@coef,0,1).astype(np.float32)


def predict(tile,device):
    output = candidate(tile)
    if output is not None:
        return output, "ring", 1
    output, peaks, _ = estimate_structured_rank2(tile,device=device)
    return output, "original", len(peaks)
