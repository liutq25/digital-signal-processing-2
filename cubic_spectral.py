"""Observation-only cubic phase extension of the course JPEG stripe estimator."""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, median_filter
from scipy.optimize import minimize

from joint_spectral import estimate_interference_joint


KEYS = ("ky", "kx", "qyy", "qxx", "qxy", "cyyy", "cxxx", "cyyx", "cyxx")
SCALES = np.array([1., 1., 3., 3., 3., 10., 10., 9., 9.])


def coordinates(y, x):
    # Subtract linear terms to reduce correlation between the carrier and the cubic terms.
    return np.column_stack((y, x, y*y, x*x, x*y, (y*y-.13)*y, (x*x-.13)*x,
                            (y*y-.075)*x, (x*x-.075)*y)) * SCALES


def canonical(parameters):
    p = parameters * SCALES
    p[:,0] -= .13*p[:,5] + .075*p[:,8]
    p[:,1] -= .13*p[:,6] + .075*p[:,7]
    return p


def basis(features, parameters):
    phase = 2*np.pi*(features @ parameters.T)
    return np.stack((np.cos(phase),np.sin(phase)),axis=-1).reshape(len(features),-1)


def project(features, target, weights, parameters):
    waves = basis(features,parameters)
    gram = waves.T @ (weights[:,None]*waves)
    gram.flat[::len(gram)+1] += 1e-8
    coeff = np.linalg.solve(gram,waves.T@(weights[:,None]*target))
    return waves, coeff


def objective(flat, features, target, weights):
    p = flat.reshape(-1,len(KEYS))
    waves, coeff = project(features,target,weights,p)
    residual = waves@coeff-target
    weighted = weights[:,None]*residual
    # The coefficients minimize the linear subproblem, so their derivative drops out.
    derivative = waves[:,::2]*(weighted@coeff[1::2].T) - waves[:,1::2]*(weighted@coeff[::2].T)
    grad = 4*np.pi*(derivative.T@features)/weights.sum()
    return float(np.sum(weighted*residual)/weights.sum()), grad.ravel()


def fit_components(features, detail, weights, initial):
    limits = np.array([0.,0.,7.,7.,7.,18.,18.,16.,16.])/SCALES
    low = np.tile(-limits,(len(initial),1))
    high = -low
    low[:,:2],high[:,:2] = initial[:,:2]-3.5,initial[:,:2]+3.5
    bounds = list(zip(low.ravel(),high.ravel()))
    p = initial.copy()
    for weight in weights:
        result = minimize(objective,p.ravel(),args=(features,detail,weight),jac=True,
                          method="L-BFGS-B",bounds=bounds,
                          options=dict(maxiter=65,ftol=1e-10,gtol=3e-7))
        if np.isfinite(result.fun):
            p = result.x.reshape(initial.shape)
    return p


def candidates(residual, window):
    h,w = window.shape
    spectrum = np.fft.fft2(residual*window[:,:,None],axes=(0,1))
    power = np.abs(spectrum).mean(axis=2)/window.sum()
    ky,kx = np.meshgrid(np.fft.fftfreq(h)*h,np.fft.fftfreq(w)*w,indexing="ij")
    background = median_filter(power,size=9,mode="wrap")
    mask = (power > 5.5*(background+1e-9)) & (power > .008)
    mask &= (power==maximum_filter(power,size=3,mode="wrap")) & (np.hypot(ky,kx)>7)
    mask &= (ky>0) | ((ky==0)&(kx>0))
    peaks = sorted(np.argwhere(mask),key=lambda z:power[tuple(z)],reverse=True)
    return [np.array([ky[i,j],kx[i,j]]) for i,j in peaks[:4]]


def quality(features, detail, blocks, parameters, coeff, baseline_error):
    waves = basis(features,parameters)
    pred = waves@coeff
    improvement = baseline_error - np.mean((detail-pred)**2,axis=1)
    gain = float(improvement.mean())
    regions = [float(improvement[blocks==i].mean()) for i in range(4)]
    if gain < max(.00055,.035*baseline_error.mean()) or sum(v>.0001 for v in regions)<3:
        return None
    if min(regions) < -.0007 or np.max(np.abs(canonical(parameters)[:,5:])) < 2.5:
        return None
    # This extension targets colored stripes. Protect nearly achromatic repeating detail.
    chroma = pred-pred.mean(axis=1,keepdims=True)
    if np.mean(chroma**2) < max(.00025,.10*np.mean(pred**2)):
        return None
    for j in range(len(parameters)):
        pair = slice(2*j,2*j+2)
        isolated = detail-pred+waves[:,pair]@coeff[pair]
        reference = coeff[pair].ravel()
        norm = np.linalg.norm(reference)
        if norm < .052:
            return None
        agrees = 0
        for i in range(4):
            region = blocks==i
            local = np.linalg.lstsq(waves[region,pair], isolated[region], rcond=None)[0].ravel()
            direction = local@reference/(np.linalg.norm(local)*norm+1e-12)
            strength = local@reference/(norm**2+1e-12)
            agrees += int(direction>.72 and strength>.32)
        if agrees<3:
            return None
    return dict(validation_mse_gain=gain, quadrant_gains=regions)


def extend_cubic(image, old_output, old_peaks):
    """Compare a polynomial fit with the actual frozen quadratic output on the same observation."""
    rgb = np.asarray(image,dtype=np.float64)
    h,w = rgb.shape[:2]
    fallback = (old_output,old_peaks,dict(selected="quadratic",validation_mse_gain=0.))
    if min(h,w)<32:
        return fallback
    yy,xx = np.mgrid[:h,:w]
    y,x = yy.ravel()/h-.5,xx.ravel()/w-.5
    features = coordinates(y,x)
    window = np.outer(np.hanning(h),np.hanning(w))
    detail = (rgb-gaussian_filter(rgb,sigma=(max(1,h/30),max(1,w/30),0))).reshape(-1,3)
    ids = np.random.default_rng(2361).permutation(h*w)
    n = min(5000,len(ids)//2)
    train,valid = ids[:n],ids[n:n+min(8000,len(ids)-n)]
    fit_x,fit_y = features[train],detail[train]
    central = np.exp(-.5*((x[train]/.21)**2+(y[train]/.21)**2))
    weight = .40+.60*window.ravel()[train]
    quad_removed = (rgb-old_output).reshape(-1,3)[valid]
    baseline_error = np.mean((detail[valid]-quad_removed)**2,axis=1)
    blocks = 2*(y[valid]>=0).astype(int)+(x[valid]>=0)
    params = np.empty((0,len(KEYS)))
    residual = detail
    loss = float(np.average(np.mean(fit_y**2,axis=1),weights=weight))
    best_gain = 0.
    best = None
    for _ in range(4):
        accepted = False
        for center in candidates(residual.reshape(h,w,3),window):
            initial = np.vstack((params,np.r_[center,np.zeros(7)]))
            proposed = fit_components(fit_x,fit_y,(central,weight),initial)
            p = canonical(proposed)
            if len(p)>1:
                a,b = np.triu_indices(len(p),1)
                distance = np.minimum(np.linalg.norm(p[a,:2]-p[b,:2],axis=1),
                                      np.linalg.norm(p[a,:2]+p[b,:2],axis=1))
                if distance.min()<.45:
                    continue
            design,coeff = project(fit_x,fit_y,weight,proposed)
            new_loss = float(np.average(np.mean((fit_y-design@coeff)**2,axis=1),weights=weight))
            if loss-new_loss<.00056 or np.linalg.cond(design)>160:
                continue
            params,loss = proposed,new_loss
            residual = detail-basis(features,params)@coeff
            accepted = True
            info = quality(features[valid],detail[valid],blocks,params,coeff,baseline_error)
            if info and info["validation_mse_gain"]>best_gain:
                best_gain = info["validation_mse_gain"]
                best = params.copy(),coeff.copy(),info
            break
        if not accepted:
            break
    if best is None:
        return fallback
    params,coeff,info = best
    final = rgb.reshape(-1,3)-basis(features,params)@coeff
    peaks = []
    for j,p in enumerate(canonical(params)):
        peaks.append(dict(**dict(zip(KEYS,p.tolist())),fy=p[0]/h,fx=p[1]/w,
                          amplitude_rgb=np.hypot(coeff[2*j],coeff[2*j+1]).tolist()))
    return final.reshape(h,w,3).astype("float32"),peaks,dict(selected="cubic",**info)


def estimate_cubic(image):
    old,peaks = estimate_interference_joint(image)
    return extend_cubic(image,old,peaks)
