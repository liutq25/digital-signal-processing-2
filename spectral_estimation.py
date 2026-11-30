"""Continuous-frequency sinusoidal interference estimation from observations.

Windowed DFT initialization + variable projection (linear amplitudes, nonlinear
frequencies). No reference image or synthesis frequencies are accepted as input.
"""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import numpy as np
from scipy.ndimage import median_filter, maximum_filter
from scipy.optimize import minimize


def estimate_interference(image, threshold=18.0, max_pairs=6, phase_order=1):
    """Return filtered RGB and estimated parameters.

    order=1: stationary sinusoids. order=2: centered quadratic phase with
    qyy*y^2 + qxx*x^2 + qxy*x*y, bounded to [-6,6] cycles per term.
    In order=2, kx/ky describe frequency at the image center, not the origin.
    The detector is still a global windowed FFT detector and can miss broad chirps.
    """
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 16 or not np.isfinite(image).all():
        raise ValueError('Expected finite RGB HWC data with height and width >=16')
    if not np.isfinite(threshold) or threshold <= 1 or not 0 <= max_pairs <= 20:
        raise ValueError('threshold must exceed 1 and max_pairs must be in [0,20]')
    if phase_order not in (1,2):
        raise ValueError('phase_order must be 1 or 2')
    h, w = image.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    yy, xx = yy/h, xx/w
    # Centered coordinates decouple center frequency from quadratic variation.
    py, px = (yy-.5, xx-.5) if phase_order==2 else (yy, xx)
    window = np.hanning(h)[:, None]*np.hanning(w)[None, :]
    weight = window.ravel()
    plane = np.column_stack([np.ones(h*w), xx.ravel()-.5, yy.ravel()-.5])
    remaining = image.copy()
    peaks = []
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    allowed = np.hypot(fy, fx) > .035
    # Fit frequencies on a deterministic spatial subsample for bounded cost.
    stride = max(1, (h*w) // 20000)
    indices = np.arange(0, h*w, stride)
    xs, ys, ws = px.ravel()[indices], py.ravel()[indices], weight[indices]
    nuisance = plane[indices]

    def phase_at(freq, x, y):
        phase = freq[0]*y+freq[1]*x
        if phase_order==2:
            phase = phase+freq[2]*y*y+freq[3]*x*x+freq[4]*x*y
        return 2*np.pi*phase
    for _ in range(max_pairs):
        rgb = remaining.reshape(-1, 3)
        trend = np.linalg.solve(plane.T@(weight[:, None]*plane), plane.T@(weight[:, None]*rgb))
        detrended = (rgb-plane@trend).reshape(h,w,3)
        amplitude = np.abs(np.fft.fft2(detrended*window[:, :, None], axes=(0,1))).mean(axis=2)
        background = median_filter(amplitude, size=9, mode='wrap')+1e-10
        score = amplitude/background
        candidate = allowed & (score>threshold) & (amplitude==maximum_filter(amplitude, size=5, mode='wrap'))
        for peak in peaks:
            for sign in [-1,1]:
                dy = (fy*h-sign*peak['ky']+h/2)%h-h/2
                dx = (fx*w-sign*peak['kx']+w/2)%w-w/2
                candidate &= np.hypot(dy, dx)>3
        if not candidate.any():
            break
        iy, ix = np.unravel_index(np.argmax(np.where(candidate, amplitude, -1)), amplitude.shape)
        initial = np.array([fy[iy,0]*h, fx[0,ix]*w])
        bounds = [(v-.8,v+.8) for v in initial]
        if phase_order==2:
            initial = np.concatenate([initial,np.zeros(3)])
            bounds += [(-6.,6.)]*3
        target = rgb[indices]

        def objective(freq):
            phase = phase_at(freq,xs,ys)
            basis = np.column_stack([nuisance, np.cos(phase), np.sin(phase)])
            lhs = basis.T@(ws[:, None]*basis) + 1e-10*np.eye(basis.shape[1])
            coeff = np.linalg.solve(lhs, basis.T@(ws[:, None]*target))
            residual = target-basis@coeff
            return float(np.sum(ws[:, None]*residual**2)/ws.sum())

        fit = minimize(objective, initial, method='L-BFGS-B',
                       bounds=bounds,
                       options={'maxiter':60 if phase_order==2 else 30,'ftol':1e-12,'gtol':1e-8})
        if not np.isfinite(fit.fun) or fit.fun > objective(initial)+1e-10:
            frequency = initial
        else:
            frequency = fit.x
        phase = phase_at(frequency,px,py)
        basis = np.column_stack([plane, np.cos(phase).ravel(), np.sin(phase).ravel()])
        lhs_full = basis.T@(weight[:, None]*basis) + 1e-10*np.eye(basis.shape[1])
        coeff = np.linalg.solve(lhs_full, basis.T@(weight[:, None]*rgb))
        interference = (basis[:, -2:]@coeff[-2:]).reshape(h,w,3)
        remaining -= interference
        peaks.append(dict(ky=float(frequency[0]), kx=float(frequency[1]),
                          fy=float(frequency[0]/h), fx=float(frequency[1]/w),
                          peak_ratio=float(score[iy,ix]),
                          amplitude_rgb=np.hypot(coeff[-2],coeff[-1]).tolist(),
                          optimizer_success=bool(fit.success)))
        if phase_order==2:
            peaks[-1].update(qyy=float(frequency[2]),qxx=float(frequency[3]),qxy=float(frequency[4]))
    return remaining.astype(np.float32), peaks
