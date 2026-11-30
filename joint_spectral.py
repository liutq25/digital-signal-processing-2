"""Conditional multi-component phase estimation, including nearby frequencies.

The earlier robust estimator is left unchanged for reproducibility. Candidates
here are evaluated as an addition to a JOINT model of the original observation,
not independently against a biased sequential subtraction residual.
"""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import numpy as np
from scipy.ndimage import median_filter, maximum_filter
from scipy.optimize import minimize
from robust_spectral import _projection, _joint_projection


def _basis(features, plane, parameters):
    phase = 2*np.pi*(features @ np.asarray(parameters).reshape(-1, 5).T)
    return np.column_stack((plane, np.stack((np.cos(phase), np.sin(phase)), axis=2).reshape(len(features), -1)))


def _fit(features, plane, rgb, weights, initial, old_count, iterations=100):
    initial = np.asarray(initial).reshape(-1, 5)
    bounds = []
    for j, parameters in enumerate(initial):
        for k, value in enumerate(parameters):
            radius = (.65 if k < 2 else 2.) if j < old_count else (1.5 if k < 2 else 6.)
            low, high = value-radius, value+radius
            if k >= 2:
                low, high = max(-6., low), min(6., high)
            bounds.append((low, high))
    args = (features, plane, rgb, weights)
    fitted = minimize(lambda p:_joint_projection(*args, p, gradient=True), initial.ravel(),
                      jac=True, method='L-BFGS-B', bounds=bounds,
                      options={'maxiter':iterations, 'ftol':1e-12, 'gtol':1e-8})
    before = _joint_projection(*args, initial.ravel())[0]
    if not np.isfinite(fitted.fun) or fitted.fun > before+1e-10:
        return initial, False, 0
    return fitted.x.reshape(-1, 5), bool(fitted.success), int(fitted.nit)


def _validate_model(features, plane, rgb, weights, train, valid, block_ids, proposed, baseline_prediction):
    _, coeff, basis = _joint_projection(features[train], plane[train], rgb[train], weights[train], proposed)
    condition = float(np.linalg.cond(basis.T @ (weights[train, None]*basis)))
    amplitudes = np.hypot(coeff[3::2], coeff[4::2])
    if condition > 1e5 or np.any(np.sqrt(np.mean(amplitudes**2, axis=1)) < .035):
        return None
    if len(proposed) > 1:
        center = proposed[:, :2]
        separation = min(min(np.linalg.norm(center[i]-center[j]), np.linalg.norm(center[i]+center[j]))
                         for i in range(len(center)) for j in range(i))
        if separation < .5:
            return None
    vbasis = _basis(features[valid], plane[valid], proposed)
    prediction = vbasis @ coeff
    baseline_mse = np.mean((rgb[valid]-baseline_prediction)**2)
    mse = np.mean((rgb[valid]-prediction)**2)
    benefit = float(baseline_mse-mse)
    if benefit < .0004:
        return None
    # Two globally fitted components can artificially cancel outside a LOCAL
    # texture, making conditional coefficient checks look coherent. Require the
    # complete model itself to improve prediction in three independent regions.
    block_benefits = [float(np.mean((rgb[valid][block_ids == b]-baseline_prediction[block_ids == b])**2)
                            -np.mean((rgb[valid][block_ids == b]-prediction[block_ids == b])**2)) for b in range(4)]
    if sum(value > .0001 for value in block_benefits) < 3:
        return None
    coherence = []
    for j, p in enumerate(proposed):
        contribution = vbasis[:, 3+2*j:5+2*j] @ coeff[3+2*j:5+2*j]
        partial_target = rgb[valid]-(vbasis[:, 3:] @ coeff[3:]-contribution)
        reference = coeff[3+2*j:5+2*j].ravel()
        similarities = []; coherent = 0
        for block in range(4):
            mask = block_ids == block; ids = valid[mask]
            if len(ids) < 16:
                return None
            _, local_coeff, _ = _projection(features[ids], plane[ids], partial_target[mask], np.ones(len(ids)), p)
            local = local_coeff[-2:].ravel()
            similarity = float(np.dot(local, reference)/(np.linalg.norm(local)*np.linalg.norm(reference)+1e-12))
            projection = float(np.dot(local, reference)/(np.dot(reference, reference)+1e-12))
            similarities.append(similarity); coherent += int(similarity >= .75 and projection >= .35)
        coherence.append(dict(coherent_blocks=coherent, block_cosines=similarities))
    if any(c['coherent_blocks'] < 3 for c in coherence):
        return None
    return dict(conditional_validation_mse_reduction=benefit, joint_condition=condition,
                conditional_block_mse_reductions=block_benefits), coherence


def estimate_interference_joint(image, threshold=6., max_pairs=6,
                                sample_limit=20000, candidate_limit=8, refine_limit=80000):
    """Fit and validate a growing joint model using the observation alone.

    A 0.65-cycle proposal exclusion replaces the earlier 3-cycle blind region.
    Conditional held-out prediction gain, amplitude, matrix conditioning and
    spatial coherence determine acceptance. Close components are not guaranteed
    to be identifiable: exact overlap and coherent natural textures remain hard.
    """
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 16 or not np.isfinite(image).all():
        raise ValueError('Expected finite RGB HWC data with height and width >=16')
    if not np.isfinite(threshold) or threshold <= 1:
        raise ValueError('threshold must be finite and exceed 1')
    if not isinstance(max_pairs, (int, np.integer)) or not 0 <= max_pairs <= 20:
        raise ValueError('max_pairs must be an integer in [0,20]')
    for value in (sample_limit, candidate_limit, refine_limit):
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError('Sample and candidate limits must be positive integers')
    if min(sample_limit, refine_limit) < 128:
        raise ValueError('At least 128 fitting samples required')
    if max_pairs == 0:
        return image.astype(np.float32), []
    h, w = image.shape[:2]; yy, xx = np.mgrid[:h, :w]
    y, x = yy.ravel()/h-.5, xx.ravel()/w-.5
    features = np.column_stack((y, x, y*y, x*x, x*y))
    plane = np.column_stack((np.ones(h*w), x, y))
    weights = (np.hanning(h)[:, None]*np.hanning(w)[None, :]).ravel()
    permutation = np.random.default_rng(0).permutation(h*w)
    count = min(sample_limit, int(.7*h*w)); train = permutation[:count]
    valid = permutation[count:count+min(8000, h*w-count)]
    block_ids = (y[valid] >= 0).astype(int)*2+(x[valid] >= 0).astype(int)
    rgb = image.reshape(-1, 3); remaining = rgb.copy()
    fy, fx = np.fft.fftfreq(h)*h, np.fft.fftfreq(w)*w
    ky_grid, kx_grid = np.meshgrid(fy, fx, indexing='ij')
    allowed = (np.hypot(ky_grid, kx_grid) > 6) & ((ky_grid > 0) | ((ky_grid == 0) & (kx_grid > 0)))
    parameters, records = np.empty((0, 5)), []
    while len(parameters) < max_pairs:
        trend = np.linalg.solve(plane.T @ (weights[:, None]*plane), plane.T @ (weights[:, None]*remaining))
        detrended = (remaining-plane @ trend).reshape(h, w, 3)
        amplitude = np.abs(np.fft.fft2(detrended*weights.reshape(h, w, 1), axes=(0, 1))).mean(axis=2)
        ratio = amplitude/(median_filter(amplitude, size=9, mode='wrap')+1e-10)
        candidate = allowed & (ratio > threshold) & (amplitude == maximum_filter(amplitude, size=3, mode='wrap'))
        for p in parameters:
            for sign in (-1, 1):
                dy = (ky_grid-sign*p[0]+h/2)%h-h/2
                dx = (kx_grid-sign*p[1]+w/2)%w-w/2
                candidate &= np.hypot(dy, dx) > .65
        positions = sorted(np.argwhere(candidate), key=lambda p:amplitude[tuple(p)], reverse=True)[:candidate_limit]
        if not positions:
            break
        if len(parameters):
            _, baseline_coeff, _ = _joint_projection(features[train], plane[train], rgb[train], weights[train], parameters)
            baseline_prediction = _basis(features[valid], plane[valid], parameters) @ baseline_coeff
        else:
            baseline_coeff = np.linalg.solve(plane[train].T @ (weights[train, None]*plane[train]),
                                              plane[train].T @ (weights[train, None]*rgb[train]))
            baseline_prediction = plane[valid] @ baseline_coeff
        accepted = None
        for iy, ix in positions:
            center = np.array([fy[iy], fx[ix]])
            attempts = [(np.vstack((parameters, [*center, 0., 0., 0.])), 'single_peak')]
            # A close pair can merge into ONE FFT peak whose single-phase fit
            # fails coherence. Try a split initialization only after that failure.
            if not len(parameters) and max_pairs >= 2:
                for offset in (np.array([.8, 0.]), np.array([0., .8])):
                    attempts.append((np.array([np.r_[center-offset, [0.,0.,0.]],
                                               np.r_[center+offset, [0.,0.,0.]]]), 'split_peak'))
            for initial, initialization in attempts:
                proposed, success, nit = _fit(features[train], plane[train], rgb[train], weights[train], initial, len(parameters))
                checked = _validate_model(features, plane, rgb, weights, train, valid, block_ids, proposed, baseline_prediction)
                if checked is None:
                    continue
                metadata, coherence = checked
                added = len(proposed)-len(parameters)
                record = dict(peak_ratio=float(ratio[iy, ix]), **metadata, initialization=initialization,
                              accepted_group_size=added, optimizer_success=success, optimizer_iterations=nit,
                              fit_samples=len(train), validation_samples=len(valid))
                accepted = proposed, [record.copy() for _ in range(added)], coherence
                break
            if accepted is not None:
                break
        if accepted is None:
            break
        parameters, new_records, coherence = accepted
        records.extend(new_records)
        _, full_coeff, full_basis = _joint_projection(features, plane, rgb, weights, parameters)
        remaining = rgb-full_basis[:, 3:] @ full_coeff[3:]
        for j, item in enumerate(records):
            item.update(coherence[j])
    if len(parameters):
        ids = np.arange(h*w) if h*w <= refine_limit else permutation[:refine_limit]
        parameters, success, nit = _fit(features[ids], plane[ids], rgb[ids], weights[ids], parameters, len(parameters), iterations=100)
        _, coeff, basis = _joint_projection(features, plane, rgb, weights, parameters)
        remaining = rgb-basis[:, 3:] @ coeff[3:]
        for j, record in enumerate(records):
            ky, kx, qyy, qxx, qxy = parameters[j]
            record.update(ky=float(ky), kx=float(kx), fy=float(ky/h), fx=float(kx/w),
                          qyy=float(qyy), qxx=float(qxx), qxy=float(qxy),
                          amplitude_rgb=np.hypot(coeff[3+2*j], coeff[4+2*j]).tolist(),
                          joint_optimizer_success=success, joint_iterations=nit, joint_fit_samples=len(ids))
    return remaining.reshape(h, w, 3).astype(np.float32), records
