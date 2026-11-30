"""Observation-only quadratic interference fitting with spatial validation.

Unlike the legacy estimator, weak/broad FFT peaks can propose a component, but
subtraction requires independent-pixel and spatial-coherence checks. All defaults
are fixed across images. Globally coherent natural textures remain ambiguous.
"""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import numpy as np
from scipy.ndimage import median_filter, maximum_filter
from scipy.optimize import minimize


def _projection(features, plane, target, weight, parameters, gradient=False):
    phase = 2*np.pi*(features @ parameters)
    cosine, sine = np.cos(phase), np.sin(phase)
    basis = np.column_stack((plane, cosine, sine))
    lhs = basis.T @ (weight[:, None]*basis)
    rhs = basis.T @ (weight[:, None]*target)
    # Tiny ridge only prevents numerical breakdown of the linear nuisance fit.
    coeff = np.linalg.solve(lhs + np.eye(lhs.shape[0])*1e-10, rhs)
    residual = target-basis @ coeff
    loss = float(np.sum(weight[:, None]*residual**2)/weight.sum())
    if not gradient:
        return loss, coeff, basis
    derivative = -sine[:, None]*coeff[-2] + cosine[:, None]*coeff[-1]
    factor = np.sum(residual*derivative, axis=1)*weight
    grad = -4*np.pi*(features.T @ factor)/weight.sum()
    return loss, grad


def _joint_projection(features, plane, target, weight, parameters, gradient=False):
    parameters = np.asarray(parameters).reshape(-1, 5)
    phase = 2*np.pi*(features @ parameters.T)
    cosine, sine = np.cos(phase), np.sin(phase)
    basis = np.column_stack((plane, np.stack((cosine, sine), axis=2).reshape(len(features), -1)))
    coeff = np.linalg.solve(basis.T @ (weight[:, None]*basis)+np.eye(basis.shape[1])*1e-10,
                            basis.T @ (weight[:, None]*target))
    residual = target-basis @ coeff
    loss = float(np.sum(weight[:, None]*residual**2)/weight.sum())
    if not gradient:
        return loss, coeff, basis
    gradients = []
    for j in range(len(parameters)):
        derivative = -sine[:, j, None]*coeff[3+2*j]+cosine[:, j, None]*coeff[4+2*j]
        factor = np.sum(residual*derivative, axis=1)*weight
        gradients.append(-4*np.pi*(features.T @ factor)/weight.sum())
    return loss, np.concatenate(gradients)


def estimate_interference_robust(image, threshold=6.0, max_pairs=6,
                                 sample_limit=20000, candidate_limit=8, refine_limit=80000):
    """Return DSP output and accepted components, never accepting a clean target.

    ky/kx are center frequencies (cycles/image); qyy/qxx/qxy are phase curvature.
    Broad-peak proposals are confirmed using pixels disjoint from optimization
    and coefficients fitted independently in four quadrants. This validation
    tests a global signal model; it does not prove a component is unwanted noise.
    """
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 16 or not np.isfinite(image).all():
        raise ValueError('Expected finite RGB HWC data with height and width >=16')
    if not np.isfinite(threshold) or threshold <= 1:
        raise ValueError('threshold must be finite and exceed 1')
    if not isinstance(max_pairs, (int, np.integer)) or not 0 <= max_pairs <= 20:
        raise ValueError('max_pairs must be an integer in [0,20]')
    if sample_limit < 128 or candidate_limit < 1 or refine_limit < 128:
        raise ValueError('sample_limit/refine_limit >=128 and candidate_limit >=1 required')
    if max_pairs == 0:
        return image.astype(np.float32), []
    h, w = image.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    y, x = yy.ravel()/h-.5, xx.ravel()/w-.5
    features = np.column_stack((y, x, y*y, x*x, x*y))
    plane = np.column_stack((np.ones(h*w), x, y))
    weight = (np.hanning(h)[:, None]*np.hanning(w)[None, :]).ravel()
    # A bounded random spatial sample avoids raster-stride aliasing. Validation
    # pixels are disjoint from training pixels, including at small resolutions.
    rng = np.random.default_rng(0)
    permutation = rng.permutation(h*w)
    train_count = min(int(sample_limit), int(.7*h*w))
    train = permutation[:train_count]
    valid = permutation[train_count:train_count+min(8000, h*w-train_count)]
    quadrant = (y[valid] >= 0).astype(int)*2+(x[valid] >= 0).astype(int)
    rgb = image.reshape(-1, 3)
    remaining = rgb.copy()
    fy = np.fft.fftfreq(h)*h
    fx = np.fft.fftfreq(w)*w
    ky_grid, kx_grid = np.meshgrid(fy, fx, indexing='ij')
    # Express cutoff in cycles/image, so resizing does not hide the same stripe.
    allowed = (np.hypot(ky_grid, kx_grid) > 6) & ((ky_grid > 0) | ((ky_grid == 0) & (kx_grid > 0)))
    peaks, all_parameters = [], []
    for _ in range(max_pairs):
        trend = np.linalg.solve(plane.T @ (weight[:, None]*plane), plane.T @ (weight[:, None]*remaining))
        detrended = (remaining-plane @ trend).reshape(h, w, 3)
        amplitude = np.abs(np.fft.fft2(detrended*weight.reshape(h, w, 1), axes=(0, 1))).mean(axis=2)
        ratio = amplitude/(median_filter(amplitude, size=9, mode='wrap')+1e-10)
        candidate = allowed & (ratio > threshold) & (amplitude == maximum_filter(amplitude, size=5, mode='wrap'))
        for previous in all_parameters:
            for sign in (-1, 1):
                dy = (ky_grid-sign*previous[0]+h/2)%h-h/2
                dx = (kx_grid-sign*previous[1]+w/2)%w-w/2
                candidate &= np.hypot(dy, dx) > 3
        positions = np.argwhere(candidate)
        if not len(positions):
            break
        positions = sorted(positions, key=lambda p: amplitude[tuple(p)], reverse=True)[:candidate_limit]
        accepted = None
        for iy, ix in positions:
            initial = np.array([fy[iy], fx[ix], 0., 0., 0.])
            bounds = [(v-1.5, v+1.5) for v in initial[:2]]+[(-6., 6.)]*3
            args = (features[train], plane[train], remaining[train], weight[train])
            fit = minimize(lambda p: _projection(*args, p, gradient=True), initial,
                           jac=True, method='L-BFGS-B', bounds=bounds,
                           options={'maxiter':100, 'ftol':1e-12, 'gtol':1e-8})
            if not np.isfinite(fit.fun) or fit.fun > _projection(*args, initial)[0]+1e-10:
                continue
            parameters = fit.x
            _, coeff, _ = _projection(*args, parameters)
            rms_amplitude = float(np.sqrt(np.mean(coeff[-2:]**2)*2))
            if rms_amplitude < .035:
                continue
            # Use the training coefficients without refitting the validation set.
            phase = 2*np.pi*(features[valid] @ parameters)
            vbasis = np.column_stack((plane[valid], np.cos(phase), np.sin(phase)))
            predicted = vbasis @ coeff
            nuisance = plane[valid] @ coeff[:-2]
            before = np.mean((remaining[valid]-nuisance)**2)
            after = np.mean((remaining[valid]-predicted)**2)
            benefit = float(before-after)
            if benefit < .0004:
                continue
            coherent_blocks, block_cosines = 0, []
            reference = coeff[-2:].ravel()
            for block in range(4):
                ids = valid[quadrant == block]
                if len(ids) < 16:
                    continue
                _, local_coeff, _ = _projection(features[ids], plane[ids], remaining[ids],
                                               np.ones(len(ids)), parameters)
                local = local_coeff[-2:].ravel()
                similarity = float(np.dot(local, reference)/(np.linalg.norm(local)*np.linalg.norm(reference)+1e-12))
                projection = float(np.dot(local, reference)/(np.dot(reference, reference)+1e-12))
                block_cosines.append(similarity)
                coherent_blocks += int(similarity >= .75 and projection >= .35)
            if coherent_blocks < 3:
                continue
            accepted = (parameters, dict(ky=float(parameters[0]), kx=float(parameters[1]),
                fy=float(parameters[0]/h), fx=float(parameters[1]/w),
                qyy=float(parameters[2]), qxx=float(parameters[3]), qxy=float(parameters[4]),
                peak_ratio=float(ratio[iy, ix]), validation_mse_reduction=benefit,
                coherent_blocks=coherent_blocks, block_cosines=block_cosines,
                optimizer_success=bool(fit.success), optimizer_iterations=int(fit.nit),
                fit_samples=len(train), validation_samples=len(valid)))
            break
        if accepted is None:
            break
        parameters, record = accepted
        all_parameters.append(parameters)
        peaks.append(record)
        # Jointly refit all amplitudes against the ORIGINAL observation. Sequential
        # subtraction otherwise biases amplitudes when components overlap.
        columns = [plane]
        for parameters in all_parameters:
            phase = 2*np.pi*(features @ parameters)
            columns.extend((np.cos(phase)[:, None], np.sin(phase)[:, None]))
        basis = np.column_stack(columns)
        coeff = np.linalg.solve(basis.T @ (weight[:, None]*basis)+np.eye(basis.shape[1])*1e-10,
                                basis.T @ (weight[:, None]*rgb))
        remaining = rgb-basis[:, 3:] @ coeff[3:]
        for index, record in enumerate(peaks):
            record['amplitude_rgb'] = np.hypot(coeff[3+2*index], coeff[4+2*index]).tolist()
    if peaks:
        # Once the component count is validated, jointly polish all nonlinear
        # parameters. This removes sequential bias and small-sample fitting noise.
        # Acceptance statistics above describe the pre-polish component proposal.
        ids = np.arange(h*w) if h*w <= refine_limit else permutation[:int(refine_limit)]
        initial = np.asarray(all_parameters).ravel()
        bounds = []
        for j, value in enumerate(initial):
            low, high = value-.3, value+.3
            if j%5 >= 2:
                low, high = max(-6., low), min(6., high)
            bounds.append((low, high))
        args = (features[ids], plane[ids], rgb[ids], weight[ids])
        fit = minimize(lambda p: _joint_projection(*args, p, gradient=True), initial,
                       jac=True, method='L-BFGS-B', bounds=bounds,
                       options={'maxiter':40, 'ftol':1e-12, 'gtol':1e-8})
        parameters = fit.x if np.isfinite(fit.fun) and fit.fun <= _joint_projection(*args, initial)[0]+1e-10 else initial
        _, coeff, basis = _joint_projection(features, plane, rgb, weight, parameters)
        remaining = rgb-basis[:, 3:] @ coeff[3:]
        for index, record in enumerate(peaks):
            ky, kx, qyy, qxx, qxy = parameters.reshape(-1, 5)[index]
            record.update(ky=float(ky), kx=float(kx), fy=float(ky/h), fx=float(kx/w),
                          qyy=float(qyy), qxx=float(qxx), qxy=float(qxy),
                          amplitude_rgb=np.hypot(coeff[3+2*index], coeff[4+2*index]).tolist(),
                          joint_optimizer_success=bool(fit.success), joint_iterations=int(fit.nit),
                          joint_fit_samples=len(ids))
    return remaining.reshape(h, w, 3).astype(np.float32), peaks
