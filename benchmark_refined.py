"""Paired development regression and frozen-parameter confirmation experiments.

Development uses the already inspected 70 observations. Confirmation uses local
images 0050..0067 and two new noise seeds per image. Neither establishes that
the public pretrained CNN never saw these images in its original training set.
"""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from restoration import ROOT, Restorer, estimate_sigma
from spectral_estimation import estimate_interference
from robust_spectral import estimate_interference_robust
from demo_restoration import read, save
from benchmark_advanced import synthesize
from utils.metrics import calculate_psnr, calculate_ssim

CONFIG = dict(threshold=6., max_pairs=6, sample_limit=20000, candidate_limit=8, refine_limit=80000)
DIRECTORY = ROOT/'results/refined'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resize(path):
    clean = read(path)
    scale = min(1., 256/max(clean.shape[:2]))
    return cv2.resize(clean, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else clean


def metrics(array, clean):
    array = array.clip(0, 1)
    return dict(psnr=calculate_psnr(array, clean), ssim=calculate_ssim(array, clean))


def old_holdout(index):
    path = sorted((ROOT/'data/test_clean').glob('*.png'))[40+index]
    clean = resize(path)
    h, w = clean.shape[:2]
    yy, xx = np.mgrid[:h, :w]; yy, xx = yy/h-.5, xx/w-.5
    rng = np.random.default_rng(20260915+index)
    sigma = float(rng.uniform(.05, .20))
    noise = rng.normal(0, sigma, clean.shape).astype('float32')
    stripe = np.zeros_like(clean)
    for _ in range(1+index%3):
        ky, kx = rng.uniform(10, 35, 2)*rng.choice([-1, 1], 2)
        qyy, qxx = rng.uniform(-3, 3, 2); qxy = float(rng.uniform(-1.5, 1.5))
        phase = rng.uniform(-np.pi, np.pi, 3); amplitude = rng.uniform(.08, .20, 3)
        angle = 2*np.pi*(ky*yy+kx*xx+qyy*yy**2+qxx*xx**2+qxy*xx*yy)
        stripe += (amplitude*np.cos(angle[:, :, None]+phase)).astype('float32')
    return path, clean, noise, stripe, sigma


def development_cases():
    baseline = json.loads((ROOT/'results/advanced/metrics.json').read_text())
    quadratic = json.loads((ROOT/'results/advanced/quadratic_metrics.json').read_text())
    for old, quad in zip(baseline, quadratic):
        assert (old['image'], old['mode'], old['seed']) == (quad['image'], quad['mode'], quad['seed'])
        path = ROOT/old['image']; clean = resize(path)
        observation, truth = synthesize(clean, old['mode'], old['seed'])
        yield dict(image=path.name, source='development50', mode=old['mode'], seed=old['seed'],
                   sha256=digest(path), shape=list(clean.shape), sigma_true=truth['sigma_true'],
                   truth=truth, old_metrics={'Input':old['metrics']['Input'], 'CNN':old['metrics']['CNN'],
                   'Quadratic':quad['quadratic']}), clean, observation
    baseline = json.loads((ROOT/'results/advanced/holdout_metrics.json').read_text())
    for index in range(10):
        path, clean, noise, stripe, sigma = old_holdout(index)
        for mode_index, mode in enumerate(('gaussian', 'random_quadratic')):
            old = baseline[2*index+mode_index]
            assert old['image'] == path.name and old['mode'] == mode
            observation = clean+noise+(stripe if mode != 'gaussian' else 0)
            yield dict(image=path.name, source='former_holdout_now_development', mode=mode,
                       seed=20260915+index, sha256=digest(path), shape=list(clean.shape),
                       sigma_true=sigma, truth=old['truth'], old_metrics={key:old['metrics'][key]
                       for key in ('Input', 'CNN', 'Quadratic')}), clean, observation


def confirmation_cases(paths):
    for index, path in enumerate(paths):
        clean = resize(path); h, w = clean.shape[:2]
        yy, xx = np.mgrid[:h, :w]; yy, xx = yy/h-.5, xx/w-.5
        for repeat in range(2):
            seed = 20261004+100*index+repeat
            rng = np.random.default_rng(seed); sigma = (25 if repeat == 0 else 50)/255
            noise = rng.normal(0, sigma, clean.shape).astype('float32')
            stripe = np.zeros_like(clean); truth = []
            for _ in range(1+(index+repeat)%3):
                ky, kx = rng.uniform(10, 35, 2)*rng.choice([-1, 1], 2)
                qyy, qxx = rng.uniform(-3, 3, 2); qxy = float(rng.uniform(-1.5, 1.5))
                phase = rng.uniform(-np.pi, np.pi, 3); amplitude = rng.uniform(.08, .20, 3)
                angle = 2*np.pi*(ky*yy+kx*xx+qyy*yy**2+qxx*xx**2+qxy*xx*yy)
                stripe += (amplitude*np.cos(angle[:, :, None]+phase)).astype('float32')
                truth.append(dict(ky=float(ky), kx=float(kx), qyy=float(qyy), qxx=float(qxx),
                                  qxy=qxy, amplitude=amplitude.tolist(), phase=phase.tolist()))
            for mode in ('gaussian', 'random_quadratic', 'clipped_quadratic'):
                observation = clean+noise+(stripe if mode != 'gaussian' else 0)
                clipping = float(np.mean((observation < 0) | (observation > 1)))
                if mode == 'clipped_quadratic':
                    observation = np.rint(observation.clip(0, 1)*255)/255
                yield dict(image=path.name, source='confirmation18', mode=mode, seed=seed,
                           repeat=repeat, sha256=digest(path), shape=list(clean.shape),
                           sigma_true=sigma, truth=truth if mode != 'gaussian' else [],
                           clipped_fraction=clipping if mode == 'clipped_quadratic' else 0), clean, observation


def save_case(row, clean, observation, outputs):
    name = f"{Path(row['image']).stem}_{row['seed']}_{row['mode']}"
    folder = DIRECTORY/'cases'/name; folder.mkdir(parents=True, exist_ok=True)
    for method, array in {'Reference':clean, 'Input':observation, **outputs}.items():
        save(folder/(method.lower()+'.png'), array)
    np.save(folder/'observation.npy', observation)
    row['artifacts'] = str(folder.relative_to(DIRECTORY)).replace('\\', '/')


def summarize(rows, stage):
    groups = sorted(set((r['source'], r['mode']) for r in rows)); summary = []
    rng = np.random.default_rng(7104)
    for source, mode in groups:
        subset = [r for r in rows if (r['source'], r['mode']) == (source, mode)]
        names = list(subset[0]['metrics'])
        entry = dict(source=source, mode=mode, n=len(subset), metrics={
            name:{metric:float(np.mean([r['metrics'][name][metric] for r in subset]))
                  for metric in ('psnr', 'ssim')} for name in names})
        gains = np.array([r['metrics']['Refined']['psnr']-r['metrics']['Quadratic']['psnr'] for r in subset])
        # Noise realizations from one image are correlated; bootstrap IMAGE means.
        image_gains = np.array([np.mean([gains[j] for j, r in enumerate(subset) if r['image'] == image])
                                for image in sorted(set(r['image'] for r in subset))])
        bootstrap = np.mean(rng.choice(image_gains, (5000, len(image_gains)), replace=True), axis=1)
        entry.update(mean_gain=float(gains.mean()), min_gain=float(gains.min()), max_gain=float(gains.max()),
                     wins=int(np.sum(gains > .1)), losses=int(np.sum(gains < -.1)),
                     paired_image_bootstrap95=np.percentile(bootstrap, [2.5, 97.5]).tolist(),
                     refined_peak_counts=[len(r['peaks']['Refined']) for r in subset],
                     seconds={key:float(np.mean([r['seconds'][key] for r in subset])) for key in subset[0]['seconds']})
        summary.append(entry)
    result = dict(stage=stage, complete=True, observations=len(rows), config=CONFIG, groups=summary)
    (DIRECTORY/(stage+'_summary.json')).write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['development', 'confirmation'], required=True)
    args = parser.parse_args(); DIRECTORY.mkdir(parents=True, exist_ok=True)
    paths = sorted((ROOT/'data/test_clean').glob('*.png'))[50:68]
    if len(paths) != 18:
        raise ValueError('Expected 18 confirmation images at indices 50..67')
    manifest = dict(protocol='18 images x 2 noise seeds/levels x 3 conditions =108; longest side256; '
                    'all methods see identical observations; RGB clipped PSNR/SSIM; oracle sigma is diagnostic only',
                    config=CONFIG, images=[dict(image=p.name, sha256=digest(p)) for p in paths],
                    seeds=[20261004+100*i+r for i in range(18) for r in range(2)],
                    code_sha256={p.name:digest(p) for p in [ROOT/'robust_spectral.py', ROOT/'benchmark_refined.py', ROOT/'restoration.py']},
                    weights_sha256=digest(ROOT/'results/checkpoints/drunet_color.pth'),
                    environment=dict(python=platform.python_version(), torch=torch.__version__,
                                     numpy=np.__version__, device='cpu', threads=4),
                    limitation='Engineering confirmation, not independently certified CNN training holdout')
    if args.stage == 'confirmation':
        manifest_path = DIRECTORY/'frozen_protocol.json'
        if manifest_path.exists() and json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
            raise ValueError('Frozen protocol changed: do not silently reuse the confirmation set for tuning')
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    model = Restorer(device='cpu', threads=4)
    model.denoise(np.full((32, 32, 3), .5, dtype='float32'), .1)
    cases = development_cases() if args.stage == 'development' else confirmation_cases(paths)
    rows = []
    for row, clean, observation in cases:
        start = time.perf_counter()
        filtered, peaks = estimate_interference_robust(observation, **CONFIG)
        dsp_seconds = time.perf_counter()-start
        sigma = estimate_sigma(filtered)
        start = time.perf_counter(); refined = model.denoise(filtered, sigma)
        refined_seconds = time.perf_counter()-start+dsp_seconds
        outputs = {'DSP':filtered.clip(0, 1), 'Refined':refined}
        row['metrics'] = {name:metrics(out, clean) for name, out in outputs.items()}
        row['seconds'] = {'refined_dsp':dsp_seconds, 'refined_total':refined_seconds}
        row['peaks'] = {'Refined':peaks}; row['sigma_estimate'] = sigma
        if args.stage == 'development':
            old = row.pop('old_metrics')
            if abs(metrics(observation, clean)['psnr']-old['Input']['psnr']) > 1e-5:
                raise ValueError('Development observation differs from archived baseline')
            row['metrics'] = {**old, **row['metrics']}
            export = row['mode'] == 'chirp' or (row['image'] == '0048.png' and row['mode'] == 'random_quadratic')
            if export:
                # Recompute paired baseline images and timings for visual comparisons.
                start = time.perf_counter(); legacy, _ = estimate_interference(observation, phase_order=2)
                row['seconds']['quadratic_dsp'] = time.perf_counter()-start
                outputs['Quadratic'] = model.denoise(legacy, estimate_sigma(legacy))
                outputs['CNN'] = model.denoise(observation, estimate_sigma(observation))
                assert abs(metrics(outputs['Quadratic'], clean)['psnr']-old['Quadratic']['psnr']) < 1e-4
        else:
            start = time.perf_counter(); cnn = model.denoise(observation, estimate_sigma(observation))
            row['seconds']['cnn_total'] = time.perf_counter()-start
            start = time.perf_counter(); legacy, detected = estimate_interference(observation, phase_order=2)
            row['seconds']['quadratic_dsp'] = time.perf_counter()-start
            legacy_output = model.denoise(legacy, estimate_sigma(legacy))
            row['seconds']['quadratic_total'] = time.perf_counter()-start
            outputs.update(CNN=cnn, Quadratic=legacy_output)
            row['peaks']['Quadratic'] = detected
            row['metrics'] = {name:metrics(out, clean) for name, out in
                              {'Input':observation, **outputs}.items()}
            if row['mode'] == 'random_quadratic':
                oracle = model.denoise(filtered, row['sigma_true'])
                row['metrics']['RefinedOracleSigma'] = metrics(oracle, clean)
            export = row['repeat'] == 1 and row['mode'] != 'gaussian'
        if export:
            save_case(row, clean, observation, outputs)
        rows.append(row)
        (DIRECTORY/(args.stage+'_metrics.json')).write_text(json.dumps(rows, indent=2), encoding='utf-8')
        print(len(rows), row['image'], row['mode'], row['seed'],
              {key:round(value['psnr'], 2) for key, value in row['metrics'].items()},
              'components', len(peaks), flush=True)
    expected = 70 if args.stage == 'development' else 108
    if len(rows) != expected:
        raise ValueError(f'Incomplete experiment: {len(rows)}/{expected}')
    print(json.dumps(summarize(rows, args.stage), indent=2), flush=True)


if __name__ == '__main__':
    main()
