"""Traditional baseline, resolution scaling and identifiable-model counterexamples."""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import argparse
import hashlib
import importlib.metadata
import json
import time
import cv2
import numpy as np
from benchmark_refined import CONFIG, DIRECTORY, confirmation_cases, metrics
from benchmark_advanced import synthesize
from demo_restoration import read, save
from restoration import ROOT, Restorer, estimate_sigma
from spectral_estimation import estimate_interference
from robust_spectral import estimate_interference_robust


def traditional():
    import bm3d
    rows = json.loads((DIRECTORY/'confirmation_metrics.json').read_text(encoding='utf-8'))
    if len(rows) != 108:
        raise ValueError('Complete confirmation before computing the paired traditional baseline')
    profile = bm3d.BM3DProfile(); profile.num_threads = 4
    paths = sorted((ROOT/'data/test_clean').glob('*.png'))[50:68]
    records = []
    for row, clean, observation in confirmation_cases(paths):
        if row['mode'] != 'random_quadratic':
            continue
        reference = next(r for r in rows if (r['image'], r['seed'], r['mode']) == (row['image'], row['seed'], row['mode']))
        start = time.perf_counter(); filtered, _ = estimate_interference_robust(observation, **CONFIG)
        dsp_seconds = time.perf_counter()-start
        level = estimate_sigma(filtered)
        assert abs(level-reference['sigma_estimate']) < 1e-8
        start = time.perf_counter(); result = bm3d.bm3d_rgb(filtered, level, profile=profile).clip(0, 1)
        bm_seconds = time.perf_counter()-start
        record = dict(image=row['image'], seed=row['seed'], sigma_estimate=level,
                      metrics={'DSP_BM3D':metrics(result, clean), 'DSP_CNN':reference['metrics']['Refined']},
                      seconds=dict(bm3d=bm_seconds, dsp=dsp_seconds, total=bm_seconds+dsp_seconds,
                                   cnn_system=reference['seconds']['refined_total']))
        if 'artifacts' in reference:
            save(DIRECTORY/reference['artifacts']/'bm3d.png', result)
        records.append(record)
        payload = dict(package_version=importlib.metadata.version('bm3d'),
                       profile='np defaults, num_threads=4, colorspace=opp', observations=len(records),
                       protocol='All 18 confirmation images x both noise realizations, no cherry-picking; '
                                'identical DSP output and identical estimated sigma for both denoisers', rows=records)
        if len(records) == 36:
            gains = np.array([r['metrics']['DSP_CNN']['psnr']-r['metrics']['DSP_BM3D']['psnr'] for r in records])
            image_gains = gains.reshape(18, 2).mean(axis=1)
            bootstrap = np.random.default_rng(5104).choice(image_gains, (5000, 18), replace=True).mean(axis=1)
            payload['summary'] = dict(metrics={name:{metric:float(np.mean([r['metrics'][name][metric] for r in records]))
                                                   for metric in ('psnr', 'ssim')} for name in ('DSP_BM3D', 'DSP_CNN')},
                                      cnn_gain=float(gains.mean()), min_gain=float(gains.min()),
                                      max_gain=float(gains.max()), cnn_wins=int(np.sum(gains > .1)),
                                      cnn_losses=int(np.sum(gains < -.1)),
                                      paired_image_bootstrap95=np.percentile(bootstrap, [2.5, 97.5]).tolist(),
                                      seconds={key:float(np.mean([r['seconds'][key] for r in records])) for key in records[0]['seconds']})
        (DIRECTORY/'traditional_baseline.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
        print('BM3D', len(records), row['image'], row['seed'],
              {name:round(m['psnr'], 2) for name, m in record['metrics'].items()}, round(bm_seconds, 2), flush=True)


def resolution():
    model = Restorer(device='cpu', threads=4); clean_original = read(ROOT/'kodim05_motorcycle.png')
    rows = []
    for maximum in (256, 512, 768):
        scale = min(1, maximum/max(clean_original.shape[:2]))
        clean = cv2.resize(clean_original, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else clean_original
        observation, truth = synthesize(clean, 'chirp', 141)
        row = dict(image='kodim05_motorcycle.png', source='resolution_development', mode='chirp', seed=141,
                   max_side=maximum, shape=list(clean.shape), metrics={'Input':metrics(observation, clean)},
                   seconds={}, peaks={})
        outputs = {}
        for name in ('CNN', 'Quadratic', 'Refined'):
            start = time.perf_counter()
            if name == 'CNN': filtered, peaks = observation, []
            elif name == 'Quadratic': filtered, peaks = estimate_interference(observation, phase_order=2)
            else: filtered, peaks = estimate_interference_robust(observation, **CONFIG)
            dsp_time = time.perf_counter()-start
            outputs[name] = model.denoise(filtered, estimate_sigma(filtered))
            row['seconds'][name] = dict(dsp=dsp_time, total=time.perf_counter()-start)
            row['metrics'][name] = metrics(outputs[name], clean); row['peaks'][name] = peaks
            if name == 'Refined':
                outputs['DSP'] = filtered.clip(0, 1)
                row['metrics']['DSP'] = metrics(filtered, clean)
        if maximum == 768:
            folder = DIRECTORY/'cases/motorcycle_native768'; folder.mkdir(parents=True, exist_ok=True)
            for name, array in {'Reference':clean, 'Input':observation, **outputs}.items():
                save(folder/(name.lower()+'.png'), array)
            np.save(folder/'observation.npy', observation)
            row['artifacts'] = str(folder.relative_to(DIRECTORY)).replace('\\', '/')
        rows.append(row)
        (DIRECTORY/'resolution_metrics.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
        print('Resolution', maximum, {name:round(m['psnr'], 2) for name, m in row['metrics'].items()}, flush=True)


def negatives():
    h, w = 128, 160; yy, xx = np.mgrid[:h, :w]
    stripe = .2*np.cos(2*np.pi*(13.27*xx/w+9.31*yy/h))
    folder = DIRECTORY/'negative_controls'; folder.mkdir(parents=True, exist_ok=True)
    records = []
    for name in ('coherent_natural_texture', 'localized_natural_texture'):
        pattern = stripe.copy()
        if name == 'localized_natural_texture':
            pattern[(yy >= h//2) | (xx >= w//2)] = 0
        clean = np.repeat((.5+pattern)[:, :, None], 3, axis=2).astype('float32')
        out, peaks = estimate_interference_robust(clean, **CONFIG)
        save(folder/(name+'_input.png'), clean); save(folder/(name+'_dsp.png'), out)
        records.append(dict(name=name, peaks=peaks, removed_rms=float(np.sqrt(np.mean((out-clean)**2))),
                            psnr_against_input=None if np.array_equal(out, clean) else metrics(out, clean)['psnr'],
                            caveat='No injected noise; any removed component is unwanted signal loss'))
    (DIRECTORY/'negative_controls.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    print('Negative controls', [(r['name'], len(r['peaks']), r['removed_rms']) for r in records], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', choices=['traditional', 'resolution', 'negative'], required=True)
    args = p.parse_args(); DIRECTORY.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((DIRECTORY/'frozen_protocol.json').read_text(encoding='utf-8'))
    if frozen['code_sha256']['robust_spectral.py'] != hashlib.sha256((ROOT/'robust_spectral.py').read_bytes()).hexdigest():
        raise ValueError('Estimator changed after confirmation was frozen')
    {'traditional':traditional, 'resolution':resolution, 'negative':negatives}[args.experiment]()


if __name__ == '__main__':
    main()
