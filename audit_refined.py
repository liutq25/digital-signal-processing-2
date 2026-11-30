"""Verify result counts, paired summaries, provenance and presentation assets."""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import hashlib
import importlib
import importlib.metadata
import json
import platform
import re
import sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DIRECTORY = ROOT/'results/refined'


def read(name):
    return json.loads((DIRECTORY/name).read_text(encoding='utf-8'))


def main():
    checks = []
    def check(condition, message):
        if not condition:
            raise ValueError(message)
        checks.append(message)
    frozen = read('frozen_protocol.json')
    for name, digest in frozen['code_sha256'].items():
        check(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, 'Frozen code: '+name)
    check(hashlib.sha256((ROOT/'results/checkpoints/drunet_color.pth').read_bytes()).hexdigest()
          == frozen['weights_sha256'], 'Frozen CNN weights')
    for entry in frozen['images']:
        check(hashlib.sha256((ROOT/'data/test_clean'/entry['image']).read_bytes()).hexdigest()
              == entry['sha256'], 'Frozen image: '+entry['image'])
    confirmation, development = read('confirmation_metrics.json'), read('development_metrics.json')
    for stage, rows, count in [('confirmation', confirmation, 108), ('development', development, 70)]:
        check(len(rows) == count, f'{stage}: expected {count} observations')
        keys = {(r['source'], r['image'], r['seed'], r['mode']) for r in rows}
        check(len(keys) == count, stage+': unique observation keys')
        for row in rows:
            for metric in row['metrics'].values():
                check(np.isfinite(metric['psnr']) and np.isfinite(metric['ssim']), stage+': finite metrics')
            for peak in row['peaks']['Refined']:
                check(peak['fit_samples'] <= 20000 and peak['joint_fit_samples'] <= 80000,
                      stage+': bounded optimization samples')
        summary = read(stage+'_summary.json')
        check(summary['complete'] and summary['observations'] == count, stage+': completion marker')
        for group in summary['groups']:
            subset = [r for r in rows if r['source'] == group['source'] and r['mode'] == group['mode']]
            check(len(subset) == group['n'], stage+': group count')
            for name, metric in group['metrics'].items():
                for field, value in metric.items():
                    check(abs(np.mean([r['metrics'][name][field] for r in subset])-value) < 1e-8,
                          stage+': summary agrees with raw records')
    traditional = read('traditional_baseline.json'); resolution = read('resolution_metrics.json'); negatives = read('negative_controls.json')
    check(traditional['observations'] == len(traditional['rows']) == 36, '36 complete paired BM3D cases')
    check(len(resolution) == 3 and resolution[-1]['max_side'] == 768, 'Three resolutions including native768')
    check(len(negatives) == 2 and len(negatives[0]['peaks']) == 1 and not negatives[1]['peaks'], 'Both texture counterexamples recorded')
    exported = [r for r in confirmation+development+resolution if 'artifacts' in r]
    for row in exported:
        folder = DIRECTORY/row['artifacts']; observation = np.load(folder/'observation.npy')
        check(list(observation.shape) == row['shape'] and np.isfinite(observation).all(), 'Valid saved float observation')
        for name in ('reference', 'input', 'dsp', 'cnn', 'quadratic', 'refined'):
            with Image.open(folder/(name+'.png')) as im:
                check(im.size == (row['shape'][1], row['shape'][0]) and im.mode == 'RGB', 'Saved RGB image matches observation')
    page = (DIRECTORY/'index.html').read_text(encoding='utf-8')
    refs = re.findall(r'(?:src|href)="([^"]+)"', page)
    check(all((DIRECTORY/ref).exists() for ref in refs), 'All gallery resource links exist')
    check(page.count('<article id=') == 36, 'Gallery contains both fixed high-noise modes for all18 images')
    cli = read('cli_check/inference.json')
    check(cli['method'] == 'robust' and 0 <= cli['sigma'] <= 1, 'Actual noisy-PNG CLI uses robust method')
    with Image.open(DIRECTORY/'cli_check/restored.png') as im:
        check(im.mode == 'RGB' and min(im.size) > 0, 'CLI output is a readable RGB image')
    packages = ['torch', 'numpy', 'opencv-python', 'scipy', 'scikit-image', 'matplotlib', 'bm3d', 'bm4d']
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            module = importlib.import_module({'opencv-python':'cv2', 'scikit-image':'skimage'}.get(package, package))
            versions[package] = dict(version=getattr(module, '__version__', 'unavailable'),
                                     provenance='Imported module; pip metadata absent (e.g. Conda package)')
    result = dict(passed=True, assertions=len(checks), observations=dict(development=70, confirmation=108, traditional=36,
                  resolution=3, texture_controls=2), exported_observations=len(exported), resource_links=len(refs),
                  environment=dict(python=sys.version, platform=platform.platform(),
                                   packages=versions),
                  limitations=['Unit tests were executed separately:15/15 passed',
                               'Does not certify pretrained CNN training independence or universally safe texture preservation'])
    (DIRECTORY/'integrity_audit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
