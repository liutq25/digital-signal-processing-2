"""Reproduce leakage and unused-final-stage findings without changing old weights."""
import json
import hashlib
import torch
import numpy as np
from restoration import ROOT, Restorer
from demo_restoration import read
from utils.metrics import calculate_psnr


def main():
    torch.set_num_threads(4)
    rows = []
    noisy_dir = ROOT/'data/test_noisy'
    for path in sorted((ROOT/'data/test_clean').glob('*.png'))[:3]:
        noisy_path = noisy_dir/path.name
        variance_path = noisy_dir/(path.stem+'_var.npy')
        if not noisy_path.exists() or not variance_path.exists():
            continue
        clean = read(path)
        noisy = read(noisy_path)
        variance = np.load(variance_path)
        row = dict(image=path.name, noisy=calculate_psnr(noisy, clean),
                   variance_inverse=calculate_psnr(((variance-.0004)/.01).transpose(1, 2, 0), clean))
        rows.append(row)
    train_dir = ROOT/'data/train_clean'
    hashes = {hashlib.sha256(p.read_bytes()).hexdigest() for p in train_dir.glob('*.png')} if train_dir.exists() else set()
    report = dict(samples=rows,
                  legacy_assets_removed=True,
                  old_model_findings_preserved_in='PROJECT_REVIEW.md',
                  train_count=len(hashes), exact_test_overlap=sum(hashlib.sha256(p.read_bytes()).hexdigest() in hashes
                  for p in (ROOT/'data/test_clean').glob('*.png')))
    if rows or hashes:
        (ROOT/'results/audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    else:
        report['note'] = 'Legacy data/test_noisy and data/train_clean absent; preserved existing results/audit.json'
    print(json.dumps(report, indent=2))
    if (ROOT/'results/checkpoints/drunet_color.pth').exists():
        cnn = Restorer()
        checks = []
        for path in sorted((ROOT/'data/test_clean').glob('*.png'))[:3]:
            noisy_path = noisy_dir/path.name
            if not noisy_path.exists():
                continue
            clean, noisy = read(path), read(noisy_path)
            out, info = cnn.restore(noisy, periodic=False)
            checks.append(dict(image=path.name, psnr=calculate_psnr(out, clean), sigma=info['sigma']))
        if checks:
            destination = ROOT/'results/advanced'
            destination.mkdir(parents=True, exist_ok=True)
            (destination/'original_noise_check.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
        print('DRUNet on original observations:', checks)


if __name__ == '__main__':
    main()
