"""Reproducible from-scratch CPU training on a declared LOCAL image split.

These files came from an existing test-image collection; this is a course-local
split, NOT a valid standard CBSD68 leaderboard protocol. Only 0000..0029 train;
0030..0039 select the checkpoint; 0040..0067 never enter training or selection.
"""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import argparse
import hashlib
import json
import time
import cv2
import numpy as np
import torch
from torch import nn
from tiny_cnn import CourseCNN
from restoration import ROOT
from demo_restoration import read
from utils.metrics import calculate_psnr


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def evaluate(model, cases):
    model.eval(); values = []
    for clean, noisy, sigma in cases:
        data = torch.from_numpy(noisy.transpose(2, 0, 1).copy())[None]
        data = torch.cat((data, torch.full_like(data[:, :1], sigma)), dim=1)
        output = model(data)[0].permute(1, 2, 0).numpy().clip(0, 1)
        values.append(calculate_psnr(output, clean))
    model.train()
    return float(np.mean(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--patch', type=int, default=48)
    args = parser.parse_args()
    if args.steps < 200 or args.batch_size < 1 or args.patch < 16:
        raise ValueError('steps>=200, batch>=1 and patch>=16 required')
    directory = ROOT/'results/course_training'; directory.mkdir(parents=True, exist_ok=True)
    weights = ROOT/'results/checkpoints/course_cnn.pth'
    if weights.exists():
        raise FileExistsError('A trained course checkpoint already exists; do not overwrite it silently')
    paths = sorted((ROOT/'data/test_clean').glob('*.png'))
    train_paths, val_paths, test_paths = paths[:30], paths[30:40], paths[40:68]
    if len(paths) != 68:
        raise ValueError('Expected all68 local images')
    torch.set_num_threads(4); torch.manual_seed(20261005)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(20261005)
    clean_images = [read(path) for path in train_paths]
    if any(min(image.shape[:2]) < args.patch for image in clean_images):
        raise ValueError('Training image too small for crop')
    val_cases = []
    for index, path in enumerate(val_paths):
        clean = read(path); scale = min(1., 256/max(clean.shape[:2]))
        if scale < 1:
            clean = cv2.resize(clean, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for level in (25/255, 50/255):
            noise = np.random.default_rng(76500+index*100+int(level*255)).normal(0, level, clean.shape).astype('float32')
            val_cases.append((clean, clean+noise, level))
    architecture = dict(channels=32, blocks=3); model = CourseCNN(**architecture)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=2e-5)
    manifest = dict(seed=20261005, architecture=architecture, parameters=sum(p.numel() for p in model.parameters()),
                    steps=args.steps, batch_size=args.batch_size, patch=args.patch,
                    optimizer=dict(name='AdamW', lr=1e-3, weight_decay=1e-4, gradient_clip=1.),
                    schedule='CosineAnnealingLR to2e-5', sigma='50% choose25/255 or50/255; 50% uniform5..60/255',
                    augmentation='random image/crop/90-degree rotation/horizontal reflection',
                    loss='MSE between un-clipped predicted clean image and clean crop',
                    training=[dict(image=p.name, sha256=digest(p)) for p in train_paths],
                    validation=[dict(image=p.name, sha256=digest(p)) for p in val_paths],
                    test_excluded=[p.name for p in test_paths],
                    source_sha256={p.name:digest(p) for p in (ROOT/'tiny_cnn.py', ROOT/'train_course_cnn.py')},
                    environment=dict(python=__import__('platform').python_version(), torch=torch.__version__, device='cpu', threads=4),
                    limitation='Local course split of existing test images; not standard dataset evaluation')
    (directory/'training_protocol.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    history = []; best = -float('inf'); baseline = evaluate(model, val_cases)
    history.append(dict(step=0, validation_psnr=baseline, loss=None, seconds=0))
    print('Training', manifest['parameters'], 'parameters; initial validation', round(baseline, 3), flush=True)
    start = time.perf_counter(); window_losses = []
    for step in range(1, args.steps+1):
        patches = []
        for _ in range(args.batch_size):
            image = clean_images[int(rng.integers(len(clean_images)))]
            sy = int(rng.integers(image.shape[0]-args.patch+1)); sx = int(rng.integers(image.shape[1]-args.patch+1))
            patch = image[sy:sy+args.patch, sx:sx+args.patch]
            patch = np.rot90(patch, int(rng.integers(4)))
            if rng.random() < .5: patch = patch[:, ::-1]
            patches.append(patch.transpose(2, 0, 1))
        target = torch.from_numpy(np.stack(patches).copy())
        levels = np.array([rng.choice([25.,50.])/255 if rng.random() < .5 else rng.uniform(5.,60.)/255
                           for _ in range(args.batch_size)], dtype='float32')
        sigma = torch.from_numpy(levels)[:, None, None, None]
        observation = target+torch.randn_like(target)*sigma
        data = torch.cat((observation, sigma.expand(-1, 1, args.patch, args.patch)), dim=1)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(data), target)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite training loss')
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step(); schedule.step(); window_losses.append(float(loss.detach()))
        if step%100 == 0 or step == args.steps:
            score = evaluate(model, val_cases)
            record = dict(step=step, validation_psnr=score, loss=float(np.mean(window_losses)),
                          seconds=time.perf_counter()-start, learning_rate=schedule.get_last_lr()[0])
            history.append(record); window_losses = []
            if score > best:
                best = score
                torch.save(dict(state_dict=model.state_dict(), architecture=architecture,
                                training_step=step, validation_psnr=score, seed=20261005), weights)
            (directory/'training_history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
            print(step, 'loss', round(record['loss'], 6), 'validation', round(score, 3),
                  'best', round(best, 3), 'seconds', round(record['seconds'], 1), flush=True)
    result = dict(complete=True, best_validation_psnr=best, initial_validation_psnr=baseline,
                  total_seconds=time.perf_counter()-start, checkpoint_sha256=digest(weights), steps=args.steps,
                  parameters=manifest['parameters'], checkpoint=str(weights.relative_to(ROOT)).replace('\\','/'))
    (directory/'training_summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
