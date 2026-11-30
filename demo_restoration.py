"""Reproducible evaluation and local gallery. Run from any working directory."""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from restoration import Restorer, suppress_periodic, estimate_sigma, ROOT
from utils.metrics import calculate_psnr, calculate_ssim


def read(path):
    a = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if a is None:
        raise ValueError(f'Cannot read {path}')
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB).astype(np.float32) / 255


def save(path, a):
    cv2.imencode('.png', cv2.cvtColor(np.rint(a.clip(0, 1)*255).astype('uint8'),
                                    cv2.COLOR_RGB2BGR))[1].tofile(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--noisy', type=Path, help='Process an actual noisy RGB image, without ground truth')
    p.add_argument('--sigma', type=float, help='Noise standard deviation in 0..255 units; default: Haar MAD')
    p.add_argument('--no-periodic', action='store_true')
    p.add_argument('--method', choices=['bins', 'continuous', 'quadratic', 'robust'], default='continuous',
                   help='Periodic estimator for --noisy input; historical synthetic gallery is unchanged')
    p.add_argument('--max-side', type=int, default=384, help='Synthetic demo resolution only')
    p.add_argument('--out', type=Path, default=ROOT/'results/quick_demo')
    p.add_argument('--count', type=int, default=5)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    restorer = Restorer()
    if args.noisy:
        y = read(args.noisy)
        out, info = restorer.restore(y, None if args.sigma is None else args.sigma/255,
                                     periodic=not args.no_periodic, method=args.method)
        save(args.out/'restored.png', out)
        (args.out/'inference.json').write_text(json.dumps(info, indent=2))
        print(args.out/'restored.png')
        return
    paths = sorted(ROOT.glob('kodim*.png'))[:args.count]
    if not paths:
        raise ValueError('No kodim*.png demonstration images found')
    rows, cards = [], []
    for index, path in enumerate(paths):
        c = read(path)
        scale = min(1, args.max_side/max(c.shape[:2]))
        if scale < 1:
            c = cv2.resize(c, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for mode in ['gaussian', 'mixed']:
            rng = np.random.default_rng(20260914+index)
            y = c + rng.normal(0, 50/255, c.shape).astype(np.float32)
            if mode == 'mixed':
                h, w = c.shape[:2]
                yy, xx = np.mgrid[:h, :w]
                stripe = .20*np.sin(2*np.pi*(19*xx/w+11*yy/h)) + .14*np.cos(2*np.pi*(7*xx/w-23*yy/h))
                y += stripe[:, :, None].astype(np.float32)
            # Standard synthetic additive noise stays floating point and unclipped.
            # Display PNGs are clipped; .npy files preserve the actual observations.
            start = time.perf_counter()
            dsp, peaks = suppress_periodic(y)
            sigma = estimate_sigma(dsp)
            cnn = restorer.denoise(y, estimate_sigma(y))
            hybrid = restorer.denoise(dsp, sigma)
            outputs = {'Noisy': y, 'FFT only': dsp.clip(0, 1), 'CNN only': cnn, 'FFT + CNN': hybrid}
            stem = path.stem+'_'+mode
            metrics = {name: {'psnr': calculate_psnr(a, c), 'ssim': calculate_ssim(a, c)}
                       for name, a in outputs.items()}
            row = dict(image=path.name, mode=mode, seed=20260914+index, shape=list(c.shape),
                       sigma_estimated=sigma, peaks=peaks, metrics=metrics,
                       seconds=time.perf_counter()-start)
            rows.append(row)
            np.save(args.out/(stem+'_observation.npy'), y)
            for name, a in [('clean', c), ('noisy', y), ('restored', hybrid)]:
                save(args.out/(stem+'_'+name+'.png'), a)
            col_count = 1 + len(outputs)
            fig, axes = plt.subplots(2, col_count, figsize=(3.2*col_count, 7), facecolor='#101827')
            displayed = {'Reference': c, **outputs}
            h, w = c.shape[:2]
            sy, sx = h//3, w//3
            for col, (name, a) in enumerate(displayed.items()):
                title = name if name == 'Reference' else f'{name}\n{metrics[name]["psnr"]:.2f} dB'
                axes[0, col].imshow(a.clip(0, 1)); axes[0, col].set_title(title, color='white', fontsize=12)
                axes[0, col].add_patch(plt.Rectangle((sx, sy), 80, 80, fill=False, edgecolor='#38d9cc'))
                axes[1, col].imshow(a[sy:sy+80, sx:sx+80].clip(0, 1), interpolation='nearest')
                for ax in axes[:, col]:
                    ax.axis('off')
            fig.suptitle(f'{path.stem} | {mode.upper()} | Observed-image-only inference | Pretrained DRUNet', color='white', fontsize=17)
            fig.tight_layout(); fig.savefig(args.out/(stem+'_comparison.jpg'), dpi=130, facecolor=fig.get_facecolor()); plt.close(fig)
            cards.append(f'<article><h2>{stem}</h2><img src="{stem}_comparison.jpg"><p>FFT + CNN: {metrics["FFT + CNN"]["psnr"]:.2f} dB; CNN: {metrics["CNN only"]["psnr"]:.2f} dB</p><label>拖动比较噪声图 / 恢复图 <input type="range" min="0" max="100" value="50" oninput="this.closest(\'article\').querySelector(\'.top\').style.clipPath=\'inset(0 \'+(100-this.value)+\'% 0 0)\'"></label><div class="compare"><img src="{stem}_noisy.png"><img class="top" src="{stem}_restored.png"></div></article>')
            (args.out/'metrics.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
            print(stem, {n: round(m['psnr'], 2) for n, m in metrics.items()}, flush=True)
    html = '<!doctype html><meta charset="utf-8"><title>DSP + CNN 去噪实验</title><style>body{background:#101827;color:#edf3fa;font:17px system-ui;max-width:1500px;margin:40px auto;padding:20px}h1{font-size:40px}article{margin:35px 0;padding:20px;background:#192638;border-radius:18px}img{max-width:100%}.compare{position:relative;width:768px;margin-top:15px}.compare img{width:100%;display:block}.compare .top{position:absolute;inset:0;clip-path:inset(0 50% 0 0)}input{width:300px}</style><h1>从强噪声与条纹干扰中恢复图像</h1><p>二维傅里叶尖峰检测 + 频域抑制 + DRUNet 卷积网络。固定种子、全部案例展示，无干净图输入网络。使用作者公开预训练权重。</p><p>这是合成实验，σ=50/255；混合噪声额外含两组周期干扰。指标基于未截断浮点观测，显示图片截断到 [0,1]。非真实手机噪声基准。</p>' + ''.join(cards)
    (args.out/'index.html').write_text(html, encoding='utf-8')
    columns = list(rows[0]['metrics']) if rows else []
    table = ['# 实测结果（预训练 DRUNet，非自行训练）', '',
             '| 图像 | 噪声 | ' + ' | '.join(columns) + ' |',
             '|---|---|' + '|'.join(['---:'] * len(columns)) + '|']
    for r in rows:
        table.append('| '+r['image']+' | '+r['mode']+' | '+' | '.join(f'{m["psnr"]:.2f}' for m in r['metrics'].values())+' |')
    for mode in ['gaussian', 'mixed']:
        subset = [r for r in rows if r['mode'] == mode]
        table.append('| **平均** | '+mode+' | '+' | '.join(f'{np.mean([r["metrics"][n]["psnr"] for r in subset]):.2f}' for n in rows[0]['metrics'])+' |')
    (args.out/'metrics.md').write_text('\n'.join(table)+'\n', encoding='utf-8')
    print('Gallery:', args.out/'index.html')


if __name__ == '__main__':
    main()
