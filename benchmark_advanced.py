"""Fixed robustness audit: all five images, two seeds, five noise conditions."""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import argparse
import hashlib
import json
import time
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from demo_restoration import read, save
from restoration import ROOT, Restorer, suppress_periodic, estimate_sigma
from spectral_estimation import estimate_interference
from utils.metrics import calculate_psnr, calculate_ssim


def synthesize(clean, mode, seed):
    rng = np.random.default_rng(seed)
    h,w = clean.shape[:2]
    yy,xx = np.mgrid[:h,:w]; xx,yy = xx/w,yy/h
    frequencies = [(11.,19.),(-23.,7.)] if mode=='grid' else [(11.23,19.37),(-23.32,7.41)]
    phase = rng.uniform(-np.pi,np.pi,2)
    stripe = np.zeros((h,w))
    if mode!='gaussian':
        for j, ((ky,kx),amplitude) in enumerate(zip(frequencies,[.20,.14])):
            chirp = (3*xx**2 if j==0 else -2*yy**2) if mode=='chirp' else 0
            stripe += amplitude*np.sin(2*np.pi*(ky*yy+kx*xx+chirp)+phase[j])
    sigma = (25 if seed%2==0 else 50)/255
    y = clean+stripe[:,:,None]+rng.normal(0,sigma,clean.shape)
    raw = y.copy()
    if mode=='clipped':
        y = np.rint(y.clip(0,1)*255)/255
    return y.astype('float32'), dict(sigma_true=sigma, frequencies=frequencies, phase=phase.tolist(),
        clipped_fraction=float(np.mean((raw<0)|(raw>1))) if mode=='clipped' else 0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count',type=int,default=5)
    p.add_argument('--max-side',type=int,default=256)
    p.add_argument('--out',type=__import__('pathlib').Path,default=ROOT/'results/advanced')
    args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    model=Restorer(); rows=[]; figures=[]
    for path in sorted(ROOT.glob('kodim*.png'))[:args.count]:
        clean=read(path); factor=min(1,args.max_side/max(clean.shape[:2]))
        if factor<1: clean=cv2.resize(clean,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
        for seed in [140,141]:
            for mode in ['gaussian','grid','offgrid','clipped','chirp']:
                y,truth=synthesize(clean,mode,seed)
                outputs={'Input':y.clip(0,1)}; times={}; levels={}; detections={}
                for name,fn in [('CNN',None),('Bin + CNN',suppress_periodic),('Continuous + CNN',estimate_interference)]:
                    start=time.perf_counter()
                    filtered,peaks=(y,[]) if fn is None else fn(y)
                    level=estimate_sigma(filtered)
                    outputs[name]=model.denoise(filtered,level)
                    times[name]=time.perf_counter()-start
                    levels[name]=level; detections[name]=peaks
                metrics={name:dict(psnr=calculate_psnr(a,clean),ssim=calculate_ssim(a,clean)) for name,a in outputs.items()}
                # Raw DSP error measured against clean only for evaluation.
                row=dict(image=path.name,mode=mode,seed=seed,shape=list(clean.shape),truth=truth,
                         metrics=metrics,seconds=times,sigma_estimates=levels,peaks=detections)
                rows.append(row)
                (args.out/'metrics.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
                print(path.stem,seed,mode,{n:round(m['psnr'],2) for n,m in metrics.items()},flush=True)
                if path.name==sorted(ROOT.glob('kodim*.png'))[0].name and seed==141:
                    stem=mode
                    np.save(args.out/(stem+'_observation.npy'),y)
                    fig,axes=plt.subplots(2,5,figsize=(16,7),facecolor='#101827')
                    for col,(name,a) in enumerate({'Reference':clean,**outputs}.items()):
                        axes[0,col].imshow(a.clip(0,1)); axes[0,col].set_title(name+('' if name=='Reference' else f'\n{metrics[name]["psnr"]:.2f} dB'),color='white')
                        h,w=a.shape[:2]; sy,sx=h//3,w//3
                        axes[0,col].add_patch(plt.Rectangle((sx,sy),50,50,fill=False,edgecolor='cyan'))
                        axes[1,col].imshow(a[sy:sy+50,sx:sx+50].clip(0,1),interpolation='nearest')
                        for ax in axes[:,col]: ax.axis('off')
                    fig.suptitle(mode.upper()+' | Same observation, no reference information in inference',color='white')
                    fig.tight_layout(); fig.savefig(args.out/(stem+'.jpg'),dpi=130); plt.close(fig)
                    figures.append(stem)
                    save(args.out/(stem+'_restored.png'),outputs['Continuous + CNN'])
    summary={}
    for mode in ['gaussian','grid','offgrid','clipped','chirp']:
        subset=[r for r in rows if r['mode']==mode]
        if not subset:continue
        summary[mode]={n:dict(psnr=float(np.mean([r['metrics'][n]['psnr'] for r in subset])),
                             ssim=float(np.mean([r['metrics'][n]['ssim'] for r in subset]))) for n in rows[0]['metrics']}
    metadata=dict(summary=summary,protocol='5 images x 2 seeds/noise levels x 5 conditions; all metrics clipped [0,1]',
                  weights_sha256=hashlib.sha256((ROOT/'results/checkpoints/drunet_color.pth').read_bytes()).hexdigest())
    (args.out/'summary.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    lines=['# 鲁棒性复查实测结果','', '| 条件 | 输入 | CNN | 单频点 + CNN | 连续估计 + CNN |','|---|---:|---:|---:|---:|']
    for mode,methods in summary.items():lines.append('| '+mode+' | '+' | '.join(f'{v["psnr"]:.2f}' for v in methods.values())+' |')
    lines+=['','所有 PSNR 单位为 dB。每条件 5 图 × 两档噪声（25/255、50/255），每档一个种子；不是每档多种子的方差估计。',
            '阈值 18，最多 6 个频率，固定所有案例。频率真值只用于合成和评估，未输入恢复算法。',
            '输入及输出统一截断后计算指标；与上一版原始浮点输入 PSNR 口径不同。',
            '这批图已用于开发，属于开发集鲁棒性检查，不是未见测试集。']
    (args.out/'summary.md').write_text('\n'.join(lines),encoding='utf-8')
    html='<!doctype html><meta charset="utf-8"><title>连续频率估计鲁棒性实验</title><style>body{background:#101827;color:white;font:18px system-ui;max-width:1600px;margin:40px auto}img{width:100%}section{margin:30px 0}</style><h1>鲁棒性复查：成功与失败一起展示</h1><p>预训练 DRUNet + 自行实现的连续频率估计；展示第一张图的全部五种条件，无按结果选图。</p>'
    for stem in figures:html+=f'<section><h2>{stem}</h2><img src="{stem}.jpg"></section>'
    (args.out/'index.html').write_text(html,encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
