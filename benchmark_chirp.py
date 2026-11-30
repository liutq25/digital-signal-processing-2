"""Evaluate quadratic phase extension on the exact prior 50 observations."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import json
import time
import hashlib
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from restoration import ROOT, Restorer, estimate_sigma
from spectral_estimation import estimate_interference
from demo_restoration import read
from benchmark_advanced import synthesize
from utils.metrics import calculate_psnr, calculate_ssim


def main():
    directory=ROOT/'results/advanced'
    baseline=json.loads((directory/'metrics.json').read_text())
    provenance=json.loads((directory/'summary.json').read_text())
    digest=hashlib.sha256((ROOT/'results/checkpoints/drunet_color.pth').read_bytes()).hexdigest()
    if digest!=provenance['weights_sha256']:raise ValueError('CNN weights differ from baseline')
    model=Restorer(); rows=[]
    for old in baseline:
        clean=read(ROOT/old['image'])
        factor=min(1,max(old['shape'][:2])/max(clean.shape[:2]))
        if factor<1:clean=cv2.resize(clean,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
        if list(clean.shape)!=old['shape']:raise ValueError('Image size differs from baseline')
        y,truth=synthesize(clean,old['mode'],old['seed'])
        if abs(calculate_psnr(y.clip(0,1),clean)-old['metrics']['Input']['psnr'])>1e-5:
            raise ValueError('Observation does not match baseline; refusing an unpaired comparison')
        start=time.perf_counter()
        filtered,peaks=estimate_interference(y,phase_order=2)
        sigma=estimate_sigma(filtered); restored=model.denoise(filtered,sigma)
        metric=dict(psnr=calculate_psnr(restored,clean),ssim=calculate_ssim(restored,clean))
        row=dict(image=old['image'],mode=old['mode'],seed=old['seed'],linear=old['metrics']['Continuous + CNN'],
                 quadratic=metric,seconds=time.perf_counter()-start,peaks=peaks,sigma=sigma)
        rows.append(row)
        (directory/'quadratic_metrics.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
        print(row['image'],row['seed'],row['mode'],round(row['linear']['psnr'],2),round(metric['psnr'],2),flush=True)
        if old['image']=='kodim04_girl.png' and old['seed']==141:
            z,_=estimate_interference(y); linear=model.denoise(z,estimate_sigma(z))
            arrays=[clean,y.clip(0,1),linear,restored]
            fig,axes=plt.subplots(2,4,figsize=(14,7),facecolor='#101827')
            for col,(a,title) in enumerate(zip(arrays,['Reference','Observed',f'Linear phase + CNN\n{row["linear"]["psnr"]:.2f} dB',f'Quadratic phase + CNN\n{metric["psnr"]:.2f} dB'])):
                axes[0,col].imshow(a); axes[0,col].set_title(title,color='white')
                h,w=a.shape[:2]; sy,sx=h//3,w//3
                axes[0,col].add_patch(plt.Rectangle((sx,sy),50,50,fill=False,edgecolor='cyan'))
                axes[1,col].imshow(a[sy:sy+50,sx:sx+50],interpolation='nearest')
                for ax in axes[:,col]:ax.axis('off')
            fig.suptitle(old['mode'].upper()+' | Quadratic phase is estimated from observation',color='white')
            fig.tight_layout();fig.savefig(directory/('quadratic_'+old['mode']+'.jpg'),dpi=130);plt.close(fig)
    summary={}
    for mode in ['gaussian','grid','offgrid','clipped','chirp']:
        subset=[r for r in rows if r['mode']==mode]
        summary[mode]=dict(n=len(subset),linear=float(np.mean([r['linear']['psnr'] for r in subset])),
                           quadratic=float(np.mean([r['quadratic']['psnr'] for r in subset])),
                           min_gain=float(min(r['quadratic']['psnr']-r['linear']['psnr'] for r in subset)),
                           seconds=float(np.mean([r['seconds'] for r in subset])))
    (directory/'quadratic_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
