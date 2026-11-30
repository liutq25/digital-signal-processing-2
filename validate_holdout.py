"""Fixed, untuned engineering holdout; does not certify DRUNet training independence."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import hashlib
import json
import time
import cv2
import numpy as np
from restoration import ROOT,Restorer,estimate_sigma
from spectral_estimation import estimate_interference
from demo_restoration import read
from utils.metrics import calculate_psnr,calculate_ssim


def main():
    paths=sorted((ROOT/'data/test_clean').glob('*.png'))[40:50]
    if len(paths)!=10:raise ValueError('Expected ten held-out images at indices 40..49')
    directory=ROOT/'results/advanced'; directory.mkdir(parents=True,exist_ok=True)
    model=Restorer();rows=[]
    for index,path in enumerate(paths):
        c=read(path);scale=min(1,256/max(c.shape[:2]))
        if scale<1:c=cv2.resize(c,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        h,w=c.shape[:2]; yy,xx=np.mgrid[:h,:w]; yy,xx=yy/h-.5,xx/w-.5
        rng=np.random.default_rng(20260915+index); sigma=float(rng.uniform(.05,.20))
        noise=rng.normal(0,sigma,c.shape).astype('float32');stripe=np.zeros_like(c);parameters=[]
        for j in range(1+index%3):
            ky,kx=rng.uniform(10,35,2)*rng.choice([-1,1],2)
            qyy,qxx=rng.uniform(-3,3,2);qxy=float(rng.uniform(-1.5,1.5))
            phase=rng.uniform(-np.pi,np.pi,3); amplitude=rng.uniform(.08,.20,3)
            angle=2*np.pi*(ky*yy+kx*xx+qyy*yy**2+qxx*xx**2+qxy*xx*yy)
            stripe+=(amplitude*np.cos(angle[:,:,None]+phase)).astype('float32')
            parameters.append(dict(ky=ky,kx=kx,qyy=qyy,qxx=qxx,qxy=qxy,amplitude=amplitude.tolist(),phase=phase.tolist()))
        for mode in ['gaussian','random_quadratic']:
            y=c+noise+(stripe if mode!='gaussian' else 0)
            metrics={'Input':dict(psnr=calculate_psnr(y.clip(0,1),c),ssim=calculate_ssim(y.clip(0,1),c))};peaks={};times={}
            for name,order in [('CNN',0),('Linear',1),('Quadratic',2)]:
                start=time.perf_counter();filtered,detected=(y,[]) if order==0 else estimate_interference(y,phase_order=order)
                out=model.denoise(filtered,estimate_sigma(filtered));times[name]=time.perf_counter()-start
                metrics[name]=dict(psnr=calculate_psnr(out,c),ssim=calculate_ssim(out,c));peaks[name]=detected
            rows.append(dict(image=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),seed=20260915+index,
                             mode=mode,sigma=sigma,truth=parameters if mode!='gaussian' else [],metrics=metrics,peaks=peaks,seconds=times))
            (directory/'holdout_metrics.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
            print(path.name,mode,{k:round(v['psnr'],2) for k,v in metrics.items()},flush=True)
    summary={}
    for mode in ['gaussian','random_quadratic']:
        rs=[r for r in rows if r['mode']==mode]
        summary[mode]={n:float(np.mean([r['metrics'][n]['psnr'] for r in rs])) for n in rows[0]['metrics']}
        summary[mode]['n']=len(rs)
        summary[mode]['quadratic_peaks']=[len(r['peaks']['Quadratic']) for r in rs]
    (directory/'holdout_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
