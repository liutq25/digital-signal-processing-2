"""Compare development-only noise estimators for censored measurements."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import json
import numpy as np
from benchmark_final import synthesize
from benchmark_refined import resize, metrics
from restoration import ROOT, Restorer, estimate_sigma
from joint_spectral import estimate_interference_joint
from refinement_diagnostic import refine


def middle_sigma(observation, filtered, prediction, margin=.25, residual=False):
    mean=prediction+observation-filtered
    h,w=mean.shape[:2]; h-=h%2; w-=w%2
    masks=[((mean[dy:h:2,dx:w:2]>margin)&(mean[dy:h:2,dx:w:2]<1-margin)) for dy,dx in [(0,0),(0,1),(1,0),(1,1)]]
    mask=np.logical_and.reduce(masks)
    array=filtered-prediction if residual else filtered
    wave=(array[:h:2,:w:2]-array[:h:2,1:w:2]-array[1:h:2,:w:2]+array[1:h:2,1:w:2])/2
    vals=wave[mask]; level=float(np.median(np.abs(vals-np.median(vals)))/.67448975) if len(vals)>=128 else estimate_sigma(filtered)
    return level,int(len(vals))


def main():
    backend=Restorer(device='cpu',threads=4); rows=[]
    for i,path in enumerate(sorted((ROOT/'data/test_clean').glob('*.png'))[:8]):
        clean=resize(path)
        for repeat in (0,1):
            _,obs,truth=list(synthesize(clean,96000+100*i+repeat,i,repeat))[-1]
            filtered,peaks=estimate_interference_joint(obs); level=estimate_sigma(filtered)
            prediction=backend.denoise(filtered,level)
            sigmas={str(m):middle_sigma(obs,filtered,prediction,m) for m in (.2,.25,.3)}
            residual=middle_sigma(obs,filtered,prediction,.25,True)
            chosen=sigmas['0.25'][0]
            outputs,levels=refine(obs,filtered,peaks,backend,sigma_override=chosen)
            row=dict(image=path.name,repeat=repeat,true_sigma=truth['sigma_true'],mad=level,middle=sigmas,residual_middle=residual,
                     psnr=[metrics(a,clean)['psnr'] for a in outputs],sigma=levels)
            rows.append(row); print(row,flush=True)
    out_dir = ROOT/'results/extreme'
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir/'clipped_noise_development.json').write_text(json.dumps(dict(complete=True,cases=rows),indent=2),encoding='utf-8')
    print('mean',np.array([r['psnr'] for r in rows]).mean(axis=0),flush=True)


if __name__=='__main__': main()
