"""Resolution, tiling, identifiability and negative-control diagnostics for v2.

These are supplementary diagnostics, not independent confirmation datasets.
"""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import json
import time
import numpy as np
from benchmark_final import DIRECTORY, CONFIG, digest, matching, write
from restoration import ROOT, Restorer, estimate_sigma
from robust_spectral import estimate_interference_robust
from joint_spectral import estimate_interference_joint
from final_restoration import denoise_tiled
from demo_restoration import read, save
from benchmark_refined import metrics


def main():
    DIRECTORY.mkdir(parents=True,exist_ok=True); rows=[]
    h,w=128,160; yy,xx=np.mgrid[:h,:w]; y,x=yy/h-.5,xx/w-.5
    for spacing in (.5,1.,1.5,2.,3.,4.,6.):
        for sigma in (25/255,50/255):
            for seed in (361,362,363):
                rng=np.random.default_rng(seed); stripe=np.zeros((h,w,3)); truth=[]
                angle=rng.uniform(0,2*np.pi); delta=spacing*np.array([np.cos(angle),np.sin(angle)])
                for ky,kx in ([21.,-24.],np.array([21.,-24.])+delta):
                    qy,qx,qxy=rng.uniform(-3,3),rng.uniform(-3,3),rng.uniform(-1.5,1.5)
                    amplitude=rng.uniform(.08,.20,3); phase=rng.uniform(-np.pi,np.pi,3)
                    stripe+=amplitude*np.cos(2*np.pi*(ky*y+kx*x+qy*y*y+qx*x*x+qxy*y*x)[:,:,None]+phase)
                    truth.append(dict(ky=float(ky),kx=float(kx),qyy=float(qy),qxx=float(qx),qxy=float(qxy)))
                obs=.5+stripe+rng.normal(0,sigma,stripe.shape); row=dict(spacing=spacing,sigma=sigma,seed=seed)
                for name,fn in [('V1',estimate_interference_robust),('Joint',estimate_interference_joint)]:
                    filtered,peaks=fn(obs,**CONFIG)
                    row[name]=dict(matching=matching(truth,peaks),interference_mse=float(np.mean((obs-filtered-stripe)**2)))
                rows.append(row)
    write('spacing_diagnostic.json',dict(complete=True,cases=rows,limitation='Flat-scene controlled diagnostic; 3 seeds x2 levels per spacing'))
    negatives=[]
    noise=np.random.default_rng(88).normal(0,.02,(h,w,3))
    global_pattern=.2*np.cos(2*np.pi*(11.2*y+17.3*x))[:,:,None]*np.ones(3)
    local_pattern=global_pattern.copy(); local_pattern[(yy>=h//2)|(xx>=w//2)]=0
    for name,pattern in [('global_natural_periodic',global_pattern),('local_natural_periodic',local_pattern),('gaussian_only',np.zeros_like(global_pattern))]:
        clean=.5+pattern; obs=clean+noise; filtered,peaks=estimate_interference_joint(obs,**CONFIG)
        folder=DIRECTORY/'negative'/name; folder.mkdir(parents=True,exist_ok=True)
        for label,a in [('reference',clean),('input',obs),('dsp',filtered)]: save(folder/(label+'.png'),a)
        negatives.append(dict(name=name,removed_rms=float(np.sqrt(np.mean((obs-filtered)**2))),
                              psnr_before=metrics(obs,clean)['psnr'],psnr_after=metrics(filtered,clean)['psnr'],
                              detected=len(peaks),artifacts=folder.relative_to(DIRECTORY).as_posix()))
    write('negative_diagnostic.json',dict(complete=True,cases=negatives,
          conclusion='Global natural periodic texture is not identifiable from additive periodic interference from one observation alone. Disable periodic subtraction when appropriate.'))
    # Previously exposed image and previously exposed synthetic miss: regression.
    archived=json.loads((ROOT/'results/refined/confirmation_metrics.json').read_text())
    old=next(r for r in archived if r['image']=='0050.png' and r['mode']=='random_quadratic' and r['seed']==20261005)
    clean=read(ROOT/'kodim05_motorcycle.png'); h,w=clean.shape[:2]
    yy,xx=np.mgrid[:h,:w]; y,x=yy/h-.5,xx/w-.5
    stripe=np.zeros_like(clean)
    for p in old['truth']:
        phase=2*np.pi*(p['ky']*y+p['kx']*x+p['qyy']*y*y+p['qxx']*x*x+p['qxy']*x*y)
        stripe+=(np.array(p['amplitude'])*np.cos(phase[:,:,None]+np.array(p['phase']))).astype('float32')
    obs=clean+stripe+np.random.default_rng(761005).normal(0,50/255,clean.shape).astype('float32')
    model=Restorer(device='cpu',threads=4); outputs={}; details={}; model.denoise(np.full((32,32,3),.5,dtype='float32'),.1)
    for name,fn in [('V1',estimate_interference_robust),('Joint',estimate_interference_joint)]:
        start=time.perf_counter(); filtered,peaks=fn(obs,**CONFIG); dsp=time.perf_counter()-start
        start=time.perf_counter(); outputs[name]=model.denoise(filtered,estimate_sigma(filtered))
        details[name]=dict(metrics=metrics(outputs[name],clean),dsp_seconds=dsp,total_seconds=time.perf_counter()-start+dsp,
                           matching=matching(old['truth'],peaks),peaks=peaks)
    folder=DIRECTORY/'native_resolution'; folder.mkdir(parents=True,exist_ok=True)
    for name,a in {'Reference':clean,'Input':obs,**outputs}.items():save(folder/(name.lower()+'.png'),a)
    np.save(folder/'observation.npy',obs)
    write('resolution_diagnostic.json',dict(complete=True,image='kodim05_motorcycle.png',shape=list(clean.shape),
          seed=761005,sigma_true=50/255,source='exposed image and exposed miss parameters; supplementary regression',
          input_metrics=metrics(obs,clean),outputs=details,artifacts=folder.relative_to(DIRECTORY).as_posix()))
    # Awkward size and interior tile boundaries; context is genuinely cropped.
    sample=np.random.default_rng(345).normal(.5,.1,(401,473,3)).astype('float32')
    start=time.perf_counter(); full=model.denoise(sample,.1); full_seconds=time.perf_counter()-start
    start=time.perf_counter(); tiled=denoise_tiled(model,sample,.1,tile_size=128,halo=192); tile_seconds=time.perf_counter()-start
    maximum=float(np.max(np.abs(full-tiled)))
    if maximum>2e-6:raise ValueError('Tiling changed the result')
    write('tiling_diagnostic.json',dict(complete=True,shape=list(sample.shape),sigma=.1,seed=345,tile_size=128,halo=192,
          max_error=maximum,mean_error=float(np.abs(full-tiled).mean()),full_seconds=full_seconds,tiled_seconds=tile_seconds,
          code_sha256=digest(ROOT/'final_restoration.py'),note='Tiling bounds CNN activation memory, not total DSP memory or runtime; global DSP still runs on full image.'))
    print('Supplementary diagnostics complete',flush=True)


if __name__=='__main__':main()
