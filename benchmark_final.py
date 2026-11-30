"""Frozen v2 confirmation, exposed-case regression and development diagnostics.

The Kodak set is new to this project's DSP tuning and CourseCNN training. Public
DRUNet's original training overlap has NOT been audited. This is a synthetic
engineering benchmark, not the official Kodak/CBSD68 benchmark protocol.
"""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import argparse
import json
import platform
import time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from benchmark_refined import ROOT, CONFIG, digest, resize, metrics, confirmation_cases
from restoration import Restorer, estimate_sigma
from tiny_cnn import CourseRestorer
from joint_spectral import estimate_interference_joint
from robust_spectral import estimate_interference_robust
from demo_restoration import save

DIRECTORY = ROOT/'results/final'
MODES = ('gaussian', 'separated', 'close', 'clipped_close')


def synthesize(clean, seed, index, repeat):
    rng = np.random.default_rng(seed); sigma = (25 if repeat == 0 else 50)/255
    h, w = clean.shape[:2]; yy, xx = np.mgrid[:h, :w]; y, x = yy/h-.5, xx/w-.5
    noise = rng.normal(0, sigma, clean.shape).astype('float32')
    center = rng.uniform(10, 32, 2)*rng.choice([-1, 1], 2)
    angle = rng.uniform(0, 2*np.pi); spacing = rng.uniform(1., 3.5)
    offset = spacing*np.array([np.cos(angle), np.sin(angle)])
    close_centers = [center, center+offset]
    far_centers = [center, center+np.array([8., -9.])]
    if index%3 == 0:
        close_centers.append(center+np.array([-12., 10.])); far_centers.append(center+np.array([-12., 10.]))
    parameters = []
    for _ in close_centers:
        parameters.append(dict(qyy=float(rng.uniform(-3,3)), qxx=float(rng.uniform(-3,3)),
                               qxy=float(rng.uniform(-1.5,1.5)), amplitude=rng.uniform(.08,.20,3).tolist(),
                               phase=rng.uniform(-np.pi,np.pi,3).tolist()))
    def interference(centers):
        stripe = np.zeros_like(clean); truth = []
        for center, p in zip(centers, parameters):
            ky, kx = center
            phase = 2*np.pi*(ky*y+kx*x+p['qyy']*y*y+p['qxx']*x*x+p['qxy']*x*y)
            stripe += (np.asarray(p['amplitude'])*np.cos(phase[:,:,None]+np.asarray(p['phase']))).astype('float32')
            truth.append(dict(ky=float(ky), kx=float(kx), **p))
        return stripe, truth
    near, near_truth = interference(close_centers); far, far_truth = interference(far_centers)
    for mode in MODES:
        stripe, truth = (near, near_truth) if 'close' in mode else (far, far_truth)
        observation = clean+noise+(stripe if mode != 'gaussian' else 0)
        clipped = float(np.mean((observation<0)|(observation>1)))
        if mode == 'clipped_close': observation = np.rint(observation.clip(0,1)*255)/255
        yield mode, observation, dict(sigma_true=sigma, truth=truth if mode!='gaussian' else [],
                                     spacing=spacing if 'close' in mode else None,
                                     clipped_fraction=clipped if mode=='clipped_close' else 0.)


def matching(truth, peaks):
    if not truth or not peaks: return dict(expected=len(truth), detected=len(peaks), matched=0, errors=[])
    t = np.array([[p['ky'],p['kx']] for p in truth]); p = np.array([[p['ky'],p['kx']] for p in peaks])
    cost = np.minimum(np.linalg.norm(t[:,None]-p[None],axis=2),np.linalg.norm(t[:,None]+p[None],axis=2))
    ti, pi = linear_sum_assignment(cost); errors = []
    for i,j in zip(ti,pi):
        if cost[i,j] > .5: continue
        sign = 1 if np.linalg.norm(t[i]-p[j])<=np.linalg.norm(t[i]+p[j]) else -1
        curvature = np.array([peaks[j][key]*sign-truth[i][key] for key in ('qyy','qxx','qxy')])
        errors.append(dict(truth_index=int(i), peak_index=int(j), frequency_cycles=float(cost[i,j]),
                           curvature_mae=float(np.abs(curvature).mean())))
    return dict(expected=len(truth), detected=len(peaks), matched=len(errors), errors=errors)


def bootstrap(rows, name, baseline):
    gains = np.array([r['metrics'][name]['psnr']-r['metrics'][baseline]['psnr'] for r in rows])
    image_gains = np.array([np.mean([g for g,r in zip(gains,rows) if r['image']==image])
                            for image in sorted(set(r['image'] for r in rows))])
    samples = np.random.default_rng(7106).choice(image_gains, (5000,len(image_gains)))
    return dict(mean=float(gains.mean()), image_bootstrap95=np.percentile(samples.mean(axis=1),[2.5,97.5]).tolist(),
                min=float(gains.min()), max=float(gains.max()), wins_over_point1=int((gains>.1).sum()),
                losses_below_minus_point1=int((gains<-.1).sum()))


def summarize(rows, stage):
    result = dict(complete=True, stage=stage, observations=len(rows), groups=[])
    for mode in sorted(set(r['mode'] for r in rows)):
        subset=[r for r in rows if r['mode']==mode]
        entry = dict(mode=mode, n=len(subset), images=len(set(r['image'] for r in subset)),
                     metrics={name:{key:float(np.mean([r['metrics'][name][key] for r in subset])) for key in ('psnr','ssim')}
                              for name in subset[0]['metrics']},
                     seconds={key:float(np.mean([r['seconds'][key] for r in subset])) for key in subset[0]['seconds']},
                     gains={f'{name}_vs_{base}':bootstrap(subset,name,base)
                            for name,base in [('Joint_DRUNet','V1_DRUNet'),('Joint_DRUNet','CNN_only'),
                                              ('Joint_CourseCNN','CourseCNN_only'),('Joint_DRUNet','Joint_CourseCNN')]})
        entry['detection']={name:{key:sum(r['matching'][name][key] for r in subset) for key in ('expected','detected','matched')}
                            for name in ('V1','Joint')}
        result['groups'].append(entry)
    return result


def write(name, obj):
    (DIRECTORY/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def evaluate(row, clean, observation, drunet, course, archived=None, bm3d_backend=None):
    outputs={}; seconds={}; peaks={}
    for name, estimator in [('V1',estimate_interference_robust),('Joint',estimate_interference_joint)]:
        start=time.perf_counter(); filtered, detected=estimator(observation,**CONFIG)
        seconds[name+'_DSP']=time.perf_counter()-start; peaks[name]=detected
        level=estimate_sigma(filtered)
        start=time.perf_counter(); outputs[name+'_DRUNet']=drunet.denoise(filtered,level)
        seconds[name+'_DRUNet']=time.perf_counter()-start+seconds[name+'_DSP']
        if name=='Joint':
            outputs['DSP']=filtered
            start=time.perf_counter(); outputs['Joint_CourseCNN']=course.denoise(filtered,level)
            seconds['Joint_CourseCNN']=time.perf_counter()-start+seconds[name+'_DSP']
            row['sigma_estimate']=level
            if bm3d_backend is not None:
                start=time.perf_counter(); bmout=bm3d_backend(filtered,sigma_psd=level,profile='np')
                row['traditional']=dict(metrics=metrics(bmout,clean), seconds=time.perf_counter()-start+seconds[name+'_DSP'])
                outputs['Joint_BM3D']=bmout
    start=time.perf_counter(); outputs['CNN_only']=drunet.denoise(observation,estimate_sigma(observation))
    seconds['CNN_only']=time.perf_counter()-start
    start=time.perf_counter(); outputs['CourseCNN_only']=course.denoise(observation,estimate_sigma(observation))
    seconds['CourseCNN_only']=time.perf_counter()-start
    row.update(metrics={name:metrics(a,clean) for name,a in {'Input':observation,**outputs}.items() if name!='Joint_BM3D'},
               seconds=seconds, peaks=peaks, matching={name:matching(row['truth'],p) for name,p in peaks.items()})
    if archived is not None:
        for name,old in [('Input','Input'),('V1_DRUNet','Refined')]:
            if abs(row['metrics'][name]['psnr']-archived['metrics'][old]['psnr'])>1e-4:
                raise ValueError('Regression input or frozen v1 differs from archived result')
    case=f"{Path(row['image']).stem}_{row['seed']}_{row['mode']}"
    folder=DIRECTORY/'cases'/case; folder.mkdir(parents=True,exist_ok=True)
    for name,a in {'Reference':clean,'Input':observation,**outputs}.items(): save(folder/(name.lower()+'.png'),a)
    np.save(folder/'observation.npy',observation)
    row['artifacts']=folder.relative_to(DIRECTORY).as_posix()
    return row


def development():
    rows=[]
    paths=sorted((ROOT/'data/test_clean').glob('*.png'))[:8]
    for i,path in enumerate(paths):
        clean=resize(path)
        for repeat in range(2):
            seed=96000+i*100+repeat
            for mode,obs,truth in synthesize(clean,seed,i,repeat):
                if mode=='clipped_close': continue
                row=dict(image=path.name,seed=seed,mode=mode,**truth)
                for name,fn in [('V1',estimate_interference_robust),('Joint',estimate_interference_joint)]:
                    filtered,peaks=fn(obs,**CONFIG)
                    row[name]=dict(metrics=metrics(filtered,clean),matching=matching(truth['truth'],peaks))
                rows.append(row)
    write('development.json',dict(complete=True,cases=rows))
    for mode in ('gaussian','separated','close'):
        subset=[r for r in rows if r['mode']==mode]
        print(mode,{name:dict(matched=sum(r[name]['matching']['matched'] for r in subset),
                              detected=sum(r[name]['matching']['detected'] for r in subset),
                              expected=sum(r[name]['matching']['expected'] for r in subset)) for name in ('V1','Joint')},flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--stage',choices=['development','regression','confirmation'],required=True)
    args=parser.parse_args(); DIRECTORY.mkdir(parents=True,exist_ok=True)
    if args.stage=='development': development(); return
    paths=sorted((ROOT/'data/final_kodak').glob('*.png'))
    if len(paths)!=19: raise ValueError('Need all 19 new Kodak images')
    files=['joint_spectral.py','final_restoration.py','tiny_cnn.py','restoration.py','robust_spectral.py','benchmark_final.py','benchmark_refined.py']
    manifest=dict(protocol='19 images x 2 noise levels x 4 conditions =152; longest side256; all methods use the same observation',
                  config=CONFIG, modes=list(MODES), sigma=[25/255,50/255], close_spacing_cycles=[1.,3.5],
                  curvature_bounds=[[-3,3],[-3,3],[-1.5,1.5]], seeds=[20261006+100*i+r for i in range(19) for r in range(2)],
                  images=[dict(image=p.name,sha256=digest(p)) for p in paths],
                  code_sha256={name:digest(ROOT/name) for name in files},
                  weights_sha256={name:digest(ROOT/'results/checkpoints'/name) for name in ('drunet_color.pth','course_cnn.pth')},
                  environment=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,device='cpu',threads=4),
                  limitation='New to project DSP tuning and course training; public DRUNet overlap unaudited; synthetic, resized evaluation')
    if args.stage=='confirmation':
        target=DIRECTORY/'frozen_protocol.json'
        if target.exists() and json.loads(target.read_text(encoding='utf-8'))!=manifest:
            raise ValueError('Frozen protocol changed. Do not retune on exposed confirmation data.')
        write('frozen_protocol.json',manifest)
    drunet=Restorer(device='cpu',threads=4); course=CourseRestorer(threads=4)
    dummy=np.full((32,32,3),.5,dtype='float32'); drunet.denoise(dummy,.1); course.denoise(dummy,.1)
    if args.stage=='regression':
        old=json.loads((ROOT/'results/refined/confirmation_metrics.json').read_text())
        lookup={(r['image'],r['seed'],r['mode']):r for r in old}
        oldpaths=sorted((ROOT/'data/test_clean').glob('*.png'))[50:68]
        cases=((row,clean,obs,lookup[(row['image'],row['seed'],row['mode'])]) for row,clean,obs in confirmation_cases(oldpaths)
               if row['mode']=='random_quadratic' and len(lookup[(row['image'],row['seed'],row['mode'])]['peaks']['Refined'])<len(row['truth']))
    else:
        def new_cases():
            for i,path in enumerate(paths):
                clean=resize(path)
                for repeat in range(2):
                    seed=20261006+100*i+repeat
                    for mode,obs,truth in synthesize(clean,seed,i,repeat):
                        yield dict(image=path.name,seed=seed,repeat=repeat,mode=mode,sha256=digest(path),**truth),clean,obs,None
        cases=new_cases()
    from bm3d import bm3d_rgb, BM3DProfile
    class FourThreads(BM3DProfile): num_threads=4
    def traditional(a,sigma_psd,profile): return bm3d_rgb(a,sigma_psd=sigma_psd,profile=FourThreads())
    rows=[]
    for row,clean,obs,old in cases:
        use_bm=args.stage=='confirmation' and row['repeat']==1 and row['mode'] in ('close','clipped_close')
        rows.append(evaluate(row,clean,obs,drunet,course,old,traditional if use_bm else None))
        write(args.stage+'_metrics.json',rows)
        print(len(rows),row['image'],row['mode'],row['seed'],{k:round(v['psnr'],2) for k,v in row['metrics'].items()},
              row['matching']['Joint']['matched'],'/',len(row['truth']),flush=True)
    expected=3 if args.stage=='regression' else 152
    if len(rows)!=expected: raise ValueError(f'Incomplete run {len(rows)}/{expected}')
    summary=summarize(rows,args.stage)
    # Traditional comparator has exactly the same joint DSP output and sigma.
    traditional_rows=[r for r in rows if 'traditional' in r]
    if traditional_rows:
        summary['traditional']=dict(n=len(traditional_rows),groups=[])
        for mode in ('close','clipped_close'):
            subset=[r for r in traditional_rows if r['mode']==mode]
            summary['traditional']['groups'].append(dict(mode=mode,n=len(subset),
                bm3d_psnr=float(np.mean([r['traditional']['metrics']['psnr'] for r in subset])),
                drunet_psnr=float(np.mean([r['metrics']['Joint_DRUNet']['psnr'] for r in subset])),
                bm3d_seconds=float(np.mean([r['traditional']['seconds'] for r in subset])),
                drunet_seconds=float(np.mean([r['seconds']['Joint_DRUNet'] for r in subset]))))
    write(args.stage+'_summary.json',summary); print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
