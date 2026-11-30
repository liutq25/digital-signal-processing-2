"""Frozen clipping refinement: exposed-case regression and new-noise checks.

All 19 scene identities were exposed during v2. Verification holds out new
noise seeds only; neither stage is a new-image confirmation or an official
benchmark. All parameters are frozen before either evaluation stage.
"""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import argparse
import json
import platform
import time
import numpy as np
import torch
from benchmark_final import synthesize,matching,bootstrap
from benchmark_refined import resize,metrics,digest
from restoration import ROOT,Restorer,estimate_sigma
from tiny_cnn import CourseRestorer
from joint_spectral import estimate_interference_joint
from censored_restoration import refine_censored,estimate_middle_sigma
from final_restoration import denoise_tiled
from optimized_tiling import denoise_tiled_optimized
from demo_restoration import save

OUT=ROOT/'results/extreme'
METHODS=('V2_DRUNet','Sigma_only','Censored_old_sigma','Optimized_DRUNet','V2_CourseCNN','Optimized_CourseCNN')


def write(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def freeze():
    paths=sorted((ROOT/'data/final_kodak').glob('*.png'))
    source=['censored_restoration.py','optimized_tiling.py','demo_optimized.py','benchmark_extreme.py',
            'joint_spectral.py','final_restoration.py','tiny_cnn.py','restoration.py','robust_spectral.py','benchmark_final.py','benchmark_refined.py']
    protocol=dict(version=3,description='No new images: 38 exposed clipped observations plus 76 new-noise observations on the same19 scenes',
                  iterations=4,middle_margin=.25,min_middle_samples=128,noise_estimation='fixed after predicted-middle Haar MAD; not updated recursively',
                  dsp='unchanged frozen v2 conditional joint',clipping='clip to0..1 and round to8bit; endpoint censoring ignores half-bin width',
                  verification_seeds=[20261014+100*i+r for i in range(19) for r in (0,1)],
                  verification_modes=['clipped_close','clipped_gaussian'],sigma=[25/255,50/255],longest_side=256,
                  image_hashes={p.name:digest(p) for p in paths},code_sha256={p:digest(ROOT/p) for p in source},
                  weights_sha256={p:digest(ROOT/'results/checkpoints'/p) for p in ['drunet_color.pth','course_cnn.pth']},
                  environment=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,threads=4,device='cpu'),
                  development='Only course images0000..0007, seeds96000+100*i+repeat; margin alternatives and iterations explored there',
                  limitation='Scenes exposed. New-noise checks are not independent new-image validation. Public DRUNet training overlap unaudited.')
    target=OUT/'frozen_protocol.json'
    if target.exists() and json.loads(target.read_text(encoding='utf-8'))!=protocol:
        raise ValueError('Frozen v3 protocol differs. Preserve it; do not silently retune.')
    write('frozen_protocol.json',protocol)
    return paths


def evaluate(row,clean,obs,drunet,course,archived=None,ablation=True):
    start=time.perf_counter(); filtered,peaks=estimate_interference_joint(obs); dsp=time.perf_counter()-start
    outputs={}; timings={}; infos={}; sigma=estimate_sigma(filtered)
    start=time.perf_counter(); outputs['V2_DRUNet']=drunet.denoise(filtered,sigma); timings['V2_DRUNet']=time.perf_counter()-start+dsp
    level,noise_info=estimate_middle_sigma(obs,filtered,outputs['V2_DRUNet'])
    if ablation:
        start=time.perf_counter(); outputs['Sigma_only']=drunet.denoise(filtered,level); timings['Sigma_only']=time.perf_counter()-start+dsp
        start=time.perf_counter(); outputs['Censored_old_sigma'],infos['Censored_old_sigma']=refine_censored(obs,filtered,peaks,drunet.denoise,4,sigma)
        timings['Censored_old_sigma']=time.perf_counter()-start+dsp
    for label,backend in [('Optimized_DRUNet',drunet),('Optimized_CourseCNN',course)]:
        start=time.perf_counter(); outputs[label],infos[label]=refine_censored(obs,filtered,peaks,backend.denoise,4)
        timings[label]=time.perf_counter()-start+dsp
    start=time.perf_counter(); outputs['V2_CourseCNN']=course.denoise(filtered,sigma); timings['V2_CourseCNN']=time.perf_counter()-start+dsp
    measured={label:metrics(a,clean) for label,a in {'Input':obs,**outputs}.items()}
    if archived is not None:
        for new,old in [('V2_DRUNet','Joint_DRUNet'),('V2_CourseCNN','Joint_CourseCNN')]:
            if abs(measured[new]['psnr']-archived['metrics'][old]['psnr'])>1e-4:
                raise ValueError('Frozen v2 reproduction differs')
    case=f"{row['stage']}_{row['image'].split('.')[0]}_{row['seed']}_{row['mode']}"
    folder=OUT/'cases'/case; folder.mkdir(parents=True,exist_ok=True)
    for label,a in {'Reference':clean,'Input':obs,**outputs}.items():save(folder/(label.lower()+'.png'),a)
    np.save(folder/'observation.npy',obs)
    np.save(folder/'optimized_drunet.npy',outputs['Optimized_DRUNet'])
    np.save(folder/'optimized_coursecnn.npy',outputs['Optimized_CourseCNN'])
    row.update(metrics=measured,seconds=timings,dsp_seconds=dsp,peaks=peaks,matching=matching(row['truth'],peaks),
               sigma_estimate=sigma,middle_sigma=level,middle_info=noise_info,refinement=infos,artifacts=folder.relative_to(OUT).as_posix())
    return row


def summary(rows):
    groups=[]
    for mode in sorted(set(r['mode'] for r in rows)):
        subset=[r for r in rows if r['mode']==mode]
        groups.append(dict(mode=mode,n=len(subset),images=len(set(r['image'] for r in subset)),
                           metrics={name:{k:float(np.mean([r['metrics'][name][k] for r in subset])) for k in ('psnr','ssim')}
                                    for name in subset[0]['metrics']},
                           seconds={name:float(np.mean([r['seconds'][name] for r in subset])) for name in subset[0]['seconds']},
                           gains={f'{a}_vs_{b}':bootstrap(subset,a,b) for a,b in [('Optimized_DRUNet','V2_DRUNet'),('Optimized_CourseCNN','V2_CourseCNN')]},
                           detection={k:sum(r['matching'][k] for r in subset) for k in ('expected','detected','matched')},
                           noise_mae={name:float(np.mean([abs(r[name]-r['sigma_true']) for r in subset])) for name in ['sigma_estimate','middle_sigma']}))
    return dict(complete=True,n=len(rows),groups=groups,scope='Exposed scene identities; regression or new-noise verification, not new-image confirmation')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--stage',choices=['regression','verification','tiling'],required=True)
    args=p.parse_args(); OUT.mkdir(exist_ok=True); paths=freeze()
    drunet=Restorer(device='cpu',threads=4); course=CourseRestorer(threads=4)
    warm=np.full((32,32,3),.5,dtype='float32'); drunet.denoise(warm,.1); course.denoise(warm,.1)
    if args.stage=='tiling':
        rows=[]
        for h,w,seed in [(401,473,345),(512,768,7621)]:
            sample=np.random.default_rng(seed).normal(.5,.1,(h,w,3)).astype('float32')
            start=time.perf_counter(); full=drunet.denoise(sample,.1); full_time=time.perf_counter()-start
            start=time.perf_counter(); old=denoise_tiled(drunet,sample,.1,128,192); old_time=time.perf_counter()-start
            start=time.perf_counter(); new,info=denoise_tiled_optimized(drunet,sample,.1,128,192,True); new_time=time.perf_counter()-start
            error=float(np.abs(full-new).max())
            if error>2e-6 or np.abs(full-old).max()>2e-6: raise ValueError('Tiling changed CNN output')
            row=dict(shape=[h,w,3],seed=seed,tile_size=128,halo=192,full_seconds=full_time,v2_tiled_seconds=old_time,
                     optimized_tiled_seconds=new_time,speedup=old_time/new_time,max_error=error,
                     v2_cnn_calls=int(np.ceil(h/128)*np.ceil(w/128)),optimized_info=info)
            rows.append(row); print(row,flush=True)
        write('tiling.json',dict(complete=True,cases=rows,scope='Two CPU single-run diagnostics after warm-up; not a hardware-independent speed claim'))
        return
    if args.stage=='regression':
        archived=json.loads((ROOT/'results/final/confirmation_metrics.json').read_text(encoding='utf-8'))
        cases=[]
        for old in archived:
            if old['mode']!='clipped_close':continue
            clean=resize(ROOT/'data/final_kodak'/old['image']); obs=np.load(ROOT/'results/final'/old['artifacts']/'observation.npy')
            row={k:old[k] for k in ['image','seed','repeat','mode','truth','sigma_true','clipped_fraction']}; row['stage']='regression'
            cases.append((row,clean,obs,old))
    else:
        cases=[]
        for i,path in enumerate(paths):
            clean=resize(path)
            for repeat in (0,1):
                seed=20261014+100*i+repeat
                all_cases=list(synthesize(clean,seed,i,repeat))
                for mode,obs,truth in [all_cases[0],all_cases[-1]]:
                    if mode=='gaussian':
                        fraction=float(np.mean((obs<0)|(obs>1))); obs=np.rint(obs.clip(0,1)*255)/255
                        mode='clipped_gaussian'; truth.update(clipped_fraction=fraction)
                    cases.append((dict(stage='verification',image=path.name,seed=seed,repeat=repeat,mode=mode,**truth),clean,obs,None))
    rows=[]
    for row,clean,obs,old in cases:
        rows.append(evaluate(row,clean,obs,drunet,course,old,ablation=args.stage=='regression'))
        write(args.stage+'_metrics.json',rows)
        print(len(rows),row['image'],row['seed'],row['mode'],{k:round(v['psnr'],2) for k,v in row['metrics'].items()},flush=True)
    if len(rows)!=(38 if args.stage=='regression' else 76):raise ValueError('Incomplete run')
    s=summary(rows);write(args.stage+'_summary.json',s);print(json.dumps(s,indent=2),flush=True)


if __name__=='__main__':main()
