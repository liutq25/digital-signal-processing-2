"""Development-only prototypes; never overwrite the frozen v2 experiment."""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import json
from pathlib import Path
import numpy as np
from scipy.special import log_ndtr
from benchmark_final import synthesize
from benchmark_refined import resize, metrics
from restoration import ROOT, Restorer, estimate_sigma
from joint_spectral import estimate_interference_joint, _basis


def censored_moments(observation, mean, sigma):
    """Moments of latent Gaussian measurements conditional on endpoint clipping.

    At zero, latent <= 0; at one, latent >= 1. Interior quantization is
    approximated by its bin midpoint. Stable log-CDF avoids overflow in tails.
    """
    variance = np.full_like(mean, sigma*sigma, dtype=np.float64)
    latent = np.array(observation, dtype=np.float64, copy=True)
    if sigma <= 1e-8:
        variance[...] = 0.
        return latent, variance
    for mask, sign, bound in [(observation<=0, -1, 0.), (observation>=1, 1, 1.)]:
        if not np.any(mask):
            continue
        a = sign*(mean[mask]-bound)/sigma
        mills = np.exp(-.5*a*a-.5*np.log(2*np.pi)-log_ndtr(a))
        val = mean[mask]+sign*sigma*mills
        latent[mask] = np.minimum(bound, val) if sign < 0 else np.maximum(bound, val)
        variance[mask] = np.clip(sigma*sigma*(1-a*mills-mills*mills), 0., sigma*sigma)
    variance[(observation>0)&(observation<1)] = 0.
    return latent, variance


def refine(observation, filtered, peaks, backend, iterations=4, update_sigma=False, sigma_override=None):
    h,w = observation.shape[:2]; y,x=np.mgrid[:h,:w]; y,x=y.ravel()/h-.5,x.ravel()/w-.5
    features=np.column_stack([y,x,y*y,x*x,x*y]); plane=np.column_stack([np.ones(h*w),x,y])
    params=np.array([[p[k] for k in ('ky','kx','qyy','qxx','qxy')] for p in peaks]).reshape(-1,5)
    basis=_basis(features,plane,params); periodic=basis[:,3:]
    weights=(np.hanning(h)[:,None]*np.hanning(w)[None,:]).ravel()
    gram=basis.T@(weights[:,None]*basis)+1e-10*np.eye(basis.shape[1])
    obs=observation.reshape(-1,3).astype('float64')
    coeff=np.linalg.solve(gram,basis.T@(weights[:,None]*(obs-filtered.reshape(-1,3))))[3:]
    stripe=periodic@coeff
    sigma=estimate_sigma(filtered) if sigma_override is None else sigma_override
    initial_sigma=sigma
    clean=backend.denoise(filtered,sigma); outputs=[clean]; levels=[sigma]
    for _ in range(iterations):
        mean=clean.reshape(-1,3)+stripe
        latent,var=censored_moments(obs,mean,sigma)
        coeff=np.linalg.solve(gram,basis.T@(weights[:,None]*(latent-clean.reshape(-1,3))))[3:]
        stripe=periodic@coeff
        if update_sigma:
            estimated=np.sqrt(np.mean((latent-clean.reshape(-1,3)-stripe)**2+var))
            sigma=float(np.clip(.5*initial_sigma+.5*estimated,.005,.4))
        clean=backend.denoise((latent-stripe).reshape(h,w,3).astype('float32'),sigma)
        outputs.append(clean); levels.append(sigma)
    return outputs, levels


def main():
    backend=Restorer(device='cpu',threads=4); backend.denoise(np.full((32,32,3),.5,dtype='float32'),.1)
    rows=[]
    for i,path in enumerate(sorted((ROOT/'data/test_clean').glob('*.png'))[:8]):
        clean=resize(path)
        for repeat in (0,1):
            mode,obs,truth=list(synthesize(clean,96000+100*i+repeat,i,repeat))[-1]
            filtered,peaks=estimate_interference_joint(obs)
            row=dict(image=path.name,seed=96000+100*i+repeat,sigma_true=truth['sigma_true'],peaks=len(peaks))
            for name,update in [('fixed',False),('sigma_em',True)]:
                outputs,levels=refine(obs,filtered,peaks,backend,update_sigma=update)
                row[name]=dict(psnr=[metrics(a,clean)['psnr'] for a in outputs],sigma=levels)
            rows.append(row)
            print(row,flush=True)
    folder=ROOT/'results/extreme'; folder.mkdir(parents=True, exist_ok=True)
    (folder/'clipping_development.json').write_text(json.dumps(dict(complete=True,role='development: exposed course images 0000..0007; no holdout claim',cases=rows),indent=2),encoding='utf-8')
    for name in ('fixed','sigma_em'):
        print(name,'mean PSNR by iteration',np.array([r[name]['psnr'] for r in rows]).mean(axis=0),flush=True)


if __name__=='__main__': main()
