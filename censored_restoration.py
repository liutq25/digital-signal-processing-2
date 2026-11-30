"""Clipping-aware DSP/CNN refinement and memory-bounded adaptive tiling.

This is an engineering adaptation of censored Gaussian conditional moments,
not a reproduction of Foi's variance-stabilizing method and not exact EM:
the CNN replaces the clean-image M step. The frozen v2 files are unchanged.
"""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import numpy as np
from scipy.special import log_ndtr
from restoration import Restorer, estimate_sigma
from tiny_cnn import CourseRestorer
from joint_spectral import estimate_interference_joint, _basis
from optimized_tiling import denoise_tiled_optimized


def censored_moments(observation, mean, sigma):
    """E[z|clip(z)] and Var[z|clip(z)] for z~N(mean,sigma^2).

    Endpoint bins are treated as censoring at 0/1; interior bins use their
    midpoint. This neglects half an 8-bit bin (1/510); it is not exact
    quantization-aware inference. Inverse Mills ratios use stable log-CDFs.
    """
    obs=np.asarray(observation,dtype='float64'); mean=np.asarray(mean,dtype='float64')
    if obs.shape!=mean.shape or not np.isfinite(obs).all() or not np.isfinite(mean).all():
        raise ValueError('Observation and mean must have equal finite shapes')
    if np.any(obs<0) or np.any(obs>1) or not np.isfinite(sigma) or not 0<=sigma<=1:
        raise ValueError('Clipped observations and sigma must be in [0,1]')
    latent=obs.copy(); variance=np.zeros_like(mean)
    if sigma==0: return latent,variance
    for mask,sign,bound in [(obs<=0,-1,0.),(obs>=1,1,1.)]:
        a=sign*(mean[mask]-bound)/sigma
        mills=np.exp(-.5*a*a-.5*np.log(2*np.pi)-log_ndtr(a))
        latent[mask]=mean[mask]+sign*sigma*mills
        variance[mask]=sigma*sigma*np.clip(1-a*mills-mills*mills,0,1)
        # Protect the censoring inequality from roundoff in remote tails.
        latent[mask]=np.minimum(latent[mask],0) if sign<0 else np.maximum(latent[mask],1)
    return latent,variance


def estimate_middle_sigma(observation, filtered, prediction, margin=.25, min_samples=128):
    """MAD on Haar cells whose predicted measurement mean is away from limits.

    Select by predicted mean, not by whether the actual noisy pixel happened
    to survive clipping. Residuals are NOT used for MAD because the CNN can
    absorb noise and underestimate its variance. This remains a heuristic;
    highly textured/fully saturated scenes can bias it or trigger fallback.
    """
    mean=prediction+observation-filtered
    h,w=mean.shape[:2]; h-=h%2; w-=w%2
    masks=[(mean[dy:h:2,dx:w:2]>margin)&(mean[dy:h:2,dx:w:2]<1-margin)
           for dy,dx in [(0,0),(0,1),(1,0),(1,1)]]
    mask=np.logical_and.reduce(masks)
    wave=(filtered[:h:2,:w:2]-filtered[:h:2,1:w:2]-filtered[1:h:2,:w:2]+filtered[1:h:2,1:w:2])/2
    values=wave[mask]; fallback=len(values)<min_samples
    sigma=estimate_sigma(filtered) if fallback else float(np.median(np.abs(values-np.median(values)))/.67448975)
    return float(np.clip(sigma,0,1)),dict(method='global_Haar_MAD_fallback' if fallback else 'predicted_middle_Haar_MAD',
                                        samples=int(len(values)),margin=float(margin))


def refine_censored(observation, filtered, peaks, denoise, iterations=4, sigma=None):
    """Fixed-phase alternating latent-moment, amplitude, and CNN updates.

    Only the noisy observation, v2 DSP estimate and CNN are inputs. No clean
    image, true noise level, true interference parameters or per-case PSNR
    selection is available. With iterations=0 return the original pipeline.
    """
    obs=np.asarray(observation,dtype='float32'); filtered=np.asarray(filtered,dtype='float32')
    if obs.ndim!=3 or obs.shape[2]!=3 or min(obs.shape[:2])<16 or filtered.shape!=obs.shape or not np.isfinite(obs).all() or not np.isfinite(filtered).all():
        raise ValueError('Expected equal finite RGB HWC arrays with dimensions >=16')
    if np.any(obs<0) or np.any(obs>1): raise ValueError('Censored mode requires observation in [0,1]')
    if not isinstance(iterations,int) or isinstance(iterations,bool) or not 0<=iterations<=12:
        raise ValueError('iterations must be an integer in [0,12]')
    if sigma is not None and (not np.isfinite(sigma) or not 0<=sigma<=1):
        raise ValueError('sigma must be in [0,1]')
    level=estimate_sigma(filtered) if sigma is None else float(sigma)
    prediction=denoise(filtered,level)
    info=dict(initial_sigma=level,sigma=level,iterations=iterations,noise_estimator=dict(method='manual' if sigma is not None else 'global_Haar_MAD'),
              endpoint_fraction=float(np.mean((obs==0)|(obs==1))),history=[])
    if not iterations or level<=1e-8:
        info['iterations_run']=0; return prediction,info
    if sigma is None:
        level,noise_info=estimate_middle_sigma(obs,filtered,prediction)
        info.update(sigma=level,noise_estimator=noise_info)
        if level<=1e-8:
            info['iterations_run']=0; return prediction,info
        prediction=denoise(filtered,level)
    h,w=obs.shape[:2]; y,x=np.mgrid[:h,:w]; y,x=y.ravel()/h-.5,x.ravel()/w-.5
    features=np.column_stack([y,x,y*y,x*x,x*y]); plane=np.column_stack([np.ones(h*w),x,y])
    params=np.array([[p[k] for k in ('ky','kx','qyy','qxx','qxy')] for p in peaks]).reshape(-1,5)
    basis=_basis(features,plane,params); periodic=basis[:,3:]
    weights=(np.hanning(h)[:,None]*np.hanning(w)[None,:]).ravel()
    gram=basis.T@(weights[:,None]*basis)+1e-10*np.eye(basis.shape[1])
    rgb=obs.reshape(-1,3).astype('float64')
    coeff=np.linalg.solve(gram,basis.T@(weights[:,None]*(rgb-filtered.reshape(-1,3))))[3:]
    stripe=periodic@coeff
    for step in range(iterations):
        latent,variance=censored_moments(rgb,prediction.reshape(-1,3)+stripe,level)
        coeff=np.linalg.solve(gram,basis.T@(weights[:,None]*(latent-prediction.reshape(-1,3))))[3:]
        stripe=periodic@coeff
        updated=denoise((latent-stripe).reshape(h,w,3).astype('float32'),level)
        info['history'].append(dict(iteration=step+1,change_rms=float(np.sqrt(np.mean((updated-prediction)**2))),
                                    amplitude_rgb=np.hypot(coeff[::2],coeff[1::2]).tolist(),
                                    conditional_variance_mean=float(variance.mean())))
        prediction=updated
    info['iterations_run']=iterations
    return prediction,info


class OptimizedRestorer:
    def __init__(self,cnn='drunet',tile_size=0,threads=4):
        if cnn not in ('drunet','course'): raise ValueError('cnn must be drunet or course')
        if not isinstance(tile_size,int) or isinstance(tile_size,bool) or tile_size<0 or (tile_size and tile_size%8):
            raise ValueError('tile_size must be0 or a positive multiple of8')
        self.cnn,self.tile_size=cnn,tile_size
        self.backend=Restorer(device='cpu',threads=threads) if cnn=='drunet' else CourseRestorer(threads=threads)

    def denoise(self,image,sigma):
        if self.tile_size:
            return denoise_tiled_optimized(self.backend,image,sigma,self.tile_size,192 if self.cnn=='drunet' else 16)
        return self.backend.denoise(image,sigma)

    def restore(self,image,sigma=None,periodic=True,clipped=False,iterations=4,strength=1.):
        if not np.isfinite(strength) or not 0<=strength<=1: raise ValueError('strength must be in [0,1]')
        if clipped and strength not in (0.,1.):
            raise ValueError('Clipped refinement supports strength0 or1; a partially subtracted nuisance would violate its model')
        image=np.asarray(image,dtype='float32')
        filtered,peaks=estimate_interference_joint(image) if periodic and strength else (image.copy(),[])
        if strength!=1: filtered=image+strength*(filtered-image)
        info=dict(method='censored_joint' if clipped else 'conditional_joint',cnn=self.cnn,peaks=peaks,
                  strength=float(strength),tile_size=self.tile_size,
                  cnn_provenance='public pretrained DRUNet' if self.cnn=='drunet' else 'locally trained course CNN')
        if clipped:
            result,refinement=refine_censored(image,filtered,peaks,self.denoise,iterations,sigma)
            info.update(sigma=refinement['sigma'],refinement=refinement)
        else:
            level=estimate_sigma(filtered) if sigma is None else float(sigma)
            result=self.denoise(filtered,level); info['sigma']=level
        return result,info
