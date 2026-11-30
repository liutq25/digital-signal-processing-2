"""Lecture-ready plots of leakage and observed interference estimation."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from restoration import ROOT, suppress_periodic
from spectral_estimation import estimate_interference


def main():
    directory=ROOT/'results/advanced'
    n=np.arange(256)
    fig,axes=plt.subplots(1,2,figsize=(13,4.5))
    for frequency,window,label in [(19,np.ones(256),'19.00 cycles / rectangular'),
                                   (19.37,np.ones(256),'19.37 cycles / rectangular'),
                                   (19.37,np.hanning(256),'19.37 cycles / Hann')]:
        z=np.exp(2j*np.pi*frequency*n/256)*window
        a=np.abs(np.fft.fft(z,8192)); a/=a.max()
        bins=np.arange(8192)*256/8192
        axes[0].plot(bins,20*np.log10(np.maximum(a,1e-6)),label=label)
    axes[0].set(xlim=(13,26),ylim=(-80,2),xlabel='Frequency (cycles per image width)',ylabel='Normalized spectrum (dB)',title='Windowing: lower sidelobes, wider main lobe')
    axes[0].legend(fontsize=8); axes[0].grid(alpha=.2)
    signal=np.exp(2j*np.pi*19.37*n/256)
    spectrum=np.abs(np.fft.fft(signal))
    axes[1].stem(np.arange(256),spectrum/spectrum.max(),basefmt=' ')
    axes[1].axvline(19.37,color='red',linestyle='--',label='True frequency 19.37')
    axes[1].set(xlim=(14,25),xlabel='DFT bin',ylabel='Relative amplitude',title='Removing only bin 19 leaves nearby interference')
    axes[1].legend(); fig.tight_layout(); fig.savefig(directory/'window_leakage.png',dpi=160); plt.close(fig)
    y=np.load(directory/'offgrid_observation.npy')
    coarse,_=suppress_periodic(y); continuous,peaks=estimate_interference(y)
    arrays=[y,coarse,continuous]
    spectra=[np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(a,axes=(0,1)),axes=(0,1))).mean(axis=2)) for a in arrays]
    vmin=min(a.min() for a in spectra); vmax=max(a.max() for a in spectra)
    fig,axes=plt.subplots(2,3,figsize=(12,8))
    for i,(a,s,title) in enumerate(zip(arrays,spectra,['Observed','Single-bin suppression','Continuous interference estimate'])):
        axes[0,i].imshow(a.clip(0,1)); axes[0,i].set_title(title)
        axes[1,i].imshow(s,cmap='magma',vmin=vmin,vmax=vmax)
        for ax in axes[:,i]:ax.axis('off')
    fig.suptitle('DSP stage before CNN: random noise remains; spectral leakage is removed')
    fig.tight_layout(); fig.savefig(directory/'spectral_process.png',dpi=150); plt.close(fig)
    print('Plots saved:',directory)


if __name__=='__main__':main()
