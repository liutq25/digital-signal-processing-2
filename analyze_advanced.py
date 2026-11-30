"""Summarize paired changes and explicitly test the periodic-texture ambiguity."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import json
import numpy as np
from restoration import ROOT
from spectral_estimation import estimate_interference
from utils.metrics import calculate_psnr


def main():
    directory=ROOT/'results/advanced'
    rows=json.loads((directory/'metrics.json').read_text())
    result={}
    for mode in sorted({r['mode'] for r in rows}):
        subset=[r for r in rows if r['mode']==mode]
        gain=[r['metrics']['Continuous + CNN']['psnr']-r['metrics']['Bin + CNN']['psnr'] for r in subset]
        frequency_errors=[]
        if mode in ['grid','offgrid']:
            for row in subset:
                estimated=row['peaks']['Continuous + CNN']
                for ky,kx in row['truth']['frequencies']:
                    if estimated:
                        frequency_errors.append(min(np.hypot(p['ky']-sign*ky,p['kx']-sign*kx) for p in estimated for sign in [-1,1]))
        result[mode]=dict(n=len(subset),mean_gain_db=float(np.mean(gain)),min_gain_db=float(np.min(gain)),max_gain_db=float(np.max(gain)),
                         estimated_peak_counts=[len(r['peaks']['Continuous + CNN']) for r in subset],
                         median_nearest_frequency_error_bins=float(np.median(frequency_errors)) if frequency_errors else None,
                         mean_seconds=float(np.mean([r['seconds']['Continuous + CNN'] for r in subset])))
    # Identifiability counterexample: this sinusoid IS the clean texture.
    yy,xx=np.mgrid[:128,:160]
    clean=np.repeat((.5+.2*np.sin(2*np.pi*(13.27*xx/160+9.31*yy/128)))[:,:,None],3,axis=2).astype('float32')
    filtered,peaks=estimate_interference(clean)
    result['negative_control']=dict(description='Noise-free natural periodic texture; algorithm cannot distinguish it from interference',
                                    detected_peaks=len(peaks),output_psnr=calculate_psnr(filtered,clean),
                                    removed_rms=float(np.sqrt(np.mean((clean-filtered)**2))))
    (directory/'analysis.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
