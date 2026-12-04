"""Explain a rejected, known wave using sector-wise prediction errors in RGB and color differences."""
from pathlib import Path
import json

from PIL import Image
import cv2
import numpy as np

from fetch_paired_moire import digest, write_json
from paper_v3 import measure_capture_pair as meter
from paper_v3.src.outer_periodic import robust_fit
from paper_v3.src.stationary_ring import candidate


def inspect(tile):
    yy, xx = np.indices(tile.shape[:2])
    angle = (xx+yy)*(2*np.pi/24/np.sqrt(2))
    carrier = np.stack((np.cos(angle),np.sin(angle)),axis=2)
    k = cv2.getGaussianKernel(49,6)
    band = tile-cv2.sepFilter2D(tile,-1,k,k)
    basis = carrier-cv2.sepFilter2D(carrier,-1,k,k)
    radius = np.maximum(abs(xx-255.5),abs(yy-255.5))
    keep = (radius>=192)&(radius<235)&np.all((tile>12/255)&(tile<243/255),axis=2)
    masks = [keep&a&b for b in (yy<256, yy>=256) for a in (xx<256,xx>=256)]
    fit = [robust_fit(basis[m],band[m]) for m in masks]
    results=[]
    for j,m in enumerate(masks):
        prediction = basis[m]@np.median(np.delete(fit,j,axis=0),axis=0)
        observed = band[m]
        residual = observed-prediction
        chroma = lambda z:z-z.mean(axis=1,keepdims=True)
        results.append(dict(rgb=float(np.sum(residual**2)/np.sum(observed**2)),
            chroma=float(np.sum(chroma(residual)**2)/np.sum(chroma(observed)**2))))
    # Controlled intervention removes achromatic content, leaving an RGB encoding of the color differences.
    # The 0.5 factor ensures a legal code range for all possible RGB triples.
    neutral = (0.5+0.5*(tile-tile.mean(axis=2,keepdims=True))).astype(np.float32)
    return dict(fixed_true_frequency_sector_error_ratios=results,
                blind_original_ring_accepted=candidate(tile) is not None,
                blind_neutralized_ring_accepted=candidate(neutral) is not None)


if __name__=="__main__":
    cv2.setNumThreads(1)
    out=meter.ROOT/"paper_v3/results/exp19"
    config, _ = meter.load_chart()
    roles={}
    for role in ("printed","blank"):
        path=out.parent/"exp17/synthetic"/f"coincident_{role}.png"
        rgb=meter.read_rgb(path)
        transform,_,_=meter.register(rgb,config)
        tile,*_=meter.panel_geometry(rgb,transform,config["panels"][1])
        roles[role]=dict(input_sha256=digest(path),**inspect(tile.astype(np.float32)/255))
    write_json(out/"gate_diagnostic.json",dict(origin="synthetic",scope="Post-hoc single zero-phase red/green case",
               pilot_sha256=digest(out/"pilot.json"),script_sha256=digest(Path(__file__)),roles=roles))
    print(json.dumps(roles))
