"""Use clipping-aware refinement or faster memory-bounded CNN tiling."""
import argparse
import json
from pathlib import Path
from restoration import ROOT
from demo_restoration import read,save
from censored_restoration import OptimizedRestorer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--noisy',type=Path,required=True)
    p.add_argument('--cnn',choices=['drunet','course'],default='drunet')
    p.add_argument('--sigma',type=float,help='Manual standard deviation in0..255')
    p.add_argument('--clipped',action='store_true',help='Explicitly assume additive Gaussian measurements clipped to [0,1]')
    p.add_argument('--iterations',type=int,default=4,help='Clipping updates;0 disables refinement, default4')
    p.add_argument('--no-periodic',action='store_true',help='Preserve natural periodic texture')
    p.add_argument('--tile-size',type=int,default=0,help='0: full CNN; multiple of8: bounded context with merged boundary cores')
    p.add_argument('--strength',type=float,default=1.)
    p.add_argument('--out',type=Path,default=ROOT/'results/optimized_inference')
    args=p.parse_args()
    if args.sigma is not None and not 0<=args.sigma<=255: p.error('--sigma must be in0..255')
    if not 0<=args.iterations<=12: p.error('--iterations must be in0..12')
    model=OptimizedRestorer(args.cnn,args.tile_size)
    result,info=model.restore(read(args.noisy),None if args.sigma is None else args.sigma/255,
                              periodic=not args.no_periodic,clipped=args.clipped,iterations=args.iterations,strength=args.strength)
    args.out.mkdir(parents=True,exist_ok=True)
    save(args.out/'restored.png',result)
    (args.out/'inference.json').write_text(json.dumps(info,indent=2,allow_nan=False),encoding='utf-8')
    print(args.out/'restored.png')


if __name__=='__main__':main()
