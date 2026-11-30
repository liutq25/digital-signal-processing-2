"""Process a real RGB file with the final pipeline; no clean image needed."""
import argparse
import json
from pathlib import Path
from restoration import ROOT
from demo_restoration import read, save
from final_restoration import FinalRestorer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--noisy', type=Path, required=True)
    p.add_argument('--cnn', choices=['drunet','course'], default='drunet')
    p.add_argument('--sigma', type=float, help='Standard deviation in0..255; default Haar MAD')
    p.add_argument('--no-periodic', action='store_true', help='Preserve natural periodic texture; denoise with CNN only')
    p.add_argument('--strength', type=float, default=1., help='Periodic subtraction strength in0..1')
    p.add_argument('--tile-size', type=int, default=0, help='0: whole image; otherwise a multiple of8, e.g.256')
    p.add_argument('--out', type=Path, default=ROOT/'results/final_inference')
    args = p.parse_args()
    if args.sigma is not None and not 0 <= args.sigma <= 255:
        p.error('--sigma must be in 0..255')
    if not 0 <= args.strength <= 1:
        p.error('--strength must be in 0..1')
    if args.noisy.resolve() == (args.out/'restored.png').resolve():
        p.error('Choose a different output directory to keep the input image')
    noisy = read(args.noisy)
    model = FinalRestorer(cnn=args.cnn, tile_size=args.tile_size)
    result, info = model.restore(noisy, None if args.sigma is None else args.sigma/255,
                                 periodic=not args.no_periodic, strength=args.strength)
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out/'restored.png', result)
    (args.out/'inference.json').write_text(json.dumps(info, indent=2, allow_nan=False), encoding='utf-8')
    print(args.out/'restored.png')


if __name__ == '__main__':
    main()
