"""Effect of native surrounding pixels on ESDNet at two unseen corner crops per capture."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from paper_v3.experiments import exp1_positive_cone_ablation as exp
from paper_v3.experiments.exp5_real import load_esdnet, scene_pairs
from paper_v3.experiments.exp6_rank_confirmation import OUT, ROOT
from fetch_paired_moire import digest, pin, write_json
from restore_photo import read_photo, render_srgb
import numpy as np
import torch


@torch.inference_mode()
def evaluate(model, pairs, ids):
    rows = []
    device = next(model.parameters()).device
    for key in ids:
        images = {}
        for role in ("moire","gt"):
            entry = pairs[key][role]
            path = ROOT / entry["path"]
            if digest(path) != entry["sha256"]:
                raise ValueError(f"Changed real capture: {path}")
            im, profile, _ = read_photo(path)
            images[role] = im, profile
        source, icc = images["moire"]
        target, gt_icc = images["gt"]
        w,h = source.size
        if (w,h) != target.size or min(w,h) < 1536:
            raise ValueError("Expected an aligned native UHDM pair")
        xs = (640, (w-640)//32*32)
        ys = (640, (h-640)//32*32)
        if sha256(key.encode()).digest()[0] % 2:
            ys = ys[::-1]
        for cx,cy in zip(xs,ys):
            truth = np.asarray(render_srgb(target.crop((cx-128,cy-128,cx+128,cy+128)),gt_icc), np.float32) / 255
            row = {"scene":key,"center_xy":[cx,cy],"psnr":{},"seconds":{}}
            for size in (256,512,1024):
                radius = size//2
                patch = render_srgb(source.crop((cx-radius,cy-radius,cx+radius,cy+radius)),icc)
                rgb = np.asarray(patch,np.float32) / 255
                x = torch.from_numpy(rgb).permute(2,0,1)[None].contiguous().to(device)
                start = perf_counter()
                pred = model(x)[0][0,:,radius-128:radius+128,radius-128:radius+128]
                output = pred.clamp(0,1).permute(1,2,0).cpu().numpy()
                row["seconds"][size] = perf_counter()-start
                row["psnr"][size] = float(-10*np.log10(max(np.mean((output.astype(np.float64)-truth)**2),1e-12)))
            rows.append(row)
        if len(rows) % 12 == 0:
            print("Real context-size crops", len(rows),flush=True)
    means = {size:[np.mean([r["psnr"][size] for r in rows if r["scene"]==sid]) for sid in ids]
             for size in (256,512,1024)}
    return {"rows":rows,"sizes":{size:{"mean":float(np.mean(a)),"vs_256":exp.paired_bootstrap_ci(a,means[256]),
                                      "median_seconds":float(np.median([r["seconds"][size] for r in rows]))}
                                 for size,a in means.items()}}


def main():
    pairs, ids = scene_pairs()
    model = load_esdnet("cuda" if torch.cuda.is_available() else "cpu")
    pin(OUT/"real_size_protocol.json",{"splits":ids,"sizes":[256,512,1024],"scored_size":256,
                                       "criterion":"Take smallest native input within 0.05 dB of best validation PSNR. "
                                                   "Confirmation requires a positive lower paired scene-bootstrap bound versus 256.",
                                       "code":digest(Path(__file__))})
    val = evaluate(model,pairs,ids["validation"])
    best = max(d["mean"] for d in val["sizes"].values())
    selected = next(s for s,d in val["sizes"].items() if d["mean"] >= best-0.05)
    write_json(OUT/"real_size_validation.json",val)
    pin(OUT/"real_size_selection.json",{"size":selected,"validation_sha":digest(OUT/"real_size_validation.json")})
    print("Frozen native input size",selected,flush=True)
    result = evaluate(model,pairs,ids["confirmation"])
    result["selected_size"] = selected
    write_json(OUT/"real_size_confirmation.json",result)
    print("Real size comparison", result["sizes"][selected],flush=True)


if __name__ == "__main__":
    main()
