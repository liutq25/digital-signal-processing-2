"""Same-input, scene-disjoint calibration and confirmation for real UHDM crops."""
import json
from hashlib import sha256
from time import perf_counter

from paper_v3.experiments.exp5_context_study import OUT, ROOT, load_cnn, measure, summarize
from paper_v3.experiments.exp4_regional_amplitude import Case, score
from paper_v3.experiments import exp1_positive_cone_ablation as exp
from paper_v3.src.contextual_varpro import estimate_contextual_varpro
from evaluate_paired_moire import read_pair
from restore_photo import render_srgb
from fetch_paired_moire import digest, write_json
from PIL import Image
import numpy as np
import torch


def scene_pairs():
    pairs = json.loads((ROOT / "data/paired_moire/uhdm/manifest.json").read_bytes())["pairs"]
    ordered = sorted(pairs, key=lambda key: sha256(f"exp5-real-v1/{key}".encode()).digest())
    original = ROOT / "data/uhdm_screen_test"
    files = json.loads((original / "sources.json").read_bytes())["files"]
    for key in ("0000", "0001", "0002"):
        roles = {}
        for role in ("moire", "gt"):
            path = original / f"{key}_{role}.jpg"
            with Image.open(path) as im:
                roles[role] = dict(path=path.relative_to(ROOT).as_posix(), dimensions=list(im.size),
                                   sha256=files[path.name]["sha256"])
        pairs[key] = roles
    return pairs, {"validation": ordered[:12], "confirmation": ordered[12:] + ["0000", "0001", "0002"]}


def real_cases(split):
    pairs, splits = scene_pairs()
    for key in splits[split]:
        observed, profile, reference, _ = read_pair(pairs[key])
        h, w = reference.shape[:2]
        direction = int(key) % 4
        corners = ((64, 64), (64, w - 320), (h - 320, 64), (h - 320, w - 320))
        for name, (y, x) in (("center", ((h - 256) // 2, (w - 256) // 2)), ("offset", corners[direction])):
            region = np.s_[y:y+256, x:x+256]
            pixels = Image.fromarray(np.rint(observed[region] * 255).astype(np.uint8))
            srgb = np.asarray(render_srgb(pixels, profile), dtype=np.float32) / 255
            yield Case(name, key, reference[region], srgb)


def load_esdnet(device):
    from third_party.esdnet.nets import my_model
    folder = ROOT / "third_party/esdnet"
    source = json.loads((folder / "sources.json").read_bytes())["files"]
    for name in ("nets.py", "uhdm_checkpoint.pth"):
        if digest(folder / name) != source[name]["sha256"]:
            raise ValueError(f"ESDNet checksum mismatch: {name}")
    model = my_model(48, 32, 64, 32, 1)
    model.load_state_dict(torch.load(folder / "uhdm_checkpoint.pth", map_location="cpu", weights_only=True))
    return model.eval().to(device)


@torch.inference_mode()
def esd_predictions(model, image):
    """Identity, four rotations and eight dihedral predictions in identical crop coordinates."""
    x = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None].to(next(model.parameters()).device)
    total = torch.zeros_like(x)
    predictions, times = {}, {}
    start = perf_counter()
    for reflected in (False, True):
        base = x.flip((-1,)) if reflected else x
        for rotation in range(4):
            view = torch.rot90(base, rotation, (-2, -1)).contiguous()
            out = torch.rot90(model(view)[0], -rotation, (-2, -1))
            total += out.flip((-1,)) if reflected else out
            n = 4 * int(reflected) + rotation + 1
            if n in (1, 4, 8):
                predictions[n] = (total[0] / n).clamp(0,1).permute(1, 2, 0).cpu().numpy()
                times[n] = perf_counter() - start
    return predictions, times


def run_real(split, config):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_esdnet(device)
    cnn = load_cnn()
    rows = []
    for case in real_cases(split):
        row = measure(case, cnn, {"context": config}, previous=True, component_diagnostics=False)
        row["crop"] = case.group
        views, times = esd_predictions(model, case.observed)
        row["esd_seconds"] = times
        for n, output in views.items():
            row["scores"][f"esd{n}"] = score(output, case.clean, None)
        if any(row["decisions"]["context"]):
            filtered, _, _ = estimate_contextual_varpro(case.observed, config=config, device=device)
            adjusted, _ = esd_predictions(model, filtered)
            for n in (1, 8):
                row["scores"][f"context_esd{n}"] = score(adjusted[n], case.clean, None)
        else:
            for n in (1, 8):
                row["scores"][f"context_esd{n}"] = row["scores"][f"esd{n}"]
        rows.append(row)
        if len(rows) % 12 == 0:
            print(f"Real {split}: {len(rows)} crops", flush=True)
    # Aggregate the two predetermined views first so each capture receives one vote.
    by_scene = {}
    for row in rows:
        by_scene.setdefault(row["scene"], []).append(row["scores"])
    for scores in by_scene.values():
        assert len(scores) == 2
    summary = {}
    for method in rows[0]["scores"]:
        values = [np.mean([r[method]["full"] for r in scores]) for scores in by_scene.values()]
        summary[method] = {"psnr": float(np.mean(values))}
        for base in ("input", "cnn", "previous", "esd1", "esd8"):
            other = [np.mean([r[base]["full"] for r in scores]) for scores in by_scene.values()]
            summary[method]["vs_" + base] = exp.paired_bootstrap_ci(values, other)
    write_json(OUT / f"real_{split}.json", {"scene_count":len(by_scene), "summary":summary, "rows":rows})
    for method in ("cnn", "context", "esd1", "esd4", "esd8", "context_esd8"):
        print(method, summary[method]["psnr"], summary[method]["vs_esd1"]["ci95"], flush=True)
    return summary
