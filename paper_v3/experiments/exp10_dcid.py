"""Frozen single-photo transfer test on real DCID screen captures."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from PIL import Image
import cv2
import numpy as np

from paper_v3.experiments import exp10_dcid_data as data
from paper_v3.experiments.exp9_replay import course, estimate_structured_rank2, load_esdnet, old
from paper_v3.src.metrics_v3 import compute_ssim
from paper_v3.src.setup_workspace import compute_dhash
from restore_photo import render_srgb
import torch


PROTOCOL = data.OUT / "protocol.json"
METHODS = ("input", "filter", "cnn", "exp9", "esd", "filter_esd")
METRICS = ("psnr", "texture_psnr", "texture_gradient_mae", "flat_chroma_rms", "ssim")
SEED = 843102
SIDE = 256


def crop_boxes(width, height, identity):
    if min(width, height) < 2 * SIDE:
        raise ValueError(f"Image too small for native paired crops: {identity}")
    rotation = sha256(("exp10/view/" + identity).encode()).digest()[0] % 4
    fx, fy = ((1, 1), (1, 3), (3, 1), (3, 3))[rotation]
    centers = {"center": (width//2, height//2), "offset": (width*fx//4, height*fy//4)}
    return {name: [x-SIDE//2, y-SIDE//2, x+SIDE//2, y+SIDE//2] for name, (x, y) in centers.items()}


def scene_signature(image, detector):
    gray = image.convert("L")
    gray.thumbnail((640, 640), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray)
    points, descriptors = detector.detectAndCompute(pixels, None)
    coordinates = np.array([p.pt for p in points], np.float32).reshape(-1, 2)
    small = np.asarray(gray.resize((32, 32), Image.Resampling.BILINEAR), np.float32).ravel()
    return int(compute_dhash(gray), 16), small, coordinates, descriptors, gray.size


def similar_scene(a, b, matcher):
    ah, at, ap, ad, asize = a
    bh, bt, bp, bd, bsize = b
    if (ah ^ bh).bit_count() <= 6 and min(at.std(), bt.std()) > 3 and np.corrcoef(at, bt)[0, 1] >= 0.92:
        return "thumbnail"
    if min(len(ap), len(bp)) < 32:
        return None
    pairs = [m for m, n in matcher.knnMatch(ad, bd, k=2) if m.distance < 0.72*n.distance]
    if len(pairs) < 32:
        return None
    src = ap[[m.queryIdx for m in pairs]]
    dst = bp[[m.trainIdx for m in pairs]]
    cv2.setRNGSeed(SEED)
    transform, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if transform is None or inliers.sum() < max(24, 0.60*len(pairs)):
        return None
    keep = inliers.ravel().astype(bool)
    if np.all(np.ptp(src[keep], axis=0) >= 0.25*np.array(asize)) and np.all(np.ptp(dst[keep], axis=0) >= 0.25*np.array(bsize)):
        return "geometry"
    return None


def record_sources(selection):
    detector = cv2.ORB_create(nfeatures=450)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    captures, signatures, family, links = [], {}, {}, []
    for row in selection["samples"]:
        identity = row["group"] + "/" + row["id"]
        family[identity] = identity
        sizes, meta = [], {}
        for role, entry in row["files"].items():
            path = data.DATA / entry["path"]
            if old.digest(path) != entry["sha256"]:
                raise ValueError(f"Changed file {identity}/{role}")
            with Image.open(path) as im:
                if im.mode != "RGB" or im.getexif().get(274, 1) != 1:
                    raise ValueError(f"Unexpected orientation or color mode in {identity}/{role}")
                sizes.append(im.size)
                icc = im.info.get("icc_profile")
                meta[role] = sha256(icc).hexdigest() if icc else None
                if role == "gt":
                    signatures[identity] = scene_signature(im, detector)
        if len(set(sizes)) != 1:
            raise ValueError(f"Pair size mismatch in {identity}")
        captures.append(dict(identity=identity, group=row["group"], size=list(sizes[0]), icc_sha256=meta,
                             boxes=crop_boxes(*sizes[0], identity)))
    for a, b in combinations(signatures, 2):
        reason = similar_scene(signatures[a], signatures[b], matcher)
        if reason:
            links.append(dict(a=a, b=b, reason=reason))
            previous = family[b]
            family = {k: family[a] if v == previous else v for k, v in family.items()}
    for capture in captures:
        capture["family"] = family[capture["identity"]]
    return captures, links


def freeze():
    selection = json.loads(data.SELECTION.read_bytes())
    rows = selection["samples"]
    if (selection["revision"] != data.REVISION or len(rows) != 72 or len({r["id"] for r in rows}) != 72
            or any(sum(r["group"] == group for r in rows) != data.N_PER_GROUP for group in data.GROUPS)):
        raise ValueError("Unexpected group composition or repeated capture IDs")
    captures, links = record_sources(selection)
    exp9_spec = old.load_json(data.ROOT / "paper_v3/results/exp9/protocol.json")
    files = dict(exp9_spec["files"])
    esd_folder = data.ROOT / "third_party/esdnet"
    for name, record in old.load_json(esd_folder / "sources.json")["files"].items():
        files["third_party/esdnet/" + name] = record["sha256"]
    for path in (Path(__file__), Path(data.__file__), data.SELECTION, data.ROOT / "paper_v3/results/exp9/protocol.json",
                 data.ROOT / "paper_v3/experiments/exp9_replay.py", data.ROOT / "paper_v3/experiments/exp5_real.py",
                 data.ROOT / "factorial_infer.py", data.ROOT / "restore_photo.py"):
        files[path.resolve().relative_to(data.ROOT).as_posix()] = old.digest(path)
    spec = dict(revision=data.REVISION, files=files, captures=captures, similar_reference_pairs=links,
                source_paper="https://arxiv.org/html/2506.08361v1", release=data.REPO,
                display_labels="The paper describes a 3x3 design. Retain release group suffixes; the mapping "
                               "to REDMI RMMNT238NF, AOC 24B1XH5 and KTC H27T13 is unverified.",
                reserved=selection["reserved"], seed=SEED, bootstrap_draws=5000,
                selection_rule="First 12 keys in SHA256(exp10/dcid/group/key) order per group, without reusing "
                               "numeric keys across groups. Reserve all three *_3 groups before model evaluation.",
                inputs="Released main-camera *_m.jpg, source-derived spatially and color-aligned *_gt.jpg. "
                       "PIL RGB, convert tagged crops to sRGB, assume sRGB if untagged. Two native 256px crops, "
                       "one centered, the other centered in an identity-hashed quadrant. No extra alignment.",
                endpoints="Full crop RGB PSNR. Texture PSNR and Sobel vector MAE (8-bit units) on reference "
                          "detail pixels with local RMS gradient >= max(0.010, 75th percentile). Flat chroma RMS "
                          "is high-pass chromatic residual (sigma=8, 8-bit units) on reference pixels with "
                          "RMS gradient <= min(0.010, 25th percentile). Require 256 pixels for either mask. "
                          "Masks are proxies for reference detail and flatness; intentional print is unlabelled.",
                inference="All six pipelines use only the same observed crop. Fixed CourseCNN D_511 and Exp9. "
                          "ESDNet uses original UHDM weights, one forward pass. Report raw input and filter alone.",
                aggregation="Mean dB across available views per capture, then mean captures per reference family "
                            "within group, then equal group means. Cluster reference thumbnails by dHash and "
                            "correlation or spatially distributed ORB homography inliers. Draw families with "
                            "replacement globally, keep shared draws across groups, normalize within groups, "
                            "retry empty strata. Percentile 95% intervals conditional on observed device groups.",
                alignment="Report direct native coordinates for all captures. Also repeat PSNR on views whose "
                          "sigma-2 luminance template match within +/-6 px has correlation >=0.65, std >=0.02 "
                          "in both images and estimated translation <=2px in each axis. No GT-guided registration.",
                criteria={"cnn_gain": "Pooled Exp9 minus CNN >=0.20 dB and lower 95% bound >0.",
                          "all_groups": "Exp9 minus CNN positive on average in each of six device folders.",
                          "texture": "Pooled lower texture PSNR bound vs CNN >-0.20 dB with at least 8 eligible "
                                     "captures in each group.",
                          "input_gain": "Pooled lower full PSNR bound for Exp9 minus raw input >0.",
                          "specialist": "Pooled lower full PSNR bound for Exp9 minus original ESDNet >0."})
    for path, expected in files.items():
        if old.digest(data.ROOT / path) != expected:
            raise ValueError(f"Changed frozen dependency: {path}")
    old.pin(PROTOCOL, spec)
    print(f"Frozen {len(captures)} captures in {len({r['family'] for r in captures})} reference families", flush=True)


def luminance(rgb):
    return rgb @ np.array([0.299, 0.587, 0.114], np.float32)


def gradient(rgb):
    y = cv2.GaussianBlur(luminance(rgb), (0, 0), 1)
    return np.stack([cv2.Sobel(y, cv2.CV_32F, *orders, ksize=3, scale=1/8)
                     for orders in ((1, 0), (0, 1))], axis=-1)


def reference_masks(ref):
    grad = gradient(ref)
    rms = np.sqrt(np.maximum(0, cv2.GaussianBlur((grad**2).sum(axis=2), (0, 0), 3)))
    high = rms >= max(0.010, np.quantile(rms, 0.75))
    low = rms <= min(0.010, np.quantile(rms, 0.25))
    return grad, high, low


def alignment(obs, ref):
    a, b = [cv2.GaussianBlur(luminance(rgb), (0, 0), 2) for rgb in (obs, ref)]
    template = b[6:-6, 6:-6]
    enough_contrast = min(a.std(), template.std()) >= 0.02
    if not enough_contrast:
        return dict(dx=None, dy=None, correlation=None, usable=False)
    corr = cv2.matchTemplate(a, template, cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(corr)
    return dict(dx=x-6, dy=y-6, correlation=best, usable=(best >= 0.65 and max(abs(x-6), abs(y-6)) <= 2))


def measure(image, ref, masks):
    grad, high, low = masks
    psnr = old.score(image, ref, high if 256 <= high.sum() < high.size else None)
    tex = tex_grad = flat = None
    if high.sum() >= 256:
        tex = psnr.get("inside", psnr["full"])
        tex_grad = float(np.abs(gradient(image)[high] - grad[high]).sum(axis=1).mean()*255)
    if low.sum() >= 256:
        error = image - ref
        chroma = error - error.mean(axis=2, keepdims=True)
        band = chroma - cv2.GaussianBlur(chroma, (0, 0), 8)
        flat = float(np.sqrt(np.mean(band[low].astype(np.float64)**2))*255)
    return dict(psnr=psnr["full"], texture_psnr=tex, texture_gradient_mae=tex_grad,
                flat_chroma_rms=flat, ssim=compute_ssim(image, ref))


def decoded_crops(row, capture):
    result = {}
    for role, file in row["files"].items():
        path = data.DATA / file["path"]
        if old.digest(path) != file["sha256"]:
            raise ValueError(f"Changed {file['path']}")
        with Image.open(path) as im:
            if list(im.size) != capture["size"]:
                raise ValueError(f"Changed geometry in {file['path']}")
            profile = im.info.get("icc_profile")
            result[role] = {}
            for label, box in capture["boxes"].items():
                tile = im.crop(tuple(box)).convert("RGB")
                if profile:
                    tile = render_srgb(tile, profile)
                result[role][label] = np.asarray(tile, dtype=np.float32) / 255
    return result


def predictions(obs, cnn, esd, device):
    def specialist(rgb):
        x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].to(device)
        return esd(x)[0][0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()

    filtered, peaks, info = estimate_structured_rank2(obs, device=device)
    single, standard = course(cnn, obs), specialist(obs)
    if np.array_equal(filtered, obs):
        restored, combined = single, standard
    else:
        restored, combined = course(cnn, filtered), specialist(filtered)
    return dict(input=obs, filter=filtered, cnn=single, exp9=restored, esd=standard, filter_esd=combined), peaks, info


def capture_means(rows, aligned=False):
    values = []
    for capture in rows:
        views = [v for v in capture["views"] if not aligned or v["alignment"]["usable"]]
        scores = {}
        for metric in METRICS:
            available = [v for v in views if v["scores"]["input"][metric] is not None]
            if available:
                matrix = [[v["scores"][method][metric] for method in METHODS] for v in available]
                scores[metric] = np.mean(matrix, axis=0)
        values.append((capture["group"], capture["family"], scores))
    return values


def pooled(values, metric):
    by_group = {}
    for group, family, scores in values:
        if metric in scores:
            by_group.setdefault(group, {}).setdefault(family, []).append(scores[metric])
    if not by_group:
        return None
    families = sorted({f for group in by_group.values() for f in group})
    means = np.zeros((len(by_group), len(families), len(METHODS)))
    present = np.zeros(means.shape[:2])
    for i, entries in enumerate(by_group.values()):
        for family, scores in entries.items():
            j = families.index(family)
            means[i, j] = np.mean(scores, axis=0)
            present[i, j] = 1
    center = (means.sum(axis=1) / present.sum(axis=1)[:, None]).mean(axis=0)
    rng = np.random.default_rng(SEED)
    draws, available = [], 0
    while available < 5000:
        weights = rng.multinomial(len(families), np.full(len(families), 1/len(families)), size=512)
        den = weights @ present.T
        valid = np.all(den > 0, axis=1)
        samples = np.einsum("nf,gfm->ngm", weights[valid], means) / den[valid, :, None]
        draws.append(samples.mean(axis=1))
        available += len(samples)
    bootstrap = np.concatenate(draws)[:5000]
    contrasts = {}
    for test, base in (("exp9", "cnn"), ("exp9", "input"), ("exp9", "esd"), ("filter", "input"),
                       ("cnn", "input"), ("esd", "input"), ("filter_esd", "esd")):
        ai, bi = METHODS.index(test), METHODS.index(base)
        ci = np.quantile(bootstrap[:, ai] - bootstrap[:, bi], [0.025, 0.975])
        contrasts[test + "_vs_" + base] = dict(mean=float(center[ai]-center[bi]), ci95=ci.tolist())
    return dict(groups=list(by_group), families=len(families),
                captures=sum(len(scores) for entries in by_group.values() for scores in entries.values()),
                means=dict(zip(METHODS, center.tolist())), differences=contrasts)


def summarize(rows):
    values = capture_means(rows)
    overall = {metric: pooled(values, metric) for metric in METRICS}
    groups = {group: {m: pooled([v for v in values if v[0] == group], m) for m in METRICS} for group in data.GROUPS}
    aligned = pooled(capture_means(rows, aligned=True), "psnr")
    diff = overall["psnr"]["differences"]
    gain = diff["exp9_vs_cnn"]
    texture = overall["texture_psnr"]
    passed = dict(cnn_gain=gain["mean"] >= 0.20 and gain["ci95"][0] > 0,
                  all_groups=all(g["psnr"]["differences"]["exp9_vs_cnn"]["mean"] > 0 for g in groups.values()),
                  texture=bool(texture and all(g["texture_psnr"] and g["texture_psnr"]["captures"] >= 8
                                               for g in groups.values())
                               and texture["differences"]["exp9_vs_cnn"]["ci95"][0] > -0.20),
                  input_gain=diff["exp9_vs_input"]["ci95"][0] > 0, specialist=diff["exp9_vs_esd"]["ci95"][0] > 0)
    return dict(passed=passed, overall=overall, groups=groups, alignment_subset_psnr=aligned)


@torch.inference_mode()
def run():
    spec = json.loads(PROTOCOL.read_bytes())
    for path, expected in spec["files"].items():
        if old.digest(data.ROOT / path) != expected:
            raise ValueError(f"Frozen dependency changed: {path}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cnn, esd = old.load_cnn(), load_esdnet(device)
    selection = json.loads(data.SELECTION.read_bytes())
    rows = []
    for i, (row, capture) in enumerate(zip(selection["samples"], spec["captures"], strict=True), start=1):
        if capture["identity"] != row["group"] + "/" + row["id"]:
            raise ValueError("Mismatched capture IDs")
        frames = decoded_crops(row, capture)
        views = []
        for label in capture["boxes"]:
            obs, ref = frames["m"][label], frames["gt"][label]
            outputs, peaks, info = predictions(obs, cnn, esd, device)
            masks = reference_masks(ref)
            scores = {method: measure(image, ref, masks) for method, image in outputs.items()}
            views.append(dict(label=label, applied=len(peaks), branch=info["branch"], scores=scores,
                              alignment=alignment(obs, ref), texture_pixels=int(masks[1].sum()),
                              flat_pixels=int(masks[2].sum())))
        rows.append(dict(identity=capture["identity"], group=capture["group"], family=capture["family"], views=views))
        if i % 12 == 0:
            print(f"Evaluated {i}/{len(spec['captures'])} captures", flush=True)
    report = dict(protocol_sha256=old.digest(PROTOCOL), device=device, torch=str(torch.__version__),
                  numpy=np.__version__, opencv=cv2.__version__, **summarize(rows), rows=rows)
    old.write_json(data.OUT / "confirmation.json", report)
    print(report["passed"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.action == "freeze":
        freeze()
    else:
        run()
