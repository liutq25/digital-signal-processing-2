"""Audit context and noise estimation on all previously scored real captures."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from PIL import Image
import cv2
import numpy as np

from paper_v3.experiments import exp10_dcid as dcid
from paper_v3.experiments import exp10_vdmoire as video
from paper_v3.experiments import exp11_screen_transfer as previous
from paper_v3.src import context_inference as context
from fetch_paired_moire import digest, pin, write_json
from restoration import estimate_sigma
from restore_photo import preserve_tone, render_srgb
import torch


ROOT = dcid.data.ROOT
OUT = ROOT/"paper_v3/results/exp12"
PROTOCOL = OUT/"protocol.json"
COMMON = ("input", "cnn256", "cnn512_fixed", "cnn512", "tone256", "tone512",
          "esd256", "esd512", "esd_tone256", "esd_tone512")
CONTRASTS = (("cnn512_fixed", "cnn256"), ("cnn512", "cnn512_fixed"), ("cnn512", "cnn256"),
             ("tone512", "tone256"), ("tone512", "input"), ("esd512", "esd256"),
             ("esd_tone512", "esd_tone256"), ("esd512", "input"), ("esd_tone512", "input"))
VIDEO_CONTRASTS = (("esd_full", "esd256"), ("esd_full", "esd512"), ("esd_full", "input"),
                   ("esd_tone_full", "esd_tone512"), ("esd_tone_full", "input"))
METRICS = (*dcid.METRICS, "interior_psnr", "lowpass_rms")


def capture_registry():
    rows = []
    for domain, source in (("dcid", dcid.PROTOCOL), ("vdmoire", video.PROTOCOL)):
        caps = json.loads(source.read_bytes())["captures"]
        inputs = previous.dev_sources(domain)
        scores = json.loads((dcid.data.OUT/("confirmation.json" if domain == "dcid" else "vdmoire_confirmation.json")).read_bytes())
        for cap, inp, prior in zip(caps, inputs, scores["rows"], strict=True):
            if cap["identity"] != prior["identity"]:
                raise ValueError("Unpaired earlier record")
            files = {role: dict(path=Path(v["path"]).relative_to(ROOT).as_posix(), sha256=v["sha256"])
                     for role, v in inp["files"].items()}
            baseline = {v["label"]: {m: v["scores"][m]["psnr"] for m in ("input", "cnn", "esd")} for v in prior["views"]}
            rows.append(dict(dataset=domain, split="exp10", **cap, files=files, replay_psnr=baseline))
    spec = json.loads(previous.PROTOCOL.read_bytes())
    scores = json.loads((previous.OUT/"confirmation.json").read_bytes())
    for cap, prior in zip(spec["sources"], scores["rows"], strict=True):
        if cap["identity"] != prior["identity"]:
            raise ValueError("Unpaired Exp11 record")
        baseline = {v["label"]: {m: v["scores"][m]["psnr"] for m in ("input", "esd")} for v in prior["views"]}
        rows.append(dict(**cap, split="exp11", replay_psnr=baseline))
    keys = {(r["dataset"], r["identity"]) for r in rows}
    if len(keys) != len(rows) or len(rows) != 206:
        raise ValueError("Expected 206 distinct previously evaluated captures")
    return rows


def freeze():
    files = dict(json.loads(previous.DESIGN.read_bytes())["files"])
    paths = (Path(__file__).resolve(), Path(context.__file__), dcid.PROTOCOL, video.PROTOCOL,
             previous.PROTOCOL, previous.DESIGN, ROOT/"restoration.py",
             dcid.data.OUT/"confirmation.json", dcid.data.OUT/"vdmoire_confirmation.json",
             previous.OUT/"confirmation.json")
    for path in paths:
        files[path.relative_to(ROOT).as_posix()] = digest(path)
    records = capture_registry()
    for row in records:
        for file in row["files"].values():
            if digest(ROOT/file["path"]) != file["sha256"]:
                raise ValueError("A real capture changed")
    spec = dict(created_utc=datetime.now(timezone.utc).isoformat(), files=files, captures=records,
                purpose="Diagnostic reuse of all Exp10 and Exp11 captures; these scenes are already observed. "
                        "Quantify inference context and noise-map effects before changing training or routing.",
                setup="Score identical native 256x256 center and offset crops for every method. Compare bare "
                      "256px inputs with 512px input context and 128px margin. Reflection only beyond the "
                      "original image border. Full-frame ESDNet additionally on all 86 1280x720 video frames. "
                      "Float32, one forward pass, UHDM weights, symmetric reflect padding to multiples of 32.",
                cnn="Three comparisons use original crop sigma at 256px, the same sigma at 512px, then sigma "
                    "estimated over 512px. Freeze D_511 weights. Apply fixed sigma-8 tone preservation to "
                    "256px or 512px outputs before cropping, always against the model's own observed input.",
                statistics="Average the two views within a capture, then each reference family within group, "
                           "then equal group means. VDMoire uses identical sequence family IDs across devices. "
                           "5000 family bootstrap draws, seed 843102. Report all source groups, an alignment "
                           "sensitivity subset, and separate Exp10 and Exp11 repeats. No acceptance test for "
                           "a newly claimed method or unobserved devices.",
                replay="Require original input, CNN where archived, and ESDNet 256px PSNR differences <=0.001 dB. "
                       "Interior sensitivity crops 64px off each side of the identical 256px score box.",
                decision="Context is materially important if ESD512 minus ESD256 mean PSNR >=0.20 dB and lower "
                         "CI>0 in either dataset. Likewise compare CNN512-fixed minus CNN256 to isolate context, "
                         "and CNN512 minus CNN512-fixed for sigma estimation. Report all results regardless.",
                original_esd_test="https://github.com/CVMI-Lab/UHDM/blob/fa70a92d3d4f35d5c4e3fa7a54e3b2e5b995f1cd/model/model.py")
    for rel, expected in files.items():
        if digest(ROOT/rel) != expected:
            raise ValueError(f"Frozen upstream file changed: {rel}")
    pin(PROTOCOL, spec)
    print(f"Frozen {len(records)} captures, {sum(len(r['boxes']) for r in records)} fixed score boxes", flush=True)


def decode(row):
    images = {}
    for role, entry in row["files"].items():
        path = ROOT/entry["path"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Changed photo: {path}")
        with Image.open(path) as im:
            if list(im.size) != row["size"] or im.getexif().get(274, 1) != 1:
                raise ValueError("Capture geometry differs")
            rgb = im.convert("RGB")
            if im.info.get("icc_profile"):
                rgb = render_srgb(rgb, im.info["icc_profile"])
            images[role] = np.asarray(rgb, np.float32)/255
    return images["m"], images["gt"]


def cnn_predict(model, image, sigma):
    return dcid.old.exp.infer(model, dcid.old.exp.tensor_features(context.feature_array(image, sigma)))


def measure(image, ref, masks):
    result = dcid.measure(image, ref, masks)
    result["interior_psnr"] = dcid.old.score(image[64:-64, 64:-64], ref[64:-64, 64:-64], None)["full"]
    slow = cv2.GaussianBlur(image-ref, (0, 0), 8)
    result["lowpass_rms"] = float(255*np.sqrt(np.mean(slow.astype(np.float64)**2)))
    return result


@torch.inference_mode()
def evaluate_capture(cap, cnn, esd):
    original, ref_full = decode(cap)
    full_predictions = {}
    start = perf_counter()
    if cap["dataset"] == "vdmoire":
        restored = context.predict_esdnet(esd, original)
        full_predictions = dict(esd_full=restored, esd_tone_full=preserve_tone(original, restored))
    full_seconds = perf_counter()-start
    views = []
    for label, box in cap["boxes"].items():
        x0, y0, x1, y1 = box
        obs = original[y0:y1, x0:x1]
        reference = ref_full[y0:y1, x0:x1]
        outer, padding = context.surrounding_crop(original, box)
        if not np.array_equal(obs, outer[128:384, 128:384]):
            raise ValueError("Context does not contain the identical scored pixels")
        sigma_crop, sigma_context = estimate_sigma(obs), estimate_sigma(outer)
        cnn256 = cnn_predict(cnn, obs, sigma_crop)
        cnn_fixed = cnn_predict(cnn, outer, sigma_crop)[128:384, 128:384]
        cnn512 = cnn_predict(cnn, outer, sigma_context)
        esd256 = context.predict_esdnet(esd, obs)
        esd512 = context.predict_esdnet(esd, outer)
        outputs = dict(input=obs, cnn256=cnn256, cnn512_fixed=cnn_fixed, cnn512=cnn512[128:384, 128:384],
                       tone256=preserve_tone(obs, cnn256), tone512=preserve_tone(outer, cnn512)[128:384, 128:384],
                       esd256=esd256, esd512=esd512[128:384, 128:384],
                       esd_tone256=preserve_tone(obs, esd256),
                       esd_tone512=preserve_tone(outer, esd512)[128:384, 128:384])
        outputs.update({m: p[y0:y1, x0:x1] for m, p in full_predictions.items()})
        masks = dcid.reference_masks(reference)
        scores = {m: measure(pred, reference, masks) for m, pred in outputs.items()}
        for old_name, archived in cap["replay_psnr"][label].items():
            method = {"input": "input", "cnn": "cnn256", "esd": "esd256"}[old_name]
            if abs(scores[method]["psnr"] - archived) > 0.001:
                raise ValueError(f"Prior results did not reproduce: {cap['identity']}/{label}/{method}")
        changed = outputs["cnn512_fixed"]-cnn256
        views.append(dict(label=label, scores=scores, sigma_crop=sigma_crop, sigma_context=sigma_context,
                          context_border_padding=padding, alignment=dcid.alignment(obs, reference),
                          fixed_sigma_interior_max_abs=float(np.max(np.abs(changed[8:-8, 8:-8])))))
    return dict(dataset=cap["dataset"], split=cap["split"], identity=cap["identity"], family=cap["family"],
                group=cap["group"], views=views, full_frame_seconds=full_seconds)


def pooled(rows, metric, methods, pairs, aligned=False):
    cells = {}
    count = {}
    for row in rows:
        views = [v for v in row["views"] if (not aligned or v["alignment"]["usable"])
                 and v["scores"]["input"][metric] is not None]
        if views:
            values = np.mean([[v["scores"][m][metric] for m in methods] for v in views], axis=0)
            cells.setdefault(row["group"], {}).setdefault(row["family"], []).append(values)
            count[row["group"]] = count.get(row["group"], 0)+1
    if not cells:
        return None
    families = sorted({f for group in cells.values() for f in group})
    matrix = np.zeros((len(cells), len(families), len(methods)))
    present = np.zeros(matrix.shape[:2])
    for i, records in enumerate(cells.values()):
        for family, values in records.items():
            j = families.index(family)
            matrix[i, j] = np.mean(values, axis=0)
            present[i, j] = 1
    group_means = matrix.sum(axis=1)/present.sum(axis=1)[:, None]
    center = group_means.mean(axis=0)
    rng = np.random.default_rng(843102)
    draws, n = [], 0
    while n < 5000:
        weights = rng.multinomial(len(families), np.full(len(families), 1/len(families)), size=512)
        den = weights @ present.T
        keep = np.all(den > 0, axis=1)
        sample = (np.einsum("nf,gfm->ngm", weights[keep], matrix)/den[keep, :, None]).mean(axis=1)
        draws.append(sample)
        n += len(sample)
    bootstrap = np.concatenate(draws)[:5000]
    contrasts = {}
    for test, base in pairs:
        a, b = methods.index(test), methods.index(base)
        contrasts[test+"_vs_"+base] = dict(mean=float(center[a]-center[b]),
            ci95=np.quantile(bootstrap[:, a]-bootstrap[:, b], [0.025, 0.975]).tolist())
    return dict(means=dict(zip(methods, center.tolist())), differences=contrasts,
                group_means={g: dict(zip(methods, m.tolist())) for g, m in zip(cells, group_means)},
                captures_by_group=count, families=len(families))


def summarize(rows):
    output = {}
    for domain in ("dcid", "vdmoire"):
        chosen = [r for r in rows if r["dataset"] == domain]
        methods = COMMON + (("esd_full", "esd_tone_full") if domain == "vdmoire" else ())
        pairs = CONTRASTS + (VIDEO_CONTRASTS if domain == "vdmoire" else ())
        values = {m: pooled(chosen, m, methods, pairs) for m in METRICS}
        values["aligned_psnr"] = pooled(chosen, "psnr", methods, pairs, aligned=True)
        values["by_prior_round"] = {s: pooled([r for r in chosen if r["split"] == s], "psnr", methods, pairs)
                                    for s in ("exp10", "exp11")}
        if domain == "vdmoire":
            values["prefix_psnr"] = pooled([{**r, "family": r["identity"].split("/")[1][:4]} for r in chosen],
                                           "psnr", methods, pairs)
        output[domain] = values
    return output


def run():
    spec = json.loads(PROTOCOL.read_bytes())
    for rel, expected in spec["files"].items():
        if digest(ROOT/rel) != expected:
            raise ValueError(f"Frozen dependency changed: {rel}")
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cnn, esd = dcid.old.load_cnn(), dcid.load_esdnet(device)
    protocol_hash = digest(PROTOCOL)
    rows = []
    for i, cap in enumerate(spec["captures"], start=1):
        path = OUT/"captures"/cap["dataset"]/(cap["identity"].replace("/", "_")+".json")
        if path.exists():
            result = json.loads(path.read_bytes())
            if result["protocol_sha256"] != protocol_hash:
                raise ValueError("Capture cache belongs to a different audit")
            rows.append(result["record"])
        else:
            result = evaluate_capture(cap, cnn, esd)
            write_json(path, dict(protocol_sha256=protocol_hash, record=result))
            rows.append(result)
        if i % 12 == 0 or i == len(spec["captures"]):
            print(f"Scored {i}/{len(spec['captures'])} context comparisons", flush=True)
    write_json(OUT/"audit.json", dict(protocol_sha256=protocol_hash, device=device, torch=str(torch.__version__),
                                     summary=summarize(rows), rows=rows))
    print("Completed paired context audit", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    cv2.setNumThreads(1)
    if parser.parse_args().action == "freeze":
        freeze()
    else:
        run()
