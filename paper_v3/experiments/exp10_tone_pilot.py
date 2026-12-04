"""Development-only test of the existing fixed-scale tone correction on the Exp10 captures."""
import argparse
from pathlib import Path
import json

import cv2
import numpy as np

from paper_v3.experiments import exp10_dcid as study
from paper_v3.experiments import exp10_vdmoire as video
from restore_photo import TONE_SIGMA, preserve_tone
from fetch_paired_moire import digest, pin, write_json
import torch


OUT = study.data.OUT
PROTOCOL = OUT / "tone_pilot_protocol.json"
PAIRS = (("tone_exp9", "exp9"), ("tone_exp9", "tone_cnn"), ("tone_exp9", "input"), ("tone_cnn", "cnn"))


def freeze():
    spec = dict(purpose="Exploratory reuse of scored captures after the DCID RGB/SSIM discrepancy. "
                        "No tuning, and no use of the three reserved DCID folders or 19 remaining video IDs.",
                tone="Apply the repository's existing preserve_tone to the frozen CNN correction, sigma=8. "
                     "The periodic pipeline preserves the low frequencies of the filtered image; the CNN-only "
                     "control applies the identical operation using the raw image as its anchor.",
                advance="Use fresh data for this variant only if both benchmarks gain >=0.20 dB over Exp9, "
                        "have a positive lower 95% PSNR bound vs raw, and mean SSIM loss vs Exp9 <=0.005. "
                        "Report paired means, texture, low-frequency error and all criteria even on failure.",
                signatures={str(path.relative_to(study.data.ROOT).as_posix()): digest(path) for path in
                            (Path(__file__).resolve(), study.PROTOCOL, video.PROTOCOL, study.data.ROOT/"restore_photo.py")},
                metrics="Native PSNR/SSIM and reference texture PSNR from Exp10. Broad RGB error is RMS of "
                        "Gaussian(sigma=8) applied to prediction-reference, in 8-bit levels. "
                        "Average within each capture, reference family and then group. 5000 paired family resamples.")
    if TONE_SIGMA != 8:
        raise ValueError("Unexpected original tone scale")
    pin(PROTOCOL, spec)


def contrasts(rows, metric):
    cells = {}
    for row in rows:
        valid = [v for v in row["views"] if v["input"][metric] is not None]
        if valid:
            diffs = [[v[a][metric] - v[b][metric] for a, b in PAIRS] for v in valid]
            cells.setdefault(row["group"], {}).setdefault(row["family"], []).append(np.mean(diffs, axis=0))
    families = sorted({f for cell in cells.values() for f in cell})
    if not families:
        return None
    means = np.zeros((len(cells), len(families), len(PAIRS)))
    mask = np.zeros(means.shape[:2])
    for i, cell in enumerate(cells.values()):
        for f, arr in cell.items():
            j = families.index(f)
            means[i, j] = np.mean(arr, axis=0)
            mask[i, j] = 1
    center = (means.sum(axis=1)/mask.sum(axis=1)[:, None]).mean(axis=0)
    rng = np.random.default_rng(study.SEED)
    draws, count = [], 0
    while count < 5000:
        samples = rng.multinomial(len(families), np.repeat(1/len(families), len(families)), size=512)
        den = samples @ mask.T
        keep = np.all(den > 0, axis=1)
        group_means = np.einsum("nf,gfm->ngm", samples[keep], means)/den[keep, :, None]
        draws.append(group_means.mean(axis=1))
        count += len(group_means)
    lo, hi = np.quantile(np.concatenate(draws)[:5000], [0.025, 0.975], axis=0)
    return {f"{a}_vs_{b}": dict(mean=float(center[i]), ci95=[float(lo[i]), float(hi[i])])
            for i, (a, b) in enumerate(PAIRS)}


@torch.inference_mode()
def run_dataset(name, spec, net, device):
    if name == "dcid":
        sources = json.loads(study.data.SELECTION.read_bytes())["samples"]
        original = OUT/"confirmation.json"
    else:
        frames = json.loads(video.data.FILES.read_bytes())["records"]
        sources = [{"group": r["group"], "id": r["sequence"],
                    "files": {k: {**r["files"][v], "path": str(study.data.ROOT / r["files"][v]["path"])}
                              for k, v in (("m", "source"), ("gt", "target"))}} for r in frames]
        original = OUT/"vdmoire_confirmation.json"
    baseline = json.loads(original.read_bytes())
    if baseline["protocol_sha256"] != digest(study.PROTOCOL if name == "dcid" else video.PROTOCOL):
        raise ValueError("Reference scores do not match the frozen input protocol")
    rows = []
    for capture, row, archived in zip(spec["captures"], sources, baseline["rows"], strict=True):
        if capture["identity"] != archived["identity"] or capture["identity"] != row["group"] + "/" + row["id"]:
            raise ValueError("Capture identity differs from replay")
        crops = study.decoded_crops(row, capture)
        views = []
        for ref_view in archived["views"]:
            label = ref_view["label"]
            obs, ref = crops["m"][label], crops["gt"][label]
            filtered, _, _ = study.estimate_structured_rank2(obs, device=device)
            standard = study.course(net, obs)
            exp9 = standard if np.array_equal(obs, filtered) else study.course(net, filtered)
            outputs = dict(input=obs, cnn=standard, exp9=exp9,
                           tone_cnn=preserve_tone(obs, standard), tone_exp9=preserve_tone(filtered, exp9))
            masks = study.reference_masks(ref)
            scores = {}
            for method, output in outputs.items():
                measured = study.measure(output, ref, masks)
                slow = cv2.GaussianBlur(output-ref, (0, 0), TONE_SIGMA)
                scores[method] = dict(psnr=measured["psnr"], ssim=measured["ssim"], texture_psnr=measured["texture_psnr"],
                                      lowpass_rms=float(np.sqrt(np.mean(slow.astype(np.float64)**2))*255))
            for method in ("input", "cnn", "exp9"):
                if abs(scores[method]["psnr"] - ref_view["scores"][method]["psnr"]) > 0.0005:
                    raise ValueError("PSNR did not reproduce the original single-frame test")
            views.append(scores)
        rows.append(dict(identity=capture["identity"], group=capture["group"], family=capture["family"], views=views))
    metrics = {k: contrasts(rows, k) for k in ("psnr", "ssim", "texture_psnr", "lowpass_rms")}
    passed = dict(exp9_gain=metrics["psnr"]["tone_exp9_vs_exp9"]["mean"] >= 0.20,
                  input_gain=metrics["psnr"]["tone_exp9_vs_input"]["ci95"][0] > 0,
                  ssim=metrics["ssim"]["tone_exp9_vs_exp9"]["mean"] >= -0.005)
    return dict(passed=passed, metrics=metrics, rows=rows, replay_sha256=digest(original))


def run():
    spec = json.loads(PROTOCOL.read_bytes())
    locked = {k: json.loads(path.read_bytes()) for k, path in (("dcid", study.PROTOCOL), ("vdmoire", video.PROTOCOL))}
    for deps in (spec["signatures"], *(v["files"] for v in locked.values())):
        for rel, expected in deps.items():
            if digest(study.data.ROOT / rel) != expected:
                raise ValueError(f"Changed dependency {rel}")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cv2.setNumThreads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = study.old.load_cnn()
    out = {}
    for name, dataset in locked.items():
        out[name] = run_dataset(name, dataset, net, device)
        print(name, out[name]["passed"], flush=True)
    write_json(OUT / "tone_pilot.json", dict(protocol_sha256=digest(PROTOCOL),
               advance=all(all(v["passed"].values()) for v in out.values()), datasets=out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    if parser.parse_args().action == "freeze":
        freeze()
    else:
        run()
