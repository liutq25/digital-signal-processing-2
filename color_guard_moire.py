"""Optional whole-image color-shift guard for the frozen screen-moiré model."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
from PIL import Image
import torch

from benchmark_refined import digest
from fit_moire_strength import OUT, read, weights_info
from factorial_infer import load_arm
from prepare_moire_strength import DATA, ROOT
from restore_photo import SRGB_BYTES
from run_generalization_study import scene_bootstrap
from train_moire_ablation import native_srgb, predict, frequency_input, sigma


DEFAULT_LIMIT = 8.0


def shift_rms(first, second):
    return float(np.sqrt(np.mean(np.square(np.asarray(first) - np.asarray(second)))))


def color_shift(raw, candidate):
    return shift_rms(raw.mean(axis=(0, 1)), candidate.mean(axis=(0, 1)))


def accepts(shift, limit):
    if not np.isfinite(limit) or limit < 0:
        raise ValueError("Color limit must be a finite nonnegative number in 8-bit levels")
    return shift <= limit


def restore(source, destination, limit, *, dsp_only=False):
    if destination.suffix.lower() != ".png" or source.resolve() == destination.resolve():
        raise ValueError("Choose a PNG destination distinct from the input")
    accepts(0, limit)
    start = perf_counter()
    raw, _ = native_srgb(source, central=False)
    if min(raw.shape[:2]) < 2:
        raise ValueError("Input must be at least two pixels on each axis")
    decode_seconds = perf_counter() - start
    model_seconds = cnn_seconds = 0.0
    if dsp_only:
        use_fft = True
    else:
        start = perf_counter()
        selected = read(OUT / "selection.json")
        arm, seed = selected["selected"], selected["deployment_seed"]
        checkpoint, signature = weights_info(arm, seed)
        if signature != selected["weights_sha256"]:
            raise ValueError("Model differs from the deployment selection")
        net = load_arm("B", 511)
        net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["model"])
        use_fft = arm.endswith("_fft")
        model_seconds = perf_counter() - start
    start = perf_counter()
    candidate = frequency_input(raw) if use_fft else raw
    dsp_seconds = perf_counter() - start
    if not dsp_only:
        start = perf_counter()
        with torch.inference_mode():
            candidate = predict(net.eval(), (candidate, sigma(candidate)))
        cnn_seconds = perf_counter() - start
    start = perf_counter()
    shift = color_shift(raw, candidate)
    accept = accepts(shift, limit)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        Image.fromarray(candidate if accept else raw).save(path, format="PNG", icc_profile=SRGB_BYTES)
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)
    return dict(output=str(destination), applied=accept, color_shift_8bit=shift, limit_8bit=limit,
                mode="dsp-only" if dsp_only else "full",
                stage_seconds=dict(decode=decode_seconds, load_model=model_seconds, dsp=dsp_seconds,
                                   cnn=cnn_seconds, decide_and_save=perf_counter()-start))


def summarize(rows, limit):
    for row in rows:
        row["applied"] = accepts(row["color_shift_8bit"], limit)
    gains = [row["model_minus_input_db"] for row in rows]
    guarded = [g if row["applied"] else 0.0 for row, g in zip(rows, gains)]
    return dict(scenes=len(rows), applied=sum(row["applied"] for row in rows),
                losses_avoided=sum(g < 0 and not row["applied"] for row, g in zip(rows, gains)),
                improvements_missed=sum(g > 0 and not row["applied"] for row, g in zip(rows, gains)),
                losses_retained=sum(g < 0 for g in guarded),
                model_minus_input_db=scene_bootstrap(gains), guarded_minus_input_db=scene_bootstrap(guarded),
                rows=rows)


def assess(limit):
    selected = read(OUT / "selection.json")
    arm, seed = selected["selected"], str(selected["deployment_seed"])
    records = read(DATA / "test_manifest.json")["pairs"]
    evaluation_hash = digest(OUT / "evaluation_lock.json")
    uhdm = []
    for scene in records:
        packet = read(OUT / "test" / scene / "scores.json")
        if packet["id"] != scene or packet["stamp"] != evaluation_hash:
            raise ValueError(f"Unexpected UHDM archive for {scene}")
        raw = packet["baselines"]["input"]
        candidate = packet["arms"][arm][seed]
        # Subtracting the two signed channel biases cancels the identical reference.
        shift = shift_rms(raw["channel_bias"], candidate["channel_bias"])
        uhdm.append(dict(scene=scene, color_shift_8bit=shift, model_minus_input_db=candidate["psnr"]-raw["psnr"]))
    directory = ROOT / "results/moire_regressions"
    pilot = read(directory / "huawei_p9.json")
    if pilot["weights_sha256"][arm][seed] != selected["weights_sha256"]:
        raise ValueError("P9 model does not match the deployment model")
    p9 = [dict(scene=r["id"], color_shift_8bit=r["color_shift_8bit"][arm][seed],
               model_minus_input_db=r["scores"][arm][seed] - r["input_db"]) for r in pilot["scenes"]]
    return dict(limit_8bit=limit, selected=arm, seed=int(seed), weights_sha256=selected["weights_sha256"],
                uhdm=summarize(uhdm, limit), huawei_p9=summarize(p9, limit))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("assess", help="Report the default guard on the locked evaluation images")
    cli = sub.add_parser("restore", help="Apply the model or return the decoded input pixels")
    cli.add_argument("--input", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--limit", default=DEFAULT_LIMIT, type=float, help="Maximum whole-image RGB mean shift (RMS, 8-bit levels)")
    cli.add_argument("--dsp-only", action="store_true", help="Use local Fourier filtering without loading CNN weights")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.action == "restore":
        print(json.dumps(restore(args.input, args.output, args.limit, dsp_only=args.dsp_only), ensure_ascii=False))
    else:
        print(json.dumps(assess(DEFAULT_LIMIT), indent=2, allow_nan=False))
