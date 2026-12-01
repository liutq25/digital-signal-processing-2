"""Measure the shipped screen-moiré CLI on native UHDM frames and matched center crops."""
import argparse
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image

from benchmark_refined import digest
from color_guard_moire import DEFAULT_LIMIT
from prepare_moire_strength import ROOT
from train_jpeg_course import write_json
from train_moire_ablation import native_srgb, psnr8


DATA = ROOT / "data/uhdm_screen_test"
CLI = ROOT / "color_guard_moire.py"


def measure(scene, compare_modes=False):
    sources = json.loads((DATA / "sources.json").read_bytes())["files"]
    images, signatures = {}, {}
    for role in ("moire", "gt"):
        path = DATA / f"{scene}_{role}.jpg"
        signatures[role] = digest(path)
        if signatures[role] != sources[path.name]["sha256"]:
            raise ValueError(f"Changed source: {path.name}")
        images[role], _ = native_srgb(path, central=False)
        if images[role].shape != (2160, 3840, 3):
            raise ValueError(f"Unexpected native geometry: {path.name}")
    rows = []
    with TemporaryDirectory(prefix="dsp-native-") as temp:
        source, dest = Path(temp) / "input.png", Path(temp) / "output.png"
        for width, height in ((1920, 1080), (3840, 2160)):
            x, y = (3840 - width) // 2, (2160 - height) // 2
            raw, gt = (images[k][y:y+height, x:x+width] for k in ("moire", "gt"))
            Image.fromarray(raw).save(source)
            before = psnr8(raw, gt)
            modes = ("full", "dsp-only") if compare_modes else ("full",)
            if (int(scene) + (width == 3840)) % 2:
                modes = modes[::-1]
            for mode in modes:
                cmd = [sys.executable, str(CLI), "restore", "--input", str(source), "--output", str(dest),
                       "--limit", str(DEFAULT_LIMIT)]
                if mode == "dsp-only":
                    cmd.append("--dsp-only")
                start = perf_counter()
                completed = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
                elapsed = perf_counter() - start
                if completed.returncode:
                    raise RuntimeError(completed.stderr or f"CLI exited with {completed.returncode}")
                decision = json.loads(completed.stdout)
                with Image.open(dest) as saved:
                    output = np.array(saved)
                if (decision["mode"] != mode or output.shape != raw.shape or
                        (not decision["applied"] and not np.array_equal(output, raw))):
                    raise ValueError("Saved pixels violate the mode, output geometry, or bypass decision")
                after = psnr8(output, gt)
                rows.append(dict(size=[width, height], crop_xyxy=[x, y, x+width, y+height], mode=mode,
                                 seconds=elapsed, stage_seconds=decision["stage_seconds"],
                                 applied=decision["applied"], shift_8bit=decision["color_shift_8bit"],
                                 input_psnr_db=before, output_psnr_db=after, gain_db=after-before))
                print(f"{scene} {width}x{height} {mode}: {elapsed:.2f} s, {after-before:+.3f} dB", flush=True)
    choice = json.loads((ROOT / "results/moire_strength/selection.json").read_bytes())
    return dict(scene=scene, source_sha256=signatures, evaluator_sha256=digest(Path(__file__)),
                cli_sha256=digest(CLI), weights_sha256=choice["weights_sha256"], seed=choice["deployment_seed"],
                limit_8bit=DEFAULT_LIMIT, platform=platform.platform(), cpu=platform.processor(),
                python=platform.python_version(), torch_threads=4,
                scope="Fresh CLI process to process exit, with input/output PNG and weight loading in full mode. "
                      "Source JPEG conversion, crop preparation and scoring excluded. Filesystem cache uncontrolled.",
                rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, choices=["0000", "0001", "0002"])
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--compare-modes", action="store_true", help="Time both the full and DSP-only paths")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out_dir) as staging:
        path = Path(staging) / f"{args.scene}.json"
        write_json(path, measure(args.scene, args.compare_modes))
        os.replace(path, args.out_dir / path.name)
