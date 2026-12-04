"""Restore a single RGB image with the component-wise periodic filter and the frozen CourseCNN."""
import argparse
from hashlib import sha256
from pathlib import Path

from PIL import Image
import numpy as np
from restore_rank2 import infer, input_array, load_verified_backbone, read_rgb_safe, save_rgb_safe, tensor_features
from fetch_paired_moire import write_json
from paper_v3.src.component_varpro import estimate_components
from paper_v3.src.cycle_validation import estimate_validated_components
from paper_v3.src.structured_rank2 import estimate_structured_rank2
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noisy", required=True, type=Path, help="Input image in displayed orientation")
    parser.add_argument("--out", required=True, type=Path, help="Directory for restored.png and inference.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Periodic filter device")
    methods = {"structured": estimate_structured_rank2, "cycles": estimate_validated_components,
               "components": estimate_components}
    parser.add_argument("--method", choices=methods, default="structured",
                        help="Select the Exp9, Exp8 or Exp7 periodic estimator, respectively")
    args = parser.parse_args()
    if not args.noisy.is_file():
        parser.error(f"Input file does not exist: {args.noisy}")
    if args.noisy.resolve() in {(args.out / name).resolve() for name in
                                ("restored.png", "restored.part.png", "inference.json", "inference.tmp")}:
        parser.error("Choose a different output directory to preserve the input image")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    obs, fmt, icc = read_rgb_safe(args.noisy)
    if min(obs.shape[:2]) < 16:
        parser.error("The input image must be at least 16 pixels on each side")
    model, weight, checksum = load_verified_backbone("course", 511)
    filtered, peaks, decision = methods[args.method](obs, device=device)
    restored = infer(model, tensor_features(input_array(filtered)))
    args.out.mkdir(parents=True, exist_ok=True)
    save_rgb_safe(args.out / "restored.png", restored, icc_profile=icc)
    write_json(args.out / "inference.json", {
        "method": args.method, "device": device, "input_format": fmt, "shape": list(obs.shape),
        "input_sha256": sha256(args.noisy.read_bytes()).hexdigest(), "weight_file": weight,
        "weight_sha256": checksum, "applied_components": len(peaks), "decision": decision,
        "restored_rgb8_sha256": sha256(np.rint(restored*255).astype(np.uint8).tobytes()).hexdigest(),
    })
    print(args.out / "restored.png")


if __name__ == "__main__":
    main()
