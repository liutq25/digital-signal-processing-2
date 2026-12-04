"""Restore a native 256px crop of a screen photo with the fixed Exp11 research configuration."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image, ImageOps
import numpy as np

from fetch_paired_moire import digest, write_json
from paper_v3.src.real_screen import restore_crop
from paper_v3.src.structured_rank2 import estimate_structured_rank2
from restore_photo import render_srgb, SRGB_BYTES
from restore_rank2 import infer, input_array, load_verified_backbone, save_rgb_safe, tensor_features
import torch


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Screen photograph in JPEG or PNG format")
    parser.add_argument("--out", required=True, type=Path, help="Directory for the 256px result and its record")
    parser.add_argument("--xy", type=int, nargs=2, metavar=("X", "Y"), help="Top-left corner; default is the center crop")
    args = parser.parse_args()
    if args.input.resolve() in {(args.out/n).resolve() for n in
                                 ("restored.png", "restored.part.png", "inference.json", "inference.tmp")}:
        parser.error("Choose an output directory distinct from the input")
    with Image.open(args.input) as source:
        if source.format not in {"JPEG", "PNG"} or source.mode != "RGB":
            parser.error("Supply an RGB JPEG or RGB PNG")
        image = ImageOps.exif_transpose(source)
        x, y = args.xy if args.xy else ((image.width-256)//2, (image.height-256)//2)
        if x < 0 or y < 0 or x+256 > image.width or y+256 > image.height:
            parser.error("The native 256px box must fit inside the displayed image")
        tile = image.crop((x, y, x+256, y+256))
        profile = source.info.get("icc_profile")
        if profile:
            tile = render_srgb(tile, profile)
    obs = np.asarray(tile, np.float32) / 255
    protocol = ROOT/"paper_v3/results/exp11/guarded_design.json"
    lock = json.loads(protocol.read_bytes())
    design = ROOT/"paper_v3/results/exp11/design.json"
    if digest(design) != lock["files"][design.relative_to(ROOT).as_posix()]:
        raise ValueError("Changed Exp11 design")
    dependencies = json.loads(design.read_bytes())["files"]
    for rel in ("paper_v3/src/real_screen.py", "paper_v3/src/structured_rank2.py", "restore_photo.py"):
        if digest(ROOT/rel) != dependencies[rel]:
            raise ValueError(f"Changed inference dependency: {rel}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    filtered, peaks, _ = estimate_structured_rank2(obs, device=device)

    def cnn(rgb):
        model, _, _ = load_verified_backbone("course", 511)
        return infer(model, tensor_features(input_array(rgb)))

    result, decision = restore_crop(obs, filtered, cnn, lock["cutoff"])
    args.out.mkdir(parents=True, exist_ok=True)
    save_rgb_safe(args.out/"restored.png", result, icc_profile=SRGB_BYTES)
    write_json(args.out/"inference.json", dict(input_sha256=digest(args.input), crop_xyxy=[x, y, x+256, y+256],
               device=device, cutoff=lock["cutoff"], design_sha256=digest(protocol), periodic_components=len(peaks),
               **decision, restored_rgb8_sha256=sha256(np.rint(result*255).astype(np.uint8).tobytes()).hexdigest()))
    print(args.out/"restored.png")


if __name__ == "__main__":
    main()
