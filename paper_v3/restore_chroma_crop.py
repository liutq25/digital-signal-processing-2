"""Run the frozen Exp14 chroma candidate on one native 256px region with 512px context."""
import argparse
from hashlib import sha256
from pathlib import Path

from PIL import Image, ImageOps
import numpy as np

from paper_v3.experiments import exp14_chroma_projection as candidate
from fetch_paired_moire import digest, write_json
from restore_photo import render_srgb, SRGB_BYTES
from restore_rank2 import save_rgb_safe
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--xy", type=int, nargs=2, metavar=("X", "Y"),
                        help="Top-left of 256px output region; default is centered")
    args = parser.parse_args()
    names = ("observed.png", "observed.part.png", "restored.png", "restored.part.png",
             "prediction.npy", "prediction.part.npy", "inference.json", "inference.tmp")
    if args.input.resolve() in {(args.out/name).resolve() for name in names}:
        parser.error("Choose an output directory distinct from the input")
    candidate.verify()
    with Image.open(args.input) as source:
        if source.format not in {"JPEG", "PNG"} or source.mode != "RGB":
            parser.error("Supply an RGB JPEG or RGB PNG")
        profile = source.info.get("icc_profile")
        image = ImageOps.exif_transpose(source)
        if profile:
            image = render_srgb(image, profile)
        rgb = np.asarray(image, np.float32)/255
    x, y = args.xy if args.xy is not None else ((rgb.shape[1]-256)//2, (rgb.shape[0]-256)//2)
    if x < 0 or y < 0 or x+256 > rgb.shape[1] or y+256 > rgb.shape[0]:
        parser.error("The native 256px output region must fit inside the displayed image")
    outer, padding = candidate.audit.context.surrounding_crop(rgb, [x, y, x+256, y+256])
    candidate.audit.cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = candidate.audit.dcid.load_esdnet(device)
    prediction = candidate.audit.context.predict_esdnet(model, outer)
    result, diagnostic = candidate.chroma_prediction(outer, prediction)
    result = np.ascontiguousarray(result[128:384, 128:384])
    args.out.mkdir(parents=True, exist_ok=True)
    save_rgb_safe(args.out/"observed.png", rgb[y:y+256, x:x+256], icc_profile=SRGB_BYTES)
    save_rgb_safe(args.out/"restored.png", result, icc_profile=SRGB_BYTES)
    staging = args.out/"prediction.part.npy"
    np.save(staging, result, allow_pickle=False)
    staging.replace(args.out/"prediction.npy")
    write_json(args.out/"inference.json", dict(input_sha256=digest(args.input),
        crop_xyxy=[x, y, x+256, y+256], input_size=[rgb.shape[1], rgb.shape[0]],
        context_size=512, context_border_padding=padding, device=device,
        candidate_protocol_sha256=digest(candidate.PROTOCOL), experimental=True,
        method="Frozen UHDM ESDNet residual projected to zero arithmetic RGB mean, sigma-8 highpass, clipped.",
        limitations="A single native output crop, not full-image restoration. Does not guarantee weighted "
                    "luminance preservation. Gamut clipping can change arithmetic RGB mean. No periodic filter.",
        diagnostics=diagnostic, restored_rgb8_sha256=sha256(np.rint(result*255).astype(np.uint8).tobytes()).hexdigest(),
        prediction_float32_sha256=sha256(result.tobytes()).hexdigest()))
    print(args.out/"restored.png", flush=True)


if __name__ == "__main__":
    main()
