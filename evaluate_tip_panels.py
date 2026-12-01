"""Apply the fixed color guard to the non-P9 result panels of the TIP2018 supplement."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import pymupdf
import torch

from analyze_moire_regressions import DEST, PDF_SHA, PDF_URL
from benchmark_refined import digest
from color_guard_moire import accepts, color_shift, DEFAULT_LIMIT, restore, summarize
from fit_moire_strength import OUT
from train_jpeg_course import write_json
from train_moire_ablation import frequency_input, psnr8


def evaluate(pdf):
    if digest(pdf) != PDF_SHA:
        raise ValueError("Supplement differs from the reviewed edition")
    p9 = json.loads((DEST / "huawei_p9.json").read_bytes())["scenes"]
    seen = {r[k] for r in p9 for k in ("target_sha256", "input_sha256")}
    rows, excluded = [], []
    with pymupdf.open(pdf) as doc, TemporaryDirectory() as td:
        source, output = Path(td) / "source.png", Path(td) / "output.png"
        if "Additional Results from Our Method" not in doc[5].get_text():
            raise ValueError("Unexpected section title")
        for n in range(7,17):
            page = doc[n-1]
            headings = " ".join(page.get_text().split())
            cells = sorted(page.get_image_info(xrefs=True), key=lambda c: (c["bbox"][1], c["bbox"][0]))
            if "Input Our Result Ground Truth" not in headings or len(cells) != 12:
                raise ValueError(f"Unexpected column labels or image count on page {n}")
            for i in range(0, 12, 3):
                row = sorted(cells[i:i+3], key=lambda c: c["bbox"][0])
                if max(c["bbox"][1] for c in row) >= min(c["bbox"][3] for c in row):
                    raise ValueError(f"Ambiguous row on page {n}")
                rasters = []
                for cell in (row[0], row[2]):
                    with Image.open(BytesIO(doc.extract_image(cell["xref"])["image"])) as im:
                        rasters.append(np.array(im.convert("RGB")))
                raw, target = rasters
                scene = f"p{n}-row{i//3+1}"
                if raw.shape != target.shape:
                    excluded.append(dict(scene=scene, reason="different dimensions", shapes=[list(a.shape) for a in rasters]))
                    continue
                signatures = [sha256(a.tobytes()).hexdigest() for a in rasters]
                if seen.intersection(signatures):
                    excluded.append(dict(scene=scene, reason="repeated input or target pixels"))
                    continue
                seen.update(signatures)
                Image.fromarray(raw).save(source)
                # A limit of 255 exposes the same deployed candidate for scoring both policies.
                info = restore(source, output, 255)
                with Image.open(output) as im:
                    candidate = np.array(im)
                shift = color_shift(raw, candidate)
                if not info["applied"] or shift != info["color_shift_8bit"]:
                    raise ValueError("Candidate differs from deployment")
                before, after = psnr8(raw, target), psnr8(candidate, target)
                intermediate = frequency_input(raw)
                accepted = accepts(shift, DEFAULT_LIMIT)
                rows.append(dict(scene=scene, size=[raw.shape[1],raw.shape[0]],
                                 input_sha256=signatures[0], target_sha256=signatures[1],
                                 input_psnr_db=before, model_psnr_db=after,
                                 dsp_only_psnr_db=psnr8(intermediate, target),
                                 dsp_only_equals_input=bool(np.array_equal(intermediate, raw)),
                                 guarded_psnr_db=after if accepted else before,
                                 model_minus_input_db=after-before, color_shift_8bit=shift))
    choice = json.loads((OUT / "selection.json").read_bytes())
    return dict(source=PDF_URL, source_sha256=PDF_SHA, pages=[7,16],
                evaluator_sha256=digest(Path(__file__)), model=choice["selected"], seed=choice["deployment_seed"],
                weights_sha256=choice["weights_sha256"], limit_8bit=DEFAULT_LIMIT, excluded=excluded,
                scope="All eligible display-resolution panels. Per-panel camera and scene identities unavailable.",
                dsp_only_unchanged=sum(r["dsp_only_equals_input"] for r in rows),
                dsp_only_mean_gain_db=float(np.mean([r["dsp_only_psnr_db"] - r["input_psnr_db"] for r in rows])),
                **summarize(rows, DEFAULT_LIMIT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    report = evaluate(args.pdf)
    write_json(DEST / "tip2018_panels.json", report)
    print(json.dumps({k:v for k,v in report.items() if k != "rows"}, indent=2))
