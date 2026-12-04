"""Check saved normal-entry outputs against frozen Exp14 scores and pixel hashes."""
from hashlib import sha256
import json

from PIL import Image
import numpy as np

from paper_v3.experiments import exp14_chroma_projection as candidate
from paper_v3.experiments.exp12_validate import require
from fetch_paired_moire import digest, write_json


def main():
    spec = candidate.verify()
    scores = json.loads((candidate.OUT / "projection.json").read_bytes())
    records = []
    for domain, identity, folder in (("dcid", "iphone_1/0109", "entry_dcid"),
                                      ("vdmoire", "iphone/v21016", "entry_video")):
        cap = next(c for c in spec["captures"] if c["dataset"] == domain and c["identity"] == identity)
        row = next(r for r in scores["rows"] if r["dataset"] == domain and r["identity"] == identity)
        view = next(v for v in row["views"] if v["label"] == "center")
        out = candidate.OUT / folder
        entry = json.loads((out / "inference.json").read_bytes())
        prediction = np.load(out / "prediction.npy", allow_pickle=False)
        with Image.open(out / "restored.png") as im:
            pixels = np.asarray(im.convert("RGB"))
        require(prediction.shape == (256, 256, 3) and prediction.dtype == np.float32, "Wrong output geometry")
        require(entry["crop_xyxy"] == cap["boxes"]["center"], "Entry score box differs")
        require(entry["input_sha256"] == cap["files"]["m"]["sha256"], "Entry input differs")
        require(entry["candidate_protocol_sha256"] == digest(candidate.PROTOCOL), "Entry candidate differs")
        require(sha256(prediction.tobytes()).hexdigest() == entry["prediction_float32_sha256"],
                "Float prediction digest differs")
        expected = np.rint(prediction*255).astype(np.uint8)
        require(np.array_equal(pixels, expected), "PNG pixels differ from float prediction")
        require(sha256(pixels.tobytes()).hexdigest() == entry["restored_rgb8_sha256"], "PNG digest differs")
        observed, reference = candidate.audit.decode(cap)
        x0, y0, x1, y1 = cap["boxes"]["center"]
        clean = reference[y0:y1, x0:x1]
        measurements = candidate.audit.measure(prediction, clean, candidate.audit.dcid.reference_masks(clean))
        error = max(abs(value-view["scores"]["esd_chroma"][key])
                    for key, value in measurements.items() if value is not None)
        require(error <= 1e-6, "Entry scores differ from frozen experimental results")
        records.append(dict(dataset=domain, identity=identity, max_score_error=error,
                            rgb8_sha256=entry["restored_rgb8_sha256"], float32_sha256=entry["prediction_float32_sha256"]))
    write_json(candidate.OUT / "entry_verification.json", dict(status="passed", records=records,
        entry_source_sha256=digest(candidate.audit.ROOT / "paper_v3/restore_chroma_crop.py")))
    print("Both normal-entry outputs reproduce every frozen score and PNG/float hash", flush=True)


if __name__ == "__main__":
    candidate.audit.cv2.setNumThreads(1)
    main()
