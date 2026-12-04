"""Replay VDMoiré full-frame inference using the ESDNet author's exact RGB padding."""
import argparse
import json
from pathlib import Path

from PIL import Image
import numpy as np

from paper_v3.experiments import exp12_context_audit as audit
from fetch_paired_moire import digest, pin, write_json
from restore_photo import preserve_tone
import torch
import torch.nn.functional as F


PROTOCOL = audit.OUT/"official_padding_protocol.json"
MEAN = (0.3827, 0.4141, 0.3912)


@torch.inference_mode()
def original_forward(model, image):
    h, w = image.shape[:2]
    extra_h, extra_w = (-h) % 32, (-w) % 32
    top, left = extra_h//2, extra_w//2
    x = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None].to(next(model.parameters()).device)
    channels = [F.pad(x[:, c:c+1], (left, extra_w-left, top, extra_h-top), value=MEAN[c]) for c in range(3)]
    pred = model(torch.cat(channels, dim=1))[0][0, :, top:top+h, left:left+w]
    return pred.clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def freeze():
    paths = (Path(__file__).resolve(), audit.PROTOCOL, Path(audit.__file__))
    pin(PROTOCOL, dict(files={p.relative_to(audit.ROOT).as_posix(): digest(p) for p in paths},
        scope="All VDMoire frames already listed in the context audit, scored on exactly the same native boxes.",
        constants=list(MEAN), metrics="Same clipped RGB scores as all other arms.",
        source="https://github.com/CVMI-Lab/UHDM/blob/fa70a92d3d4f35d5c4e3fa7a54e3b2e5b995f1cd/utils/common.py",
        purpose="Verify author padding alongside the explicitly registered reflection variant, before inspecting "
                "full-frame video results. Preserve the context-audit protocol and all original runs."))


@torch.inference_mode()
def run():
    locked = json.loads(PROTOCOL.read_bytes())
    for path, expected in locked["files"].items():
        if digest(audit.ROOT/path) != expected:
            raise ValueError("A frozen audit dependency changed")
    spec = json.loads(audit.PROTOCOL.read_bytes())
    for path, expected in spec["files"].items():
        if digest(audit.ROOT/path) != expected:
            raise ValueError("A frozen model dependency changed")
    baseline = json.loads((audit.OUT/"audit.json").read_bytes())
    if baseline["protocol_sha256"] != digest(audit.PROTOCOL):
        raise ValueError("Context audit differs")
    lookup = {r["identity"]: r for r in baseline["rows"] if r["dataset"] == "vdmoire"}
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = audit.dcid.load_esdnet("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for cap in (r for r in spec["captures"] if r["dataset"] == "vdmoire"):
        obs, clean = audit.decode(cap)
        result = original_forward(model, obs)
        toned = preserve_tone(obs, result)
        earlier = lookup[cap["identity"]]
        views = []
        for view in earlier["views"]:
            x0, y0, x1, y1 = cap["boxes"][view["label"]]
            region = np.s_[y0:y1, x0:x1]
            ref = clean[region]
            masks = audit.dcid.reference_masks(ref)
            scores = {**view["scores"], "esd_official": audit.measure(result[region], ref, masks),
                      "esd_tone_official": audit.measure(toned[region], ref, masks)}
            views.append({**view, "scores": scores})
        rows.append({**earlier, "views": views})
        if len(rows) % 16 == 0:
            print(f"Author full-frame boundary replay {len(rows)}/86", flush=True)
    methods = (*audit.COMMON, "esd_full", "esd_tone_full", "esd_official", "esd_tone_official")
    pairs = (("esd_official", "esd_full"), ("esd_official", "esd256"), ("esd_official", "input"),
             ("esd_tone_official", "esd_tone_full"), ("esd_tone_official", "esd_official"),
             ("esd_tone_official", "input"))
    summary = {m: audit.pooled(rows, m, methods, pairs) for m in audit.METRICS}
    summary["aligned_psnr"] = audit.pooled(rows, "psnr", methods, pairs, aligned=True)
    summary["prefix_psnr"] = audit.pooled([{**r, "family": r["identity"].split("/")[1][:4]} for r in rows],
                                         "psnr", methods, pairs)
    write_json(audit.OUT/"official_padding.json", dict(protocol_sha256=digest(PROTOCOL),
               context_result_sha256=digest(audit.OUT/"audit.json"), summary=summary, rows=rows))
    print("Author-padding full-frame replay complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    if parser.parse_args().action == "freeze":
        freeze()
    else:
        audit.cv2.setNumThreads(1)
        run()
