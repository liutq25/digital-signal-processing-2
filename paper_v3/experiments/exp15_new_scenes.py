"""Prospective new-scene confirmation of the frozen Exp14 ESDNet chroma candidate."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from PIL import Image
import numpy as np
import torch

from paper_v3.experiments import exp14_chroma_projection as candidate
from paper_v3.experiments import exp10_dcid_data as dcid
import fetch_paired_moire as uhdm
from fetch_paired_moire import digest, pin, write_json


audit = candidate.audit
ROOT = audit.ROOT
OUT = ROOT / "paper_v3/results/exp15"
DATA = ROOT / "data/exp15"
DESIGN, SELECTION, SOURCES, PROTOCOL = [OUT / (name + ".json") for name in
                                      ("design", "selection", "sources", "protocol")]
GROUPS = tuple(f"{phone}_{screen}" for phone in dcid.PHONES for screen in (1, 2, 3))
METHODS = ("input", "chroma_s2", "esd512", "tone512", "candidate512", "esd1024", "candidate1024")
PAIRS = (("candidate512", "input"), ("candidate512", "chroma_s2"),
         ("candidate512", "esd512"), ("candidate512", "tone512"),
         ("esd512", "input"), ("tone512", "input"), ("chroma_s2", "input"),
         ("esd1024", "input"), ("esd1024", "esd512"),
         ("candidate1024", "input"), ("candidate1024", "esd1024"),
         ("candidate1024", "candidate512"))


def check_files(spec):
    for relative, expected in spec["files"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Frozen file changed: {relative}")


def design():
    candidate.verify()
    if DESIGN.exists():
        check_files(json.loads(DESIGN.read_bytes()))
        return
    old = json.loads(audit.PROTOCOL.read_bytes())
    references = {r["files"]["gt"]["path"]: r["files"]["gt"]["sha256"] for r in old["captures"]}
    prior_uhdm = json.loads((ROOT / "data/paired_moire/uhdm/manifest.json").read_bytes())
    for pair in prior_uhdm["pairs"].values():
        references[pair["gt"]["path"]] = pair["gt"]["sha256"]
    original = json.loads((ROOT / "data/uhdm_screen_test/sources.json").read_bytes())
    for name, file in original["files"].items():
        if name.endswith("_gt.jpg"):
            references["data/uhdm_screen_test/" + name] = file["sha256"]
    bsds = json.loads((ROOT / "paper_v3/results/exp9/protocol.json").read_bytes())
    for source in bsds["sources"]:
        references["data/exp9_bsds/" + source["path"]] = source["sha256"]
    for relative, expected in references.items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Changed prior reference: {relative}")
    used_dcid = {p.name[:4] for p in dcid.DATA.rglob("*_gt.jpg")}
    used_uhdm = set(prior_uhdm["pairs"]) | {n[:4] for n in original["files"]}
    paths = (Path(__file__).resolve(), candidate.PROTOCOL, candidate.OUT / "projection.json",
             candidate.OUT / "verification.json", audit.PROTOCOL,
             ROOT / "data/paired_moire/uhdm/manifest.json", ROOT / "data/uhdm_screen_test/sources.json",
             ROOT / "paper_v3/results/exp9/protocol.json")
    pin(DESIGN, dict(created_utc=datetime.now(timezone.utc).isoformat(),
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
        prior_references=references, excluded_dcid_ids=sorted(used_dcid), excluded_uhdm_ids=sorted(used_uhdm),
        candidate="Unmodified Exp14 chroma_prediction on frozen UHDM ESDNet outputs; sigma=8, full strength.",
        sampling="54 DCID main-camera pairs: six in each of nine existing device-labelled groups. "
                 "Select rounds 0..5 across group order iphone_1,iphone_2,iphone_3,p40_1,p40_2,p40_3," 
                 "xiaomi_1,xiaomi_2,xiaomi_3. In each group rank unused numeric IDs by SHA256 UTF-8 "
                 "exp15/dcid/<group>/<id>; exclude all previously downloaded DCID IDs globally and "
                 "prevent repeated numeric IDs within this selection. Also select 24 previously unused "
                 "official UHDM test pairs ranked by SHA256 exp15/uhdm/<id>. Pin release metadata first.",
        deduplication="Before model inference, use frozen Exp10 thumbnail/ORB/RANSAC scene matching against "
                      "all Exp12 real references, all 33 prior UHDM references and all 48 Exp9 BSDS references. "
                      "Cluster new references within each dataset with the same rule. If any member overlaps "
                      "history, exclude that entire family. Record every exclusion without replacement. "
                      "Do not exclude by moire strength, output quality or alignment score. At least four "
                      "captures per DCID group and 18 UHDM families required for a conclusive test.",
        scoring="Same deterministic native 256px center/offset boxes as Exp10. Candidate uses 512px "
                "native context. Compare input, fixed sigma-2 tone-preserving chroma blur, ESDNet512 "
                "raw and tone-preserving. Secondary sensitivity: ESDNet and chroma candidate at 1024px "
                "context, scored on identical pixels. No resizing, alignment fitting or color fitting "
                "using the reference. Full UHD frames are not tested; do not claim published benchmark scores.",
        statistics="Seven Exp12 metrics; average views/capture, captures/family/group then equal groups. "
                   "5000 family-paired bootstrap draws using frozen Exp12 aggregation. Separate datasets; "
                   "also report alignment-usable subset, every group, worst capture and losses >0.20dB. "
                   "Intervals conditional on these observed device groups, not unseen-device uncertainty.",
        confirmation="For EACH dataset, candidate512-minus-input PSNR 95% lower bound must exceed +0.20dB; "
                     "candidate512-minus-chroma_s2 PSNR lower bound >0; texture-PSNR versus input lower "
                     "bound >=-0.05dB; SSIM versus input lower bound >=-0.002. All eight criteria and "
                     "minimum family counts must pass. Gradient error, clipping and 1024px comparisons "
                     "are mandatory reported diagnostics, not new selection criteria. No retuning or "
                     "switching to the 1024px arm after seeing scores. Report failures unchanged.",
        scope="Prospective evaluation of previously unscored, screened scenes in known public datasets. "
              "Does not establish new-device transfer, pretraining-content disjointness or an independent "
              "contribution of this project's periodic filter. No new video scenes are available here."))
    print("Locked candidate, 78 requested captures, reference exclusions and confirmation criteria", flush=True)


def select():
    locked = json.loads(DESIGN.read_bytes())
    check_files(locked)
    if SELECTION.exists():
        if json.loads(SELECTION.read_bytes())["design_sha256"] != digest(DESIGN):
            raise ValueError("Selection design mismatch")
        return
    tables = {}
    for group in GROUPS:
        cache = OUT / "inventories" / (group + ".json")
        if not cache.exists():
            write_json(cache, dcid.directory(group))
        tables[group] = json.loads(cache.read_bytes())
        print("Release inventory", group, len(tables[group]), flush=True)
    used = set(locked["excluded_dcid_ids"])
    records = []
    for _ in range(6):
        for group in GROUPS:
            eligible = set(tables[group]) - used
            if not eligible:
                raise ValueError("Insufficient unseen DCID IDs")
            key = min(eligible, key=lambda k: sha256(f"exp15/dcid/{group}/{k}".encode()).digest())
            used.add(key)
            records.append(dict(dataset="dcid", group=group, id=key, files=tables[group][key]))
    archive = uhdm.uhdm_directory()
    ids = sorted(set(archive) - set(locked["excluded_uhdm_ids"]),
                 key=lambda k: sha256(f"exp15/uhdm/{k}".encode()).digest())[:24]
    if len(ids) != 24:
        raise ValueError("Insufficient new UHDM IDs")
    records += [dict(dataset="uhdm", group="uhdm", id=key, members=archive[key]) for key in ids]
    pin(SELECTION, dict(design_sha256=digest(DESIGN), dcid_revision=dcid.REVISION,
        uhdm_revision=uhdm.REV, uhdm_archive=uhdm.ARCHIVE, uhdm_archive_bytes=uhdm.ARCHIVE_SIZE,
        records=records, inventory_sha256={g: digest(OUT / "inventories" / (g + ".json")) for g in GROUPS}))
    print("Pinned all 78 sample identities before image acquisition", flush=True)


def fetch():
    locked = json.loads(DESIGN.read_bytes())
    check_files(locked)
    selected = json.loads(SELECTION.read_bytes())
    if selected["design_sha256"] != digest(DESIGN):
        raise ValueError("Acquisition design mismatch")
    rows = []
    for item in selected["records"]:
        files = {}
        for role in ("m", "gt"):
            path = DATA / item["dataset"] / item["group"] / (item["id"] + "_" + role + ".jpg")
            path.parent.mkdir(parents=True, exist_ok=True)
            if item["dataset"] == "dcid":
                entry = item["files"][role]
                if not path.exists():
                    url = f"{dcid.REPO}/resolve/{dcid.REVISION}/{entry['path']}"
                    payload = dcid.request(url, params={"download": "true"}).content
                    if len(payload) != entry["bytes"] or sha256(payload).hexdigest() != entry["sha256"]:
                        raise ValueError("DCID download checksum mismatch")
                    temporary = path.with_suffix(".part")
                    temporary.write_bytes(payload)
                    temporary.replace(path)
                if digest(path) != entry["sha256"]:
                    raise ValueError("DCID cached image changed")
                files[role] = dict(path=path.relative_to(ROOT).as_posix(), sha256=entry["sha256"])
            else:
                member = item["members"]["moire" if role == "m" else "gt"]
                entry = uhdm.fetch_member(path, member)
                files[role] = dict(path=entry["path"], sha256=entry["sha256"])
        rows.append(dict(dataset=item["dataset"], group=item["group"], identity=item["group"]+"/"+item["id"],
                         id=item["id"], files=files))
        if len(rows) % 6 == 0:
            print(f"Verified source pairs {len(rows)}/78", flush=True)
    pin(SOURCES, dict(selection_sha256=digest(SELECTION), rows=rows))


def freeze():
    locked = json.loads(DESIGN.read_bytes())
    check_files(locked)
    sources = json.loads(SOURCES.read_bytes())
    if sources["selection_sha256"] != digest(SELECTION):
        raise ValueError("Source selection differs")
    detector = audit.cv2.ORB_create(nfeatures=450)
    matcher = audit.cv2.BFMatcher(audit.cv2.NORM_HAMMING)
    historical = {}
    for relative, expected in locked["prior_references"].items():
        path = ROOT / relative
        if digest(path) != expected:
            raise ValueError("Historical reference changed")
        with Image.open(path) as im:
            historical[relative] = audit.dcid.scene_signature(im, detector)
    captures, signatures, families, matches, links = [], {}, {}, [], []
    for row in sources["rows"]:
        key = row["dataset"] + "/" + row["identity"]
        sizes = []
        for role, source in row["files"].items():
            path = ROOT / source["path"]
            if digest(path) != source["sha256"]:
                raise ValueError("New source changed")
            with Image.open(path) as im:
                if im.mode != "RGB" or im.getexif().get(274, 1) != 1 or min(im.size) < 512:
                    raise ValueError("Unsupported source geometry or color")
                sizes.append(im.size)
                if role == "gt":
                    signatures[key] = audit.dcid.scene_signature(im, detector)
        if sizes[0] != sizes[1]:
            raise ValueError("Unmatched reference geometry")
        families[key] = key
        captures.append(dict(**row, family=key, size=list(sizes[0]),
                             boxes=audit.dcid.crop_boxes(*sizes[0], row["identity"])))
        for old_id, signature in historical.items():
            reason = audit.dcid.similar_scene(signatures[key], signature, matcher)
            if reason:
                matches.append(dict(new=key, previous=old_id, reason=reason))
        if len(captures) % 12 == 0:
            print(f"Reference overlap screen {len(captures)}/78", flush=True)
    for a, b in combinations(signatures, 2):
        if a.split("/")[0] != b.split("/")[0]:
            continue
        reason = audit.dcid.similar_scene(signatures[a], signatures[b], matcher)
        if reason:
            links.append(dict(a=a, b=b, reason=reason))
            old_family = families[b]
            families = {k: families[a] if f == old_family else f for k, f in families.items()}
    overlapping = {families[m["new"]] for m in matches}
    excluded = []
    for cap in captures:
        key = cap["dataset"]+"/"+cap["identity"]
        cap["family"] = families[key]
        if cap["family"] in overlapping:
            excluded.append(key)
    paths = (DESIGN, SELECTION, SOURCES)
    pin(PROTOCOL, dict(files={p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
        captures=captures, excluded=excluded, matches_to_history=matches, reference_family_links=links,
        historical_references=len(historical)))
    print(f"Locked {len(captures)} captures; {len(excluded)} overlap exclusions; no scores inspected", flush=True)


def verify():
    candidate.verify()
    locked = json.loads(DESIGN.read_bytes())
    check_files(locked)
    spec = json.loads(PROTOCOL.read_bytes())
    check_files(spec)
    return spec


@torch.inference_mode()
def evaluate(cap, model):
    observed, reference = audit.decode(cap)
    views = []
    for label, box in cap["boxes"].items():
        x0, y0, x1, y1 = box
        clean = reference[y0:y1, x0:x1]
        obs = observed[y0:y1, x0:x1]
        masks = audit.dcid.reference_masks(clean)
        outputs = dict(input=obs)
        diagnostics, padding = {}, {}
        for side in (512, 1024):
            outer, pad = audit.context.surrounding_crop(observed, box, side=side)
            margin = (side-256)//2
            region = np.s_[margin:margin+256, margin:margin+256]
            if not np.array_equal(outer[region], obs):
                raise ValueError("Native scoring pixels differ")
            output = audit.context.predict_esdnet(model, outer)
            projected, diagnostic = candidate.chroma_prediction(outer, output)
            outputs[f"esd{side}"] = output[region]
            outputs[f"candidate{side}"] = projected[region]
            diagnostics[str(side)] = diagnostic
            padding[str(side)] = pad
            if side == 512:
                outputs["tone512"] = audit.preserve_tone(outer, output)[region]
                outputs["chroma_s2"] = candidate.previous.predictions(outer)["chroma_s2"][region]
        scores = {name: audit.measure(outputs[name], clean, masks) for name in METHODS}
        views.append(dict(label=label, scores=scores, alignment=audit.dcid.alignment(obs, clean),
                          projection_diagnostics=diagnostics, context_border_padding=padding))
    return dict(dataset=cap["dataset"], group=cap["group"], identity=cap["identity"],
                family=cap["family"], views=views)


def run():
    spec = verify()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = audit.dcid.load_esdnet(device)
    rows = []
    protocol_hash = digest(PROTOCOL)
    kept = [cap for cap in spec["captures"] if cap["dataset"]+"/"+cap["identity"] not in spec["excluded"]]
    for cap in kept:
        cache = OUT / "captures" / cap["dataset"] / (cap["identity"].replace("/", "_")+".json")
        if cache.exists():
            stored = json.loads(cache.read_bytes())
            if stored["protocol_sha256"] != protocol_hash:
                raise ValueError("New-scene cache has a different protocol")
            row = stored["record"]
        else:
            row = evaluate(cap, model)
            write_json(cache, dict(protocol_sha256=protocol_hash, record=row))
        rows.append(row)
        if len(rows) % 6 == 0 or len(rows) == len(kept):
            print(f"New-scene confirmation {len(rows)}/{len(kept)}", flush=True)
    summary, criteria = {}, {}
    for domain in ("dcid", "uhdm"):
        chosen = [r for r in rows if r["dataset"] == domain]
        stats = {m: audit.pooled(chosen, m, METHODS, PAIRS) for m in audit.METRICS}
        stats["aligned_psnr"] = audit.pooled(chosen, "psnr", METHODS, PAIRS, aligned=True)
        summary[domain] = stats
        counts = Counter(r["group"] for r in chosen)
        sufficient = (all(counts[g] >= 4 for g in GROUPS) if domain == "dcid"
                      else len({r["family"] for r in chosen}) >= 18)
        criteria[domain] = dict(sufficient_samples=sufficient,
            psnr=stats["psnr"]["differences"]["candidate512_vs_input"]["ci95"][0] > 0.20,
            simple_control=stats["psnr"]["differences"]["candidate512_vs_chroma_s2"]["ci95"][0] > 0,
            texture=stats["texture_psnr"]["differences"]["candidate512_vs_input"]["ci95"][0] >= -0.05,
            ssim=stats["ssim"]["differences"]["candidate512_vs_input"]["ci95"][0] >= -0.002)
    write_json(OUT / "confirmation.json", dict(protocol_sha256=protocol_hash, design_sha256=digest(DESIGN),
        device=device, summary=summary, criteria=criteria, all_pass=all(all(c.values()) for c in criteria.values()),
        inference_seconds_note="No benchmark latency claim", rows=rows))
    print(json.dumps(criteria), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("design", "select", "fetch", "freeze", "run"))
    audit.cv2.setNumThreads(1)
    globals()[parser.parse_args().action]()
