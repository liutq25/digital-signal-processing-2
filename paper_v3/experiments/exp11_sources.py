"""Materialize the previously reserved device groups and video sequences for a single frozen transfer test."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json

from paper_v3.experiments import exp10_dcid_data as dcid
from paper_v3.experiments import exp10_vdmoire_data as vd
from fetch_paired_moire import digest, fetch_member, pin


ROOT = dcid.ROOT
OUT = ROOT / "paper_v3/results/exp11"
SELECTION = OUT / "selection.json"
MANIFEST = OUT / "sources.json"


def select():
    old_dcid = json.loads(dcid.SELECTION.read_bytes())
    used = {r["id"] for r in old_dcid["samples"]}
    photos = []
    for group in old_dcid["reserved"]:
        table = dcid.directory(group)
        ranked = sorted(table.keys() - used, key=lambda k: sha256(f"exp11/{group}/{k}".encode()).digest())
        if len(ranked) < 16:
            raise ValueError(f"Insufficient untouched IDs in {group}")
        for key in ranked[:16]:
            used.add(key)
            photos.append(dict(group=group, id=key, files=table[key]))
    old_vd = json.loads(vd.SELECTION.read_bytes())
    clips = []
    for group in vd.ARCHIVES:
        table, checksum = vd.directory(group)
        if checksum != old_vd["archives"][group]["directory_tail_sha256"]:
            raise ValueError("Changed VDMoiré archive")
        for seq in old_vd["reserved"]:
            clips.append(dict(group=group, id=seq, members=table[seq]))
    pin(SELECTION, dict(dcid=photos, vdmoire=clips, dcid_revision=dcid.REVISION,
                        development_lock_sha256=digest(OUT/"development.json")))


def fetch_one(job):
    name, row = job
    group, identity = row["group"], row["id"]
    if name == "dcid":
        dcid.fetch_pair(row)
        files = {role: {"path": (dcid.DATA/rec["path"]).relative_to(ROOT).as_posix(), "sha256": rec["sha256"]}
                 for role, rec in row["files"].items()}
    else:
        files = {}
        for role, member in row["members"].items():
            path = vd.DATA/group/f"{identity}_{vd.FRAME}_{role}.jpg"
            info = fetch_member(path, member, vd.url(group), vd.ARCHIVES[group][1])
            files[{"source": "m", "target": "gt"}[role]] = {"path": info["path"], "sha256": info["sha256"]}
    return dict(dataset=name, identity=group+"/"+identity, group=group, id=identity, files=files)


def fetch():
    if not (OUT/"development.json").is_file():
        raise ValueError("Freeze a development cutoff before accessing reserved data")
    if not SELECTION.is_file():
        select()
    spec = json.loads(SELECTION.read_bytes())
    if spec["development_lock_sha256"] != digest(OUT/"development.json"):
        raise ValueError("Cutoff differs from the selection lock")
    for group in vd.ARCHIVES:
        (vd.DATA/group).mkdir(parents=True, exist_ok=True)
    jobs = [(name, r) for name in ("dcid", "vdmoire") for r in spec[name]]
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(fetch_one, jobs):
            rows.append(row)
            if len(rows) % 12 == 0:
                print(f"Verified {len(rows)}/{len(jobs)} reserved captures", flush=True)
    pin(MANIFEST, dict(selection_sha256=digest(SELECTION), rows=rows))


if __name__ == "__main__":
    fetch()
