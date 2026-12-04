"""Select and verify a small, device-stratified sample from the authors' DCID test release."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from time import sleep

from PIL import Image
import requests

from fetch_paired_moire import digest, pin


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper_v3/results/exp10"
DATA = ROOT / "data/exp10_dcid"
SELECTION = OUT / "selection.json"
REVISION = "51c674aa3f71c4cbbddb5cfcba9fbe3536eb0722"
REPO = "https://huggingface.co/datasets/Mrduckk/DCID"
API = REPO.replace(".co/datasets/", ".co/api/datasets/")
PHONES = {"iphone": "iPhone 14 Pro", "p40": "Huawei P40", "xiaomi": "Xiaomi 14"}
GROUPS = tuple(f"{phone}_{number}" for phone in PHONES for number in (1, 2))
N_PER_GROUP = 12


def request(url, **kwargs):
    params = kwargs.pop("params", {})
    for attempt in range(6):
        try:
            query = {**params, "exp10_retry": attempt} if attempt and params else params
            response = requests.get(url, params=query, timeout=(15, 45), **kwargs)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 5:
                raise
            sleep(1 + attempt)


def directory(group):
    url = f"{API}/tree/{REVISION}/test/{group}?limit=1000"
    pairs = {}
    while url:
        response = request(url)
        for entry in response.json():
            match = re.fullmatch(rf"test/{group}/(\d{{4}})_(m|gt)\.jpg", entry["path"])
            if not match:
                continue
            key, role = match.groups()
            lfs = entry["lfs"]
            if lfs["size"] != entry["size"] or not re.fullmatch(r"[0-9a-f]{64}", lfs["oid"]):
                raise ValueError(f"Invalid release checksum for {entry['path']}")
            pairs.setdefault(key, {})[role] = dict(path=entry["path"], bytes=entry["size"], sha256=lfs["oid"])
        url = response.links.get("next", {}).get("url")
    if not pairs or any(set(roles) != {"m", "gt"} for roles in pairs.values()):
        raise ValueError(f"Incomplete DCID directory {group}")
    return pairs


def select():
    used_ids, selected, counts = set(), [], {}
    for group in GROUPS:
        pairs = directory(group)
        counts[group] = len(pairs)
        ranked = sorted(set(pairs) - used_ids, key=lambda k: sha256(f"exp10/dcid/{group}/{k}".encode()).digest())
        if len(ranked) < N_PER_GROUP:
            raise ValueError(f"Insufficient unused capture IDs for {group}")
        for key in ranked[:N_PER_GROUP]:
            used_ids.add(key)
            selected.append(dict(group=group, id=key, files=pairs[key]))
    manifest = dict(source=REPO, revision=REVISION, phones=PHONES, eligible=counts,
                    reserved=[f"{phone}_3" for phone in PHONES], samples=selected)
    pin(SELECTION, manifest)
    return manifest


def fetch_file(file):
    path = DATA / file["path"]
    if path.exists():
        if path.stat().st_size != file["bytes"] or digest(path) != file["sha256"]:
            raise ValueError(f"Existing DCID file differs from release: {path}")
        return
    url = f"{REPO}/resolve/{REVISION}/{file['path']}"
    payload = request(url, params={"download": "true"}).content
    if len(payload) != file["bytes"] or sha256(payload).hexdigest() != file["sha256"]:
        raise ValueError(f"Release size or SHA-256 mismatch: {file['path']}")
    with Image.open(BytesIO(payload)) as im:
        if im.format != "JPEG" or min(im.size) < 512:
            raise ValueError(f"Unexpected DCID image: {file['path']}")
        im.verify()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".jpg.part")
    temporary.write_bytes(payload)
    temporary.replace(path)


def fetch_pair(row):
    for file in row["files"].values():
        fetch_file(file)
    sizes = []
    for role in ("m", "gt"):
        with Image.open(DATA / row["files"][role]["path"]) as im:
            sizes.append(im.size)
    if sizes[0] != sizes[1]:
        raise ValueError(f"Unmatched input and target geometry: {row['group']}/{row['id']}: {sizes}")
    return sizes[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "fetch"))
    action = parser.parse_args().action
    if action == "select":
        manifest = select()
        total = sum(file["bytes"] for row in manifest["samples"] for file in row["files"].values())
        print(f"Pinned {len(manifest['samples'])} captures, {total / 2**20:.1f} MiB", flush=True)
        return
    manifest = json.loads(SELECTION.read_bytes())
    if manifest["revision"] != REVISION:
        raise ValueError("Unexpected release revision")
    rows = manifest["samples"]
    print("First paired JPEG dimensions:", fetch_pair(rows[0]), flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for index, _ in enumerate(pool.map(fetch_pair, rows[1:]), start=2):
            if index % N_PER_GROUP == 0:
                print(f"Verified {index}/{len(rows)} pairs", flush=True)


if __name__ == "__main__":
    main()
