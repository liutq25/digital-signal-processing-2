"""Evaluate one official 512px RIFLE pair per exact-reference group."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import PurePosixPath
import re

import cv2

from fetch_paired_moire import digest, pin, write_json
from paper_v3.experiments.stripe_gallery_bricker import HF, ROOT, process, request


OUT = ROOT / "results/my_stripe_collection/rifle"
REPO = "Laborrrrrrrr/RIFLE"
REV = "7e58aa9f234cddc88ac17a0867dd4e56ebb725c4"
SEED = "stripe-gallery-rifle-v1"


def tree(path):
    url = f"{HF}/api/datasets/{REPO}/tree/{REV}/{path}?limit=1000"
    while url:
        response = request(url)
        for item in response.json():
            if item["type"] == "file":
                yield item
        url = response.links.get("next", {}).get("url")


def entry(item):
    path = item["path"]
    return dict(path=path, bytes=item["size"], sha256=item["lfs"]["oid"],
                url=f"{HF}/datasets/{REPO}/resolve/{REV}/{path}")


def rank(key):
    return sha256(f"{SEED}/{key}".encode()).digest()


def register():
    parents = {PurePosixPath(item["path"]).stem: item["lfs"]["oid"] for item in tree("4K/gt")}
    inputs = {PurePosixPath(item["path"]).stem: entry(item) for item in tree("test_512/lq")}
    targets = {PurePosixPath(item["path"]).stem: entry(item) for item in tree("test_512/gt")}
    if len(inputs) != 424 or inputs.keys() != targets.keys():
        raise ValueError("Unexpected pair inventory in the fixed RIFLE version")
    clusters = defaultdict(list)
    for case in inputs:
        match = re.fullmatch(r"(.+)_y\d+_x\d+_\d+", case)
        if match is None or match[1] not in parents:
            raise ValueError(f"No 4K reference for {case}")
        clusters[parents[match[1]]].append((case, match[1]))
    if len(clusters) != 84:
        raise ValueError("Unexpected number of distinct 4K reference files")
    records = []
    for key in sorted(clusters, key=rank)[:40]:
        case, photo = min(clusters[key], key=lambda item: rank(item[0]))
        records.append(dict(case=case, scene=photo, parent_reference_sha256=key,
                            files=dict(input=inputs[case], reference=targets[case])))
    pin(OUT / "sources.json", dict(repo=REPO, revision=REV, seed=SEED,
        split="test_512", unique_reference_files=len(clusters),
        selection="Group patches by their 4K reference SHA-256. Rank groups and patches by the fixed hash.",
        rows=records))
    return records


if __name__ == "__main__":
    output = OUT / "results.json"
    if output.exists():
        from paper_v3.experiments.stripe_gallery_render import verify_real
        verify_real("rifle")
        print("Verified existing 40 RIFLE cases.")
        raise SystemExit(0)
    cv2.setNumThreads(1)
    records = register()
    rows = []
    evaluate = partial(process, out=OUT)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, row in enumerate(pool.map(evaluate, records), 1):
            rows.append(row)
            print(f'{i:02}/40 {row["case"]} {row["gain"]:+.2f} dB {row["diagnostic"]["reason"]}', flush=True)
    write_json(output, dict(sources_sha256=digest(OUT / "sources.json"),
                           estimator_sha256=digest(ROOT / "real_sensor_artifacts.py"), rows=rows))
