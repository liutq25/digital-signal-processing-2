"""Pin a new UHDM test sample and verify its separation from every earlier split."""
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from fetch_paired_moire import ARCHIVE, DATA as BENCHMARK, digest, fetch_member, pin, uhdm_directory
from prepare_moire_ablation import DATA as PREVIOUS, ROOT, duplicate, identity


DATA = ROOT / "data/moire_strength"
OUT = ROOT / "results/moire_strength"
DESIGN = DATA / "design.json"
PLAN = json.loads(DESIGN.read_bytes())
OLD_SPLITS = PREVIOUS / "uhdm.json"


def fetch_pair(folder, catalog, key):
    return {role: fetch_member(folder / f"{key}_{role}.jpg", item)
            for role, item in catalog[key].items()}


def fresh_test():
    manifest = DATA / "test_manifest.json"
    if manifest.exists():
        info = json.loads(manifest.read_bytes())
        if (info["design_sha256"] != digest(DESIGN) or info["previous_sha256"] != digest(OLD_SPLITS)
                or info["order_sha256"] != digest(DATA / "candidate_order.json")):
            raise ValueError("Test selection provenance changed")
        return info
    splits = json.loads(OLD_SPLITS.read_bytes())["splits"]
    previous_order = json.loads((PREVIOUS / "candidate_order.json").read_bytes())
    exclude = set(previous_order["excluded_prior_test_ids"]) | set(splits["test"])
    catalog = uhdm_directory()
    rank = lambda key: sha256(f"{PLAN['rank_salt']}|{key}".encode()).digest()
    candidates = sorted(catalog.keys() - exclude, key=rank)
    order_file = DATA / "candidate_order.json"
    pin(order_file, dict(archive=ARCHIVE, excluded_ids=sorted(exclude), candidates=candidates,
                         design_sha256=digest(DESIGN), previous_sha256=digest(OLD_SPLITS)))
    seen = {}
    hashes = set()
    for stage, records in splits.items():
        for key, pair in records.items():
            seen[f"{stage}/{key}"] = pair["reference_identity"]
            hashes.update(pair[r]["sha256"] for r in ("gt", "moire"))
    old = json.loads((BENCHMARK / "uhdm/manifest.json").read_bytes())["pairs"]
    for key, pair in old.items():
        seen["older/"+key] = identity(ROOT / pair["gt"]["path"])
        hashes.update(pair[r]["sha256"] for r in ("gt", "moire"))
    for key in ("0000", "0001", "0002"):
        seen["initial/"+key] = identity(ROOT / f"data/uhdm_screen_test/{key}_gt.jpg")
        hashes.update(digest(ROOT / f"data/uhdm_screen_test/{key}_{r}.jpg") for r in ("gt", "moire"))
    folder = DATA / "originals"
    folder.mkdir(exist_ok=True, parents=True)
    chosen, rejected = {}, []
    start = 0
    target = PLAN["test_count"]
    while len(chosen) < target:
        keys = candidates[start:start + target - len(chosen)]
        if not keys:
            raise ValueError("Insufficient independent test scenes")
        start += len(keys)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(fetch_pair, folder, catalog, key) for key in keys]
            for key, job in zip(keys, futures):
                pair = job.result()
                fp = identity(ROOT / pair["gt"]["path"])
                conflict = duplicate(fp, seen)
                file_hashes = {pair[r]["sha256"] for r in ("gt", "moire")}
                if conflict or len(file_hashes) != 2 or file_hashes & hashes or pair["gt"]["dimensions"] != pair["moire"]["dimensions"]:
                    rejected.append(dict(id=key, reason=conflict or "duplicate bytes or unequal geometry"))
                    continue
                chosen[key] = dict(**pair, reference_identity=fp)
                seen["fresh/"+key] = fp
                hashes.update(file_hashes)
                if len(chosen) % 6 == 0:
                    print("Verified fresh test pairs", len(chosen), "/", target, flush=True)
    info = dict(design_sha256=digest(DESIGN), previous_sha256=digest(OLD_SPLITS),
                order_sha256=digest(order_file), archive=ARCHIVE, pairs=chosen, rejected=rejected)
    pin(manifest, info)
    return info


if __name__ == "__main__":
    data = fresh_test()
    print("Independent test set locked:", len(data["pairs"]), "pairs", flush=True)
