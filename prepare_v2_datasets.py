"""Download a second, strictly disjoint 30-scene external confirmation set (Urban100 + BSD100)."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path

from PIL import Image
from prepare_paper_datasets import (
    OUT as EXT_V1,
    RAW_BASE,
    ROOT,
    dhash64,
    download_one,
    existing_fingerprints,
    file_sha256,
    hamming,
    is_color_rgb,
)

OUT = ROOT / "data/external_v2"


def all_prior_fingerprints():
    seen_sha, seen_dhash = existing_fingerprints()
    for p in EXT_V1.rglob("*.png"):
        try:
            seen_sha.add(file_sha256(p))
            seen_dhash.append((p.name, dhash64(p)))
        except Exception:
            continue
    return seen_sha, seen_dhash


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Use indices strictly disjoint from prepare_paper_datasets.py (which used Urban 1,5,9..93 and BSD odd 1,3..99)
    jobs = []
    for idx in range(2, 100, 3):  # 33 Urban100 candidates (skipping 1,5,9.. where idx%4==1)
        if idx % 4 == 1:
            continue
        url = f"{RAW_BASE}/Urban100/image_SRF_2/img_{idx:03d}_SRF_2_HR.png"
        jobs.append(("Urban100", f"urban_{idx:03d}.png", url, OUT / "Urban100" / f"urban_{idx:03d}.png"))
    for idx in range(2, 101, 2):  # 50 even-indexed BSD100 candidates
        url = f"{RAW_BASE}/BSD100/image_SRF_2/img_{idx:03d}_SRF_2_HR.png"
        jobs.append(("BSD100", f"bsd_{idx:03d}.png", url, OUT / "BSD100" / f"bsd_{idx:03d}.png"))

    print(f"Fetching {len(jobs)} V2 candidate images...", flush=True)
    downloaded = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(download_one, url, dest): (ds, name, url, dest) for ds, name, url, dest in jobs}
        for fut in as_completed(futs):
            ds, name, url, dest = futs[fut]
            try:
                path, _ = fut.result()
                downloaded.append((ds, name, url, path))
            except Exception as exc:
                print(f"SKIP {ds}/{name}: {exc}", flush=True)

    downloaded.sort(key=lambda x: (x[0], x[1]))
    seen_sha, seen_dhash = all_prior_fingerprints()
    accepted = {"Urban100": [], "BSD100": []}
    rejected = 0

    for ds, name, url, path in downloaded:
        if not is_color_rgb(path):
            rejected += 1
            continue
        h = file_sha256(path)
        dh = dhash64(path)
        if h in seen_sha or any(hamming(dh, old_dh) <= 6 for _, old_dh in seen_dhash):
            rejected += 1
            continue
        with Image.open(path) as im:
            w, h_px = im.size
        seen_sha.add(h)
        seen_dhash.append((name, dh))
        accepted[ds].append(dict(
            dataset=ds, name=name, path=path.relative_to(ROOT).as_posix(),
            url=url, width=w, height=h_px, sha256=h, dhash64=f"{dh:016x}",
        ))

    print("V2 Accepted:", {k: len(v) for k, v in accepted.items()}, "Rejected:", rejected, flush=True)
    if len(accepted["Urban100"]) < 15 or len(accepted["BSD100"]) < 15:
        raise RuntimeError(f"Insufficient V2 scenes: { {k: len(v) for k, v in accepted.items()} }")

    confirm_v2 = accepted["Urban100"][:15] + accepted["BSD100"][:15]
    manifest = dict(
        source_repo="https://github.com/jbhuang0604/SelfExSR",
        dedup_rule="Exact SHA-256 + 64-bit dHash<=6 disjoint from ALL prior sets INCLUDING external_benchmarks V1",
        count=len(confirm_v2),
        scenes=confirm_v2,
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Saved V2 manifest:", OUT / "manifest.json", "count=", len(confirm_v2), flush=True)


if __name__ == "__main__":
    main()
