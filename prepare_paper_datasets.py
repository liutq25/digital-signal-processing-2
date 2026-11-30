"""Download and deduplicate standard public benchmarks (Urban100, BSD100, Set14) for generalization tests."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import time
import urllib.request

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data/external_benchmarks"
RAW_BASE = "https://raw.githubusercontent.com/jbhuang0604/SelfExSR/master/data"


def file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash64(path: Path) -> int:
    with Image.open(path) as im:
        gray = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (gray[:, 1:] > gray[:, :-1]).ravel()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def existing_fingerprints():
    """Collect SHA-256 and perceptual dHash of all prior images to prevent leakage."""
    seen_sha = set()
    seen_dhash = []
    folders = [ROOT / "data/test_clean", ROOT / "data/final_kodak"]
    for p in list(ROOT.glob("*.png")) + [q for d in folders if d.exists() for q in d.glob("*") if q.is_file()]:
        try:
            seen_sha.add(file_sha256(p))
            seen_dhash.append((p.name, dhash64(p)))
        except Exception:
            continue
    return seen_sha, seen_dhash


def download_one(url: str, dest: Path, retries: int = 3):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return dest, True
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(1 << 18)
                    if not chunk:
                        break
                    out.write(chunk)
            with Image.open(tmp) as im:
                im.verify()
            tmp.replace(dest)
            return dest, False
        except Exception as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
            time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {url}: {last_err}")


def is_color_rgb(path: Path) -> bool:
    with Image.open(path) as im:
        if im.mode not in ("RGB", "RGBA"):
            return False
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)
        if min(arr.shape[:2]) < 128:
            return False
        chroma = np.std(arr - arr.mean(axis=2, keepdims=True))
        return float(chroma) > 3.0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    # Deterministic candidate indices across Urban100 (24), BSD100 (36), Set14 (14)
    for idx in range(1, 97, 4):  # 24 Urban100 scenes
        url = f"{RAW_BASE}/Urban100/image_SRF_2/img_{idx:03d}_SRF_2_HR.png"
        jobs.append(("Urban100", f"urban_{idx:03d}.png", url, OUT / "Urban100" / f"urban_{idx:03d}.png"))
    for idx in range(1, 101, 2):  # 50 BSD100 candidates (we will filter out any CBSD68 overlap)
        url = f"{RAW_BASE}/BSD100/image_SRF_2/img_{idx:03d}_SRF_2_HR.png"
        jobs.append(("BSD100", f"bsd_{idx:03d}.png", url, OUT / "BSD100" / f"bsd_{idx:03d}.png"))
    for idx in range(1, 15):  # All 14 Set14 images
        url = f"{RAW_BASE}/Set14/image_SRF_2/img_{idx:03d}_SRF_2_HR.png"
        jobs.append(("Set14", f"set14_{idx:03d}.png", url, OUT / "Set14" / f"set14_{idx:03d}.png"))

    print(f"Downloading up to {len(jobs)} public benchmark images...", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(download_one, url, dest): (ds, name, url, dest) for ds, name, url, dest in jobs}
        for fut in as_completed(futs):
            ds, name, url, dest = futs[fut]
            try:
                path, cached = fut.result()
                results.append((ds, name, url, path))
            except Exception as exc:
                print(f"SKIP {ds}/{name}: {exc}", flush=True)

    results.sort(key=lambda x: (x[0], x[1]))
    seen_sha, seen_dhash = existing_fingerprints()
    accepted = {"Urban100": [], "BSD100": [], "Set14": []}
    rejected = []

    for ds, name, url, path in results:
        if not is_color_rgb(path):
            rejected.append(dict(dataset=ds, name=name, reason="grayscale_or_too_small"))
            continue
        digest = file_sha256(path)
        dh = dhash64(path)
        if digest in seen_sha:
            rejected.append(dict(dataset=ds, name=name, reason="exact_sha256_overlap"))
            continue
        near = [old_name for old_name, old_dh in seen_dhash if hamming(dh, old_dh) <= 6]
        if near:
            rejected.append(dict(dataset=ds, name=name, reason=f"perceptual_dhash_overlap:{near[0]}"))
            continue
        with Image.open(path) as im:
            w, h = im.size
        seen_sha.add(digest)
        seen_dhash.append((name, dh))
        accepted[ds].append(dict(
            dataset=ds,
            name=name,
            path=path.relative_to(ROOT).as_posix(),
            url=url,
            width=w,
            height=h,
            sha256=digest,
            dhash64=f"{dh:016x}",
        ))

    for ds, rows in accepted.items():
        print(f"Accepted {ds}: {len(rows)} unique color scenes", flush=True)
    print(f"Rejected overlaps/grayscale: {len(rejected)}", flush=True)

    # Fixed disjoint split:
    # - dev: 4 Urban100 + 4 BSD100 (8 scenes for algorithm tuning/diagnostics)
    # - confirm (30 unseen multi-domain scenes): 12 Urban100 + 12 BSD100 + 6 Set14
    # - texture_stress: 6 remaining Urban100 architectural facades (unseen negative controls)
    if len(accepted["Urban100"]) < 22 or len(accepted["BSD100"]) < 16 or len(accepted["Set14"]) < 6:
        raise RuntimeError(
            f"Insufficient accepted scenes: Urban100={len(accepted['Urban100'])}, "
            f"BSD100={len(accepted['BSD100'])}, Set14={len(accepted['Set14'])}"
        )

    splits = {
        "dev": accepted["Urban100"][:4] + accepted["BSD100"][:4],
        "confirm": accepted["Urban100"][4:16] + accepted["BSD100"][4:16] + accepted["Set14"][:6],
        "urban_negative_controls": accepted["Urban100"][16:22],
    }
    manifest = dict(
        source_repo="https://github.com/jbhuang0604/SelfExSR",
        dedup_rule="Exact SHA-256 + 64-bit dHash Hamming<=6 against all prior test_clean, final_kodak, and root PNGs",
        counts={k: len(v) for k, v in splits.items()},
        splits=splits,
        rejected_count=len(rejected),
        rejected_sample=rejected[:20],
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Saved manifest:", OUT / "manifest.json", manifest["counts"], flush=True)


if __name__ == "__main__":
    main()
