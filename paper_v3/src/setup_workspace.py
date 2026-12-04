"""Initialize isolated paper_v3 workspace, hardware provenance, and leakage-free dataset manifests.

Strictly read-only with respect to root workspace files and datasets.
Builds deterministic splits with pixel-level SHA-256 and perceptual dHash deduplication:
  1. train_scenes (N=120): D:/hymenoptera_data/train + data/test_clean (disjoint from all eval splits)
  2. val_scenes (N=20): D:/hymenoptera_data/val (hyperparameter & threshold calibration only)
  3. eval_v2_256 (N=30): Exact 30 unseen V2 scenes from data/external_v2/manifest.json
  4. eval_multiscale_1024 (N=30): Clean >=1080p scenes from data/paired_moire/uhdm & data/uhdm_screen_test
     supporting strictly scene-paired 256x256, 512x512, and 1024x1024 resolution scaling
  5. eval_colored_periodic_controls (N=30): Held-out natural/architectural/UI patches exhibiting BOTH
     strong spectral periodicity (FFT peak-to-median > 5.5) AND chromaticity (chroma_ratio >= 0.10),
     stress-testing subspace gating beyond the trivial achromatic gate.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import scipy
import skimage
import torch
from PIL import Image
from scipy.ndimage import maximum_filter, median_filter

V3_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V3_ROOT.parent


def ensure_dirs() -> dict[str, str]:
    subdirs = ["src", "experiments", "results", "figures", "manuscript", "checkpoints", "tests", "logs"]
    created = {}
    for s in subdirs:
        p = V3_ROOT / s
        p.mkdir(parents=True, exist_ok=True)
        created[s] = str(p)
    return created


def compute_dhash(im: Image.Image, hash_size: int = 8) -> str:
    gray = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.ravel())
    return f"{int(bits, 2):016x}"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def measure_chromatic_periodicity(rgb_256: np.ndarray) -> dict[str, float]:
    """Measure strongest spectral peak ratio and its chromatic energy fraction on a 256x256 patch."""
    h, w, _ = rgb_256.shape
    yy, xx = np.mgrid[:h, :w]
    y, x = yy.ravel() / h - 0.5, xx.ravel() / w - 0.5
    plane = np.column_stack([np.ones(h * w), x, y])
    win2d = np.outer(np.hanning(h), np.hanning(w))
    weights = win2d.ravel()
    flat = rgb_256.reshape(-1, 3).astype(np.float64)
    trend = np.linalg.solve(plane.T @ (weights[:, None] * plane), plane.T @ (weights[:, None] * flat))
    detrended = (flat - plane @ trend).reshape(h, w, 3)

    spec = np.fft.fft2(detrended * win2d[:, :, None], axes=(0, 1))
    amp = np.abs(spec).mean(axis=2)
    med = median_filter(amp, size=9, mode="wrap") + 1e-10
    ratio = amp / med

    fy = np.fft.fftfreq(h) * h
    fx = np.fft.fftfreq(w) * w
    ky, kx = np.meshgrid(fy, fx, indexing="ij")
    allowed = (np.hypot(ky, kx) > 6.0) & ((ky > 0) | ((ky == 0) & (kx > 0)))
    peaks_mask = allowed & (amp == maximum_filter(amp, size=3, mode="wrap"))
    coords = np.argwhere(peaks_mask)
    if len(coords) == 0:
        return dict(peak_ratio=0.0, chroma_ratio=0.0, chroma_mse=0.0, rank2_ratio=0.0, cone_viol=0.0)

    best_idx = max(coords, key=lambda ij: ratio[ij[0], ij[1]])
    iy, ix = int(best_idx[0]), int(best_idx[1])
    pk_ratio = float(ratio[iy, ix])

    ph = 2.0 * np.pi * (fy[iy] * y + fx[ix] * x)
    b_mat = np.column_stack([plane, np.cos(ph), np.sin(ph)])
    gram = b_mat.T @ (weights[:, None] * b_mat) + 1e-10 * np.eye(5)
    coeff = np.linalg.solve(gram, b_mat.T @ (weights[:, None] * flat))
    c_pair = coeff[3:5]  # 2x3
    wave = b_mat[:, 3:5] @ c_pair
    tot_mse = float(np.mean(wave ** 2))
    chroma = wave - wave.mean(axis=1, keepdims=True)
    ch_mse = float(np.mean(chroma ** 2))
    ch_ratio = float(ch_mse / (tot_mse + 1e-12))

    _, sv, vt = np.linalg.svd(c_pair, full_matrices=False)
    r2 = float(sv[1] / (sv[0] + 1e-12))
    v1 = vt[0]
    cone_pos = float(np.linalg.norm(np.maximum(0.0, -v1)))
    cone_neg = float(np.linalg.norm(np.maximum(0.0, v1)))
    cone_viol = min(cone_pos, cone_neg)
    return dict(
        peak_ratio=round(pk_ratio, 4),
        chroma_ratio=round(ch_ratio, 4),
        chroma_mse=round(ch_mse, 6),
        rank2_ratio=round(r2, 4),
        cone_viol=round(cone_viol, 4),
        ky=float(fy[iy]),
        kx=float(fx[ix]),
    )


def build_manifests() -> tuple[dict, dict]:
    t0 = time.perf_counter()
    dirs = ensure_dirs()

    env_info = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "os": platform.platform(),
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "pytorch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_vram_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 2)
        if torch.cuda.is_available()
        else 0.0,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "skimage_version": skimage.__version__,
        "opencv_version": cv2.__version__,
        "directories": dirs,
    }

    seen_sha: set[str] = set()
    seen_dhash: set[str] = set()

    # 1. Load V2 30 unseen scenes first to protect them from any train/val overlap
    v2_man = json.loads((REPO_ROOT / "data/external_v2/manifest.json").read_text(encoding="utf-8"))
    eval_v2_256 = []
    for i, r in enumerate(v2_man["scenes"]):
        p = REPO_ROOT / r["path"]
        sha = file_sha256(p)
        with Image.open(p) as im:
            dh = compute_dhash(im)
            w, h = im.size
        seen_sha.add(sha)
        seen_dhash.add(dh)
        eval_v2_256.append({
            "id": r.get("id", r.get("name", f"v2_{i:02d}")),
            "rel_path": r["path"].replace("\\", "/"),
            "width": w,
            "height": h,
            "sha256": sha,
            "dhash": dh,
        })

    # 2. Multi-scale >=1080p paired clean scenes (N=30)
    ms_candidates = sorted((REPO_ROOT / "data/uhdm_screen_test").glob("*_gt.jpg")) + sorted(
        (REPO_ROOT / "data/paired_moire/uhdm").glob("*_gt.jpg")
    )
    eval_multiscale_1024 = []
    for p in ms_candidates:
        if len(eval_multiscale_1024) >= 30:
            break
        sha = file_sha256(p)
        with Image.open(p) as im:
            w, h = im.size
            if min(w, h) < 1024:
                continue
            dh = compute_dhash(im)
        if sha in seen_sha or dh in seen_dhash:
            continue
        seen_sha.add(sha)
        seen_dhash.add(dh)
        moire_p = p.with_name(p.name.replace("_gt.", "_moire."))
        eval_multiscale_1024.append({
            "id": f"ms_{len(eval_multiscale_1024):02d}_{p.stem}",
            "rel_path": str(p.relative_to(REPO_ROOT)).replace("\\", "/"),
            "paired_moire_rel_path": str(moire_p.relative_to(REPO_ROOT)).replace("\\", "/") if moire_p.exists() else None,
            "width": w,
            "height": h,
            "sha256": sha,
            "dhash": dh,
        })

    # 3. Colored Periodic Texture Negative-Control Benchmark (N=30)
    # Scan Urban100 (V1 & V2), Kodak, Set14, BSD100, and Enrico clean GT for high-periodicity colored patches
    pool_paths: list[Path] = []
    for folder in [
        REPO_ROOT / "data/external_benchmarks/Urban100",
        REPO_ROOT / "data/external_v2/Urban100",
        REPO_ROOT / "data/final_kodak",
        REPO_ROOT / "data/paired_moire/enrico_patterns",
        REPO_ROOT / "data/external_benchmarks/Set14",
        REPO_ROOT / "data/external_benchmarks/BSD100",
    ]:
        if folder.exists():
            for p in sorted(folder.glob("*.*")):
                if p.suffix.lower() in {".png", ".jpg", ".jpeg"} and "_moire" not in p.name.lower():
                    pool_paths.append(p)

    scored_controls = []
    used_ctrl_sha: set[str] = set()
    for p in pool_paths:
        sha = file_sha256(p)
        if sha in used_ctrl_sha:
            continue
        used_ctrl_sha.add(sha)
        with Image.open(p) as im:
            rgb_im = im.convert("RGB")
            w, h = rgb_im.size
            if min(w, h) < 256:
                continue
            # Check up to 3 deterministic 256x256 crops (center, top-left, bottom-right) to find strong colored periodic structure
            crops = [
                ("center", (w - 256) // 2, (h - 256) // 2),
                ("tl", (w - 256) // 4, (h - 256) // 4),
                ("br", 3 * (w - 256) // 4, 3 * (h - 256) // 4),
            ]
            best_crop = None
            for tag, x0, y0 in crops:
                patch = np.asarray(rgb_im.crop((x0, y0, x0 + 256, y0 + 256)), dtype=np.float32) / 255.0
                m = measure_chromatic_periodicity(patch)
                if m["peak_ratio"] >= 5.5 and m["chroma_ratio"] >= 0.10 and m["chroma_mse"] >= 1.5e-4:
                    score = m["peak_ratio"] * np.sqrt(m["chroma_ratio"])
                    if best_crop is None or score > best_crop["score"]:
                        best_crop = {
                            "id": f"ctrl_{p.parent.name}_{p.stem}_{tag}",
                            "rel_path": str(p.relative_to(REPO_ROOT)).replace("\\", "/"),
                            "crop_box": [int(x0), int(y0), int(x0 + 256), int(y0 + 256)],
                            "sha256": sha,
                            "score": round(float(score), 4),
                            **m,
                        }
            if best_crop is not None:
                scored_controls.append(best_crop)

    scored_controls.sort(key=lambda d: d["score"], reverse=True)
    eval_colored_controls = scored_controls[:30]
    for c in eval_colored_controls:
        seen_sha.add(c["sha256"])

    # 4. Validation split (N=20) from D:/hymenoptera_data/val
    val_scenes = []
    hym_val = Path("D:/hymenoptera_data/val")
    if hym_val.exists():
        for p in sorted(hym_val.rglob("*.*")):
            if len(val_scenes) >= 20:
                break
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            sha = file_sha256(p)
            if sha in seen_sha:
                continue
            with Image.open(p) as im:
                w, h = im.size
                if min(w, h) < 256:
                    continue
                dh = compute_dhash(im)
            if dh in seen_dhash:
                continue
            seen_sha.add(sha)
            seen_dhash.add(dh)
            val_scenes.append({
                "id": f"val_{len(val_scenes):02d}_{p.stem}",
                "abs_path": str(p).replace("\\", "/"),
                "width": w,
                "height": h,
                "sha256": sha,
                "dhash": dh,
            })

    # 5. Training split (N=120) from D:/hymenoptera_data/train + data/test_clean
    train_scenes = []
    train_sources = []
    hym_train = Path("D:/hymenoptera_data/train")
    if hym_train.exists():
        train_sources.extend(sorted(hym_train.rglob("*.*")))
    if (REPO_ROOT / "data/test_clean").exists():
        train_sources.extend(sorted((REPO_ROOT / "data/test_clean").glob("*.*")))

    for p in train_sources:
        if len(train_scenes) >= 120:
            break
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        sha = file_sha256(p)
        if sha in seen_sha:
            continue
        with Image.open(p) as im:
            w, h = im.size
            if min(w, h) < 256:
                continue
            dh = compute_dhash(im)
        if dh in seen_dhash:
            continue
        seen_sha.add(sha)
        seen_dhash.add(dh)
        train_scenes.append({
            "id": f"trn_{len(train_scenes):03d}_{p.stem}",
            "abs_path": str(p.resolve()).replace("\\", "/"),
            "width": w,
            "height": h,
            "sha256": sha,
            "dhash": dh,
        })

    # 6. Real camera captures
    real_cases = []
    for sub in sorted((REPO_ROOT / "results/user_moire_cases").glob("*")):
        orig = sub / "0_orig.png"
        if orig.exists():
            with Image.open(orig) as im:
                w, h = im.size
            real_cases.append({
                "id": sub.name,
                "rel_path": str(orig.relative_to(REPO_ROOT)).replace("\\", "/"),
                "width": w,
                "height": h,
                "sha256": file_sha256(orig),
            })

    dataset_manifest = {
        "protocol_seed": 20261201,
        "deduplication": "strict_sha256_and_64bit_dhash_disjointness_between_train_val_and_eval",
        "counts": {
            "train_scenes": len(train_scenes),
            "val_scenes": len(val_scenes),
            "eval_v2_256": len(eval_v2_256),
            "eval_multiscale_1024": len(eval_multiscale_1024),
            "eval_colored_periodic_controls": len(eval_colored_controls),
            "total_colored_periodic_pool_found": len(scored_controls),
            "real_user_moire_cases": len(real_cases),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "splits": {
            "train_scenes": train_scenes,
            "val_scenes": val_scenes,
            "eval_v2_256": eval_v2_256,
            "eval_multiscale_1024": eval_multiscale_1024,
            "eval_colored_periodic_controls": eval_colored_controls,
            "real_user_moire_cases": real_cases,
        },
    }

    (V3_ROOT / "results/env_manifest.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")
    (V3_ROOT / "results/dataset_manifest.json").write_text(json.dumps(dataset_manifest, indent=2), encoding="utf-8")
    return env_info, dataset_manifest


if __name__ == "__main__":
    env_info, ds_man = build_manifests()
    print(json.dumps({"gpu": env_info["gpu_name"], "counts": ds_man["counts"]}, indent=2))
