"""Independent SHA-256 protocol & metric-recomputation audit for Direction 2 + 3."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
D23 = ROOT / "results/paper_extension/direction23"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_close(label: str, actual: float, expected: float, tol: float = 1e-3):
    if abs(actual - expected) > tol:
        raise AssertionError(f"Mismatch for {label}: recomputed={actual} vs summary={expected} (tol={tol})")


def main():
    proto_p = D23 / "protocol.json"
    summary_p = D23 / "summary.json"
    if not proto_p.is_file() or not summary_p.is_file():
        raise FileNotFoundError("Missing direction23 protocol.json or summary.json; run run_direction23_study.py first.")

    proto = json.loads(proto_p.read_text(encoding="utf-8"))
    summary = json.loads(summary_p.read_text(encoding="utf-8"))

    # 1. Verify all SHA-256 locks (code, inputs/weights, outputs)
    checked_hashes = 0
    for section in ("code_sha256", "input_sha256", "output_sha256"):
        for rel, expected in proto[section].items():
            p = ROOT / rel
            if not p.is_file():
                raise FileNotFoundError(f"Missing locked file: {rel}")
            actual = sha256_file(p)
            if actual != expected:
                raise AssertionError(f"SHA-256 mismatch for {rel}: expected {expected[:12]}, got {actual[:12]}")
            checked_hashes += 1

    # 2. Independently recompute Regime 1 means & win counts from per-scene JSON
    rows1 = json.loads((D23 / "regime1_pnp_iq.json").read_text(encoding="utf-8"))
    r1 = summary["regime1_pnp_iq"]
    assert len(rows1) == r1["scenes"] == 30
    for k, vals in r1["means"].items():
        assert_close(f"R1.{k}.psnr", float(np.mean([r["scores"][k]["psnr"] for r in rows1])), vals["psnr"], tol=2e-3)
        assert_close(f"R1.{k}.ssim", float(np.mean([r["scores"][k]["ssim"] for r in rows1])), vals["ssim"], tol=5e-4)
    wins1_c = sum(1 for r in rows1 if r["scores"]["pnp3_course"]["psnr"] > r["scores"]["v2_course"]["psnr"])
    wins1_u = sum(1 for r in rows1 if r["scores"]["pnp3_unet"]["psnr"] > r["scores"]["v2_unet"]["psnr"])
    assert wins1_c == r1["wins_pnp_over_v2"]["course"]
    assert wins1_u == r1["wins_pnp_over_v2"]["unet"]

    # 3. Independently recompute Regime 2 means, detections, and win counts
    rows2 = json.loads((D23 / "regime2_tiled_curved.json").read_text(encoding="utf-8"))
    r2 = summary["regime2_tiled_curved"]
    assert len(rows2) == r2["scenes"] == 30
    assert sum(int(r["v2_detected"]) for r in rows2) == r2["global_v2_detected"]
    assert sum(int(r["tiled_detected"]) for r in rows2) == r2["tiled_detected"]
    for k, vals in r2["means"].items():
        assert_close(f"R2.{k}.psnr", float(np.mean([r["scores"][k]["psnr"] for r in rows2])), vals["psnr"], tol=2e-3)
        assert_close(f"R2.{k}.ssim", float(np.mean([r["scores"][k]["ssim"] for r in rows2])), vals["ssim"], tol=5e-4)
    wins2_c = sum(1 for r in rows2 if r["scores"]["tiled_iq_course"]["psnr"] > r["scores"]["v2_course"]["psnr"])
    wins2_u = sum(1 for r in rows2 if r["scores"]["tiled_iq_unet"]["psnr"] > r["scores"]["v2_unet"]["psnr"])
    assert wins2_c == r2["wins_tiled_over_v2"]["course"]
    assert wins2_u == r2["wins_tiled_over_v2"]["unet"]

    # 4. Independently recompute Regime 3 negative controls (N=44)
    rows3 = json.loads((D23 / "regime3_controls.json").read_text(encoding="utf-8"))
    r3 = summary["regime3_controls"]
    assert len(rows3) == r3["total_controls"] == 44
    for grp, n_key, fp_t_key, fp_u_key in (
        ("classic", "classic_n", "classic_fp_tiled", "classic_fp_unified"),
        ("urban", "urban_n", "urban_fp_tiled", "urban_fp_unified"),
        ("clean_v2", "clean_v2_n", "clean_v2_fp_tiled", "clean_v2_fp_unified"),
    ):
        sub = [r for r in rows3 if r["group"] == grp]
        assert len(sub) == r3[n_key]
        assert sum(int(r["tiled_detected"]) for r in sub) == r3[fp_t_key]
        assert sum(int(r["unified_detected"]) for r in sub) == r3[fp_u_key]

    # 5. Independently recompute Regime 4 standard V2 CV zero-regression check (N=30)
    rows4 = json.loads((D23 / "regime4_v2_cv_regression.json").read_text(encoding="utf-8"))
    r4 = summary["regime4_v2_cv_regression"]
    assert len(rows4) == r4["scenes"] == 30
    assert_close("R4.v2.psnr", float(np.mean([r["v2_psnr"] for r in rows4])), r4["v2_course"]["psnr"], tol=2e-3)
    assert_close("R4.uni.psnr", float(np.mean([r["unified_psnr"] for r in rows4])), r4["unified_pnp_course"]["psnr"], tol=2e-3)

    audit = dict(
        status="PASS",
        checked_sha256_files=checked_hashes,
        regime1_scenes=len(rows1),
        regime2_scenes=len(rows2),
        regime3_controls=len(rows3),
        regime4_v2_cv_scenes=len(rows4),
    )
    (D23 / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"PASS: audit_direction23.py ({checked_hashes} SHA-256 verified, 134 per-scene records recomputed)")


if __name__ == "__main__":
    main()
