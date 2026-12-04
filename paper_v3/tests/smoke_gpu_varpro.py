"""Standalone smoke test for GPU VarPro speed, numerical accuracy, and Positive-Cone gating."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cubic_study import stimuli
from factorial_confirm import compose
from run_paper_supplements import center_crop_256
from train_jpeg_course import encode

from paper_v3.src.gpu_varpro import estimate_gpu_varpro
from paper_v3.src.metrics_v3 import compute_psnr
from paper_v3.src.positive_cone_gate import GateConfig


def main():
    dummy = np.random.default_rng(0).random((256, 256, 3), dtype=np.float32)
    estimate_gpu_varpro(dummy)
    torch.cuda.synchronize()

    # 1. urban_081 optical dispersion false positive check
    u81 = center_crop_256(REPO_ROOT / "data/external_benchmarks/Urban100/urban_081.png", 256)
    noise, _ = stimuli(u81.shape, 82003, 0)
    obs81, _ = encode(compose(u81, noise, np.zeros_like(u81), 15, False), 75, 2)
    _, pk_r2, _ = estimate_gpu_varpro(obs81, gate_cfg=GateConfig(mode="fixed_rank2", min_rank2_ratio=0.06))
    _, pk_pc, _ = estimate_gpu_varpro(obs81, gate_cfg=GateConfig(mode="positive_cone_weyl"))
    print(f"[1] urban_081 false-positive peaks: fixed_rank2={len(pk_r2)}, positive_cone_weyl={len(pk_pc)}", flush=True)

    # 2. 180-deg Opponent-Phase Rank-1 curved stripe (R = -G)
    clean = center_crop_256(REPO_ROOT / "data/final_kodak/kodim01.png", 256)
    yy, xx = np.mgrid[:256, :256]
    yn, xn = yy / 256.0 - 0.5, xx / 256.0 - 0.5
    phi = 15.3 * yn - 11.7 * xn + 2.1 * yn ** 2 - 1.6 * xn ** 2 + 5.5 * yn ** 3 - 4.2 * xn ** 3
    w_opp = 0.16 * np.cos(2.0 * np.pi * phi)
    s_opp = np.stack([w_opp, -w_opp, 0.0 * w_opp], axis=2).astype(np.float32)
    obs_opp, _ = encode(compose(clean, noise, s_opp, 20, True), 75, 2)
    out_r2, pk_opp_r2, _ = estimate_gpu_varpro(obs_opp, gate_cfg=GateConfig(mode="fixed_rank2", min_rank2_ratio=0.06))
    out_pc, pk_opp_pc, _ = estimate_gpu_varpro(obs_opp, gate_cfg=GateConfig(mode="positive_cone_weyl"))
    print(
        f"[2] Opponent 180-deg PSNR: obs={compute_psnr(obs_opp, clean):.2f} dB | "
        f"fixed_rank2={compute_psnr(out_r2, clean):.2f} dB (pks={len(pk_opp_r2)}) | "
        f"positive_cone={compute_psnr(out_pc, clean):.2f} dB (pks={len(pk_opp_pc)})",
        flush=True,
    )

    # 3. Standard CF cubic stripe + speed at 256, 512, 1024
    _, stim = stimuli(clean.shape, 60001, 0)
    s_cf, _ = stim["CF"]
    obs_cf, _ = encode(compose(clean, noise, s_cf, 25, True), 75, 2)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out_cf, pk_cf, _ = estimate_gpu_varpro(obs_cf, gate_cfg=GateConfig(mode="positive_cone_weyl"))
    torch.cuda.synchronize()
    t256 = (time.perf_counter() - t0) * 1000.0
    print(
        f"[3] CF 256px PSNR: obs={compute_psnr(obs_cf, clean):.2f} -> gpu_varpro={compute_psnr(out_cf, clean):.2f} dB "
        f"| latency={t256:.1f} ms | pks={len(pk_cf)}",
        flush=True,
    )

    for sz in (256, 512, 1024):
        im_sz = np.resize(obs_cf, (sz, sz, 3))
        times = []
        for _ in range(5):
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            estimate_gpu_varpro(im_sz, gate_cfg=GateConfig(mode="positive_cone_weyl"))
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t1) * 1000.0)
        print(f"[4] GPU VarPro {sz}x{sz} median latency: {np.median(times):.1f} ms (min={np.min(times):.1f} ms)", flush=True)


if __name__ == "__main__":
    main()
