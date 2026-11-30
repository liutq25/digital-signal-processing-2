"""Unit tests for Rank-2 Chromatic-Gated Cubic DSP, SpectralResUNet, and restore_rank2 CLI."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image
import torch

from chromatic_cubic_spectral import component_spectral_gates, estimate_chromatic_cubic
from demod_cubic_spectral import estimate_demod_chromatic_cubic
from dual_res_moire import DualResSpectralNet, charbonnier_fft_loss
from restore_photo import SRGB_BYTES
from restore_rank2 import read_rgb_safe, restore_array, save_rgb_safe
from spectral_unet import SpectralResUNet, count_parameters, sobel_edge_loss


class PaperExtensionTests(unittest.TestCase):
    def test_rank1_colored_surface_rejected_vs_rank2_color_stripe_accepted(self):
        h, w = 96, 96
        yy, xx = np.mgrid[:h, :w]
        phase = 2 * np.pi * (14.0 * xx / w + 7.0 * yy / h)

        # Rank-1 colored surface (warm orange albedo * cos(phase)): R,G,B strictly in-phase
        albedo = np.array([0.16, 0.10, 0.04], dtype=np.float64)
        surf_wave = np.cos(phase).ravel()[:, None] * albedo[None, :]
        c_rank1 = np.vstack([albedo, np.zeros(3)])
        tot1, ch1, chr1, r2_1 = component_spectral_gates(surf_wave, c_rank1)
        self.assertGreater(chr1, 0.10)  # colored!
        self.assertLess(r2_1, 1e-6)     # strictly Rank-1!

        # Rank-2 phase-shifted color stripe: distinct phases across RGB
        phases = np.array([0.0, 2.0, 4.1], dtype=np.float64)
        amps = np.array([0.12, 0.12, 0.12], dtype=np.float64)
        stripe_wave = np.cos(phase.ravel()[:, None] + phases[None, :]) * amps[None, :]
        c_rank2 = np.vstack([amps * np.cos(phases), -amps * np.sin(phases)])
        tot2, ch2, chr2, r2_2 = component_spectral_gates(stripe_wave, c_rank2)
        self.assertGreater(chr2, 0.50)
        self.assertGreater(r2_2, 0.50)

        # End-to-end check: Rank-1 colored surface is bypassed (0 removed)
        img_surf = np.clip(0.5 + surf_wave.reshape(h, w, 3), 0.0, 1.0).astype(np.float32)
        out_surf, peaks_surf, dec_surf = estimate_chromatic_cubic(img_surf)
        self.assertEqual(len(peaks_surf), 0)
        self.assertEqual(dec_surf["selected"], "bypass")
        self.assertLess(float(np.max(np.abs(out_surf - img_surf))), 1e-6)

        # End-to-end check: Rank-2 phase-shifted stripe is detected and largely removed
        img_stripe = np.clip(0.5 + stripe_wave.reshape(h, w, 3), 0.0, 1.0).astype(np.float32)
        out_stripe, peaks_stripe, _ = estimate_chromatic_cubic(img_stripe)
        self.assertGreaterEqual(len(peaks_stripe), 1)
        self.assertLess(float(np.std(out_stripe - 0.5)), 0.02)

    def test_spectral_res_unet_matched_params_odd_sizes_and_zero_init(self):
        model = SpectralResUNet(in_channels=4, base=14, mid=16, bot=22)
        self.assertEqual(count_parameters(model), 57227)
        model.eval()
        with torch.inference_mode():
            # Odd H and W (not divisible by 4) should round-trip cleanly and equal identity at init
            x = torch.rand(1, 4, 53, 71)
            y = model(x)
            self.assertEqual(tuple(y.shape), (1, 3, 53, 71))
            self.assertLess(float((y - x[:, :3]).abs().max()), 1e-6)

    def test_sobel_edge_loss_zero_for_identical_positive_for_blur(self):
        x = torch.zeros(1, 3, 32, 32)
        x[:, :, :, 16:] = 1.0
        self.assertAlmostEqual(float(sobel_edge_loss(x, x)), 0.0, places=6)
        blur = torch.nn.functional.avg_pool2d(x, 5, stride=1, padding=2)
        self.assertGreater(float(sobel_edge_loss(blur, x)), 0.01)

    def test_restore_rank2_io_exif_16bit_icc_and_cli_backbones(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) EXIF orientation=6 (stored 24x16 -> oriented 16x24)
            raw = np.full((16, 24, 3), 120, dtype=np.uint8)
            im = Image.fromarray(raw)
            exif = im.getexif()
            exif[274] = 6
            jpg = root / "rot.jpg"
            im.save(jpg, format="JPEG", exif=exif.tobytes())
            rgb, fmt, _ = read_rgb_safe(jpg)
            self.assertEqual(fmt, "JPEG")
            self.assertEqual(rgb.shape, (24, 16, 3))

            # 2) 16-bit PNG scaling (/65535.0)
            arr16 = np.full((16, 16), 32768, dtype=np.uint16)
            p16 = root / "g16.png"
            Image.fromarray(arr16, mode="I;16").save(p16)
            rgb16, _, _ = read_rgb_safe(p16)
            self.assertAlmostEqual(float(rgb16.mean()), 32768.0 / 65535.0, places=3)

            # 3) ICC preservation on save
            out_icc = root / "with_icc.png"
            save_rgb_safe(out_icc, rgb16, icc_profile=SRGB_BYTES)
            with Image.open(out_icc) as saved:
                self.assertEqual(saved.info.get("icc_profile"), SRGB_BYTES)

            # 4) Both backbones (course & unet) work end-to-end via restore_array
            patch = np.full((32, 32, 3), 0.5, dtype=np.float32)
            for bb in ("course", "unet"):
                out, info = restore_array(patch, backbone=bb, periodic=False)
                self.assertEqual(out.shape, (32, 32, 3))
                self.assertEqual(info["backbone"], bb)

            # 5) CLI overwrite protection rejects writing onto input restored.png
            in_same = root / "restored.png"
            Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8)).save(in_same)
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parent / "restore_rank2.py"),
                 "--noisy", str(in_same), "--out", str(root)],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(proc.returncode, 0)

    def test_lockin_demodulation_tracks_variable_envelope_and_preserves_clean(self):
        h, w = 128, 128
        yy, xx = np.mgrid[:h, :w]
        y, x = yy / h - 0.5, xx / w - 0.5
        envelope = 0.35 + 1.15 * np.exp(-((x + 0.15) ** 2 + (y - 0.10) ** 2) / (2 * 0.22 ** 2))
        phase = 2 * np.pi * (16.0 * x + 9.0 * y)
        phases = np.array([0.0, 2.1, 4.2])
        stripe = envelope[:, :, None] * 0.13 * np.cos(phase[:, :, None] + phases[None, None, :])
        img = np.clip(0.5 + stripe, 0.0, 1.0).astype(np.float32)

        const_out, _, _ = estimate_demod_chromatic_cubic(img, min_rank2_ratio=0.06, enable_demod=False)
        demod_out, peaks, dec = estimate_demod_chromatic_cubic(img, min_rank2_ratio=0.06, enable_demod=True)
        self.assertGreaterEqual(len(peaks), 1)
        self.assertTrue(dec["envelope_demod"]["applied"])
        err_const = float(np.sqrt(np.mean((const_out - 0.5) ** 2)))
        err_demod = float(np.sqrt(np.mean((demod_out - 0.5) ** 2)))
        self.assertLess(err_demod, 0.85 * err_const)
        # Clean constant image must bypass both spectral estimator and lock-in demodulator
        clean = np.full((64, 64, 3), 0.4, dtype=np.float32)
        out_c, pks_c, dec_c = estimate_demod_chromatic_cubic(clean, min_rank2_ratio=0.06, enable_demod=True)
        self.assertEqual(len(pks_c), 0)
        self.assertFalse(dec_c["envelope_demod"]["applied"])
        self.assertLess(float(np.max(np.abs(out_c - clean))), 1e-6)

    def test_dual_res_spectral_net_identity_and_train_forward(self):
        net = DualResSpectralNet(coarse_size=64)
        self.assertEqual(count_parameters(net), 197578)
        net.eval()
        with torch.inference_mode():
            x = torch.rand(1, 4, 96, 80)
            y = net(x)
            self.assertEqual(tuple(y.shape), (1, 3, 96, 80))
            self.assertLess(float((y - x[:, :3]).abs().max()), 1e-6)
        cx = torch.rand(2, 4, 64, 64)
        hrgb = torch.rand(2, 3, 32, 32)
        hsig = torch.full((2, 1, 32, 32), 0.05)
        boxes = torch.tensor([[-0.5, -0.5, 0.5, 0.5], [-0.2, -0.3, 0.6, 0.5]])
        hp, cp = net.forward_train(cx, hrgb, hsig, boxes)
        self.assertEqual(tuple(hp.shape), (2, 3, 32, 32))
        self.assertEqual(tuple(cp.shape), (2, 3, 64, 64))
        loss = charbonnier_fft_loss(hp, hrgb)
        self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
