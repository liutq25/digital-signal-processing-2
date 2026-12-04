"""Unit tests for Direction 2 (curved_local_varpro.py) and Direction 3 (pnp_varpro.py)."""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import unittest
import numpy as np

from curved_local_varpro import estimate_tiled_curved_chromatic, rgb_to_opp
from demod_cubic_spectral import estimate_demod_chromatic_cubic
from factorial_infer import load_arm
from factorial_train import infer, input_array
from jpeg_restoration import tensor_features
from pnp_varpro import complex_iq_demodulate, restore_pnp_varpro


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 100.0 if mse <= 1e-12 else float(-10.0 * np.log10(mse))


class TestDirection23(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.course = load_arm("D", 511)

    def _clean_scene(self, h=256, w=256):
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        yn, xn = yy / h, xx / w
        r = 0.25 + 0.35 * xn + 0.12 * np.sin(2.0 * np.pi * xn)
        g = 0.30 + 0.25 * yn + 0.10 * np.cos(2.0 * np.pi * (xn + 0.5 * yn))
        b = 0.28 + 0.20 * (1.0 - xn) + 0.10 * np.sin(2.0 * np.pi * (2.0 * xn - yn))
        return np.clip(np.stack([r, g, b], axis=2), 0.08, 0.88).astype(np.float32)

    def test_complex_iq_recovers_quadrature_phase_warp_over_scalar(self):
        clean = self._clean_scene(256, 256)
        yy, xx = np.mgrid[:256, :256]
        yn, xn = yy / 256.0 - 0.5, xx / 256.0 - 0.5
        # True carrier has a smooth non-polynomial sinusoidal phase warp delta_phi
        phi_base = 14.0 * yn + 10.0 * xn
        phi_true = phi_base + 0.28 * np.sin(2.0 * np.pi * yn) * np.cos(2.0 * np.pi * xn)
        stripe = np.stack(
            [
                0.12 * np.cos(2 * np.pi * phi_true),
                0.12 * np.cos(2 * np.pi * phi_true + 2.1),
                0.12 * np.cos(2 * np.pi * phi_true + 4.2),
            ],
            axis=2,
        ).astype(np.float32)
        obs = np.clip(clean + stripe, 0.0, 1.0)
        peak = [dict(ky=14.0, kx=10.0)]
        const_s = np.stack(
            [
                0.12 * np.cos(2 * np.pi * phi_base),
                0.12 * np.cos(2 * np.pi * phi_base + 2.1),
                0.12 * np.cos(2 * np.pi * phi_base + 4.2),
            ],
            axis=2,
        ).astype(np.float32)
        s_iq, info = complex_iq_demodulate(obs, const_s, peak, sigma_frac=0.075, passes=2)
        self.assertTrue(info["applied"])
        self.assertGreater(_psnr(np.clip(obs - s_iq, 0, 1), clean), _psnr(np.clip(obs - const_s, 0, 1), clean) + 3.0)

    def test_pnp_varpro_beats_open_loop_on_quartic_curved_stripe(self):
        clean = self._clean_scene(256, 256)
        yy, xx = np.mgrid[:256, :256]
        yn, xn = yy / 256.0 - 0.5, xx / 256.0 - 0.5
        phi = 14.0 * yn + 11.0 * xn + 1.5 * (yn ** 2) - 1.2 * (xn ** 2) + 2.0 * (yn ** 4 - xn ** 4) + 0.30 * np.sin(2 * np.pi * yn) * np.cos(2 * np.pi * xn)
        env = 0.65 + 0.45 * np.exp(-((yn - 0.1) ** 2 + (xn + 0.1) ** 2) / 0.14)
        stripe = np.stack(
            [0.14 * env * np.cos(2 * np.pi * phi), 0.14 * env * np.cos(2 * np.pi * phi + 2.1), 0.14 * env * np.cos(2 * np.pi * phi + 4.2)],
            axis=2,
        ).astype(np.float32)
        rng = np.random.default_rng(1234)
        obs = np.clip(clean + stripe + rng.normal(0, 15 / 255.0, clean.shape).astype(np.float32), 0.0, 1.0)

        f_v2, _, _ = estimate_demod_chromatic_cubic(obs, min_rank2_ratio=0.06, enable_demod=True)
        x_v2 = infer(self.course, tensor_features(input_array(f_v2)))
        x_pnp, info = restore_pnp_varpro(obs, self.course, min_rank2_ratio=0.06, n_iters=3)
        self.assertEqual(info["mode"], "pnp_iq")
        self.assertGreaterEqual(info["iters_applied"], 1)
        self.assertGreater(_psnr(x_pnp, clean), _psnr(x_v2, clean) + 0.5)

    def test_tiled_curved_varpro_recovers_strong_non_polynomial_moire_and_preserves_luma(self):
        clean = self._clean_scene(256, 256)
        yy, xx = np.mgrid[:256, :256]
        yn, xn = yy / 256.0 - 0.5, xx / 256.0 - 0.5
        phi = 15.0 * yn - 12.0 * xn + 2.5 * (yn ** 2) - 2.0 * (xn ** 2) + 4.0 * (yn ** 4 + xn ** 4) + 0.55 * np.sin(2 * np.pi * yn * 1.2) * np.cos(2 * np.pi * xn * 1.2)
        stripe = np.stack(
            [0.14 * np.cos(2 * np.pi * phi), 0.14 * np.cos(2 * np.pi * phi + 2.1), 0.14 * np.cos(2 * np.pi * phi + 4.2)],
            axis=2,
        ).astype(np.float32)
        obs = np.clip(clean + stripe, 0.0, 1.0)

        out, info = estimate_tiled_curved_chromatic(obs, tile=128, stride=64, min_rank2_ratio=0.10, preserve_luma=True)
        self.assertTrue(info["accepted"])
        self.assertGreater(_psnr(out, clean), _psnr(obs, clean) + 6.0)
        # Verify luminance preservation (near-zero change in Y channel!)
        luma_diff = float(np.mean(np.abs(rgb_to_opp(out)[:, :, 0] - rgb_to_opp(obs)[:, :, 0])) * 255.0)
        self.assertLess(luma_diff, 0.05)

    def test_clean_scene_bypasses_both_d2_and_d3(self):
        clean = self._clean_scene(256, 256)
        out_t, info_t = estimate_tiled_curved_chromatic(clean, tile=128, stride=64, min_rank2_ratio=0.10)
        self.assertFalse(info_t["accepted"])
        np.testing.assert_allclose(out_t, clean, atol=0.0)

        _, info_p = restore_pnp_varpro(clean, self.course, enable_tiled_fallback=True)
        self.assertEqual(info_p["mode"], "bypass")

    def test_restore_rank2_cli_hooks_pnp_iq_and_curved_tiles(self):
        from restore_rank2 import restore_array

        clean = self._clean_scene(256, 256)
        out_def, info_def = restore_array(clean, backbone="course", seed=511)
        self.assertFalse(info_def["pnp_iq"])
        self.assertFalse(info_def["curved_tiles"])
        self.assertEqual(out_def.shape, clean.shape)

        out_pnp, info_pnp = restore_array(clean, backbone="course", seed=511, pnp_iq=True, curved_tiles=True)
        self.assertTrue(info_pnp["pnp_iq"])
        self.assertTrue(info_pnp["curved_tiles"])
        self.assertEqual(info_pnp["pnp_info"]["mode"], "bypass")
        self.assertEqual(out_pnp.shape, clean.shape)


if __name__ == "__main__":
    unittest.main()
