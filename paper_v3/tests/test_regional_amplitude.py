"""Regression tests for the fixed-carrier amplitude comparison."""
import unittest

import numpy as np

from paper_v3.src.gpu_varpro import estimate_gpu_varpro
from paper_v3.src.positive_cone_gate import GateConfig
from paper_v3.src.regional_amplitude import AMPLITUDE_MODES, fit_tile_gains, subtract_components


class RegionalAmplitudeTests(unittest.TestCase):
    def test_joint_gains_remove_color_plane_on_odd_image(self):
        y, x = np.mgrid[:79, :99]
        first = np.cos(2 * np.pi * (x / 11 + y / 27))[..., None] * np.array([0.08, -0.06, 0.02])
        second = np.sin(2 * np.pi * (x / 13 - y / 19))[..., None] * np.array([0.02, 0.09, -0.08])
        waves = [wave.astype(np.float32) for wave in (first, second)]
        background = (0.5 + y[..., None] * [0.001, -0.002, 0.0] + x[..., None] * [0.0, 0.001, -0.001])
        obs = (background + 0.6 * first + 0.9 * second).astype(np.float32)
        gains = fit_tile_gains(obs, waves)
        np.testing.assert_allclose(gains[:, :, 0], 0.6, atol=2e-6)
        np.testing.assert_allclose(gains[:, :, 1], 0.9, atol=2e-6)
        result, applied = subtract_components(obs, waves, gains, "supported_regional")
        np.testing.assert_allclose(result, background, rtol=0, atol=2e-6)
        self.assertEqual(applied, [True, True])

    def test_localized_candidate_fails_support_with_or_without_interpolation(self):
        y, x = np.mgrid[:64, :64]
        wave = (np.cos(x / 2 + y / 3)[..., None] * [0.15, -0.15, 0.0]).astype(np.float32)
        obs = np.full_like(wave, 0.5)
        obs[:32, :32] += wave[:32, :32]
        gains = fit_tile_gains(obs, [wave])
        regional, kept = subtract_components(obs, [wave], gains, "regional")
        self.assertEqual(kept, [True])
        np.testing.assert_allclose(regional[8:16, 8:16], 0.5, atol=2e-6)
        np.testing.assert_array_equal(regional[-16:, -16:], obs[-16:, -16:])
        for mode in ("supported_global", "supported_regional"):
            output, applied = subtract_components(obs, [wave], gains, mode)
            np.testing.assert_array_equal(output, obs)
            self.assertEqual(applied, [False])

    def test_empty_component_bank_through_estimator(self):
        obs = np.full((39, 47, 3), 0.5, dtype=np.float32)
        for mode in AMPLITUDE_MODES:
            out, peaks, info = estimate_gpu_varpro(obs, device="cpu", amplitude_mode=mode,
                                                   return_components=True, max_components=0)
            np.testing.assert_array_equal(out, obs)
            self.assertEqual(peaks, [])
            self.assertEqual(info["component_waves"], [])

    def test_public_inference_matches_fixed_carrier_replay(self):
        y, x = np.mgrid[:80, :96]
        phase = 2 * np.pi * (9 * y / 80 - 7 * x / 96)
        obs = (0.5 + np.cos(phase)[..., None] * [0.16, -0.14, 0.04]).astype(np.float32)
        options = dict(device="cpu", gate_cfg=GateConfig(mode="none"), max_components=1,
                       fit_samples=1200, val_samples=1500)
        _, peaks, info = estimate_gpu_varpro(obs, return_components=True, **options)
        self.assertEqual(len(peaks), 1)
        waves = info["component_waves"]
        expected, _ = subtract_components(obs, waves, fit_tile_gains(obs, waves), "supported_regional")
        actual, kept, diagnostics = estimate_gpu_varpro(obs, amplitude_mode="supported_regional", **options)
        self.assertEqual(diagnostics["regional_amplitude"]["applied"], [True])
        self.assertEqual(len(kept), 1)
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
