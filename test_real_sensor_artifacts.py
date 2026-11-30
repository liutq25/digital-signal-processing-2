"""Unit tests for real_sensor_artifacts.py and restore_rank2 --sensor-artifacts."""
import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import unittest
import numpy as np

from real_sensor_artifacts import (
    remove_ccd_vertical_smear,
    remove_rolling_shutter_banding,
    suppress_real_sensor_artifacts,
)
from restore_rank2 import restore_array


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 100.0 if mse <= 1e-12 else float(-10.0 * np.log10(mse))


class TestRealSensorArtifacts(unittest.TestCase):
    def _clean_scene(self, h=192, w=256):
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        yn, xn = yy / h, xx / w
        r = 0.25 + 0.35 * xn + 0.15 * np.sin(2.0 * np.pi * xn)
        g = 0.30 + 0.25 * yn + 0.12 * np.cos(2.0 * np.pi * (xn + 0.5 * yn))
        b = 0.28 + 0.20 * (1.0 - xn) + 0.10 * np.sin(2.0 * np.pi * (2.0 * xn - yn))
        return np.clip(np.stack([r, g, b], axis=2), 0.05, 0.85).astype(np.float32)

    def test_rolling_shutter_removal_recovers_multiplicative_flicker(self):
        clean = self._clean_scene(240, 300)
        y = np.arange(240, dtype=np.float32)
        f0 = 6.25
        gain_lin = np.exp(0.35 * np.cos(2.0 * np.pi * f0 * y / 240.0 + 0.7))[:, None, None]
        obs = np.clip((clean ** 2.2) * gain_lin, 0.0, 1.0) ** (1.0 / 2.2)
        obs = obs.astype(np.float32)

        restored, info = remove_rolling_shutter_banding(obs)
        self.assertTrue(info["accepted"], msg=str(info))
        self.assertEqual(info["axis"], "horizontal")
        self.assertAlmostEqual(info["f0_cycles"], f0, delta=0.15)
        self.assertGreater(info["fft_peak_reduction_pct"], 80.0)
        self.assertGreater(psnr(restored, clean), psnr(obs, clean) + 8.0)

    def test_rolling_shutter_vertical_portrait_auto_detection(self):
        clean = self._clean_scene(300, 240)
        x = np.arange(240, dtype=np.float32)
        f0 = 5.5
        gain_lin = np.exp(0.35 * np.cos(2.0 * np.pi * f0 * x / 240.0 + 0.4))[None, :, None]
        obs = (np.clip((clean ** 2.2) * gain_lin, 0.0, 1.0) ** (1.0 / 2.2)).astype(np.float32)

        restored, info = remove_rolling_shutter_banding(obs, axis="auto")
        self.assertTrue(info["accepted"], msg=str(info))
        self.assertEqual(info["axis"], "vertical")
        self.assertAlmostEqual(info["f0_cycles"], f0, delta=0.15)
        self.assertGreater(info["fft_peak_reduction_pct"], 80.0)
        self.assertGreater(psnr(restored, clean), psnr(obs, clean) + 8.0)

    def test_rolling_shutter_bypass_on_clean_scene(self):
        clean = self._clean_scene(192, 256)
        restored, info = remove_rolling_shutter_banding(clean)
        self.assertFalse(info["accepted"], msg=str(info))
        np.testing.assert_allclose(restored, clean, atol=0.0)

    def test_ccd_vertical_smear_removal_recovers_dark_scene(self):
        h, w = 200, 260
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        clean = np.full((h, w, 3), 0.05, dtype=np.float32)
        # Mild curved dark hood in the middle
        hood = np.exp(-((yy - 90.0) / 45.0) ** 2) * np.exp(-((xx - 130.0) / 80.0) ** 2)
        clean[:, :, 0] += 0.18 * hood
        clean[:, :, 1] += 0.12 * hood
        clean[:, :, 2] += 0.08 * hood
        # Compact saturated headlight at (y=110, x=75)
        lamp = np.exp(-((yy - 110.0) / 8.0) ** 2 - ((xx - 75.0) / 10.0) ** 2)
        clean = np.clip(clean + 1.2 * lamp[:, :, None], 0.0, 1.0)

        # Add localized vertical CCD smear strictly along lamp columns
        smear_x = 0.22 * np.exp(-((xx[0] - 75.0) / 5.0) ** 2)
        smear_3d = smear_x[None, :, None] * np.array([0.85, 0.92, 1.15], dtype=np.float32)
        obs = np.clip((clean ** 1.5) + smear_3d, 0.0, 1.0) ** (1.0 / 1.5)
        obs = obs.astype(np.float32)

        restored, info = remove_ccd_vertical_smear(obs)
        self.assertTrue(info["accepted"], msg=str(info))
        self.assertEqual(len(info["zones"]), 1)
        self.assertLess(info["zones"][0]["top_excess_after"], 0.04)
        self.assertLess(info["zones"][0]["bot_excess_after"], 0.04)
        self.assertGreater(psnr(restored, clean), psnr(obs, clean) + 5.0)

    def test_ccd_smear_bypass_on_bright_daytime_scene(self):
        clean = self._clean_scene(192, 256)
        # Add bright vertical pillar (not a low-light CCD smear)
        clean[:, 90:130, :] = 0.96
        restored, info = remove_ccd_vertical_smear(clean)
        self.assertFalse(info["accepted"], msg=str(info))
        np.testing.assert_allclose(restored, clean, atol=0.0)

    def test_restore_rank2_sensor_artifacts_integration(self):
        clean = self._clean_scene(160, 200)
        y = np.arange(160, dtype=np.float32)
        gain_lin = np.exp(0.30 * np.cos(2.0 * np.pi * 5.0 * y / 160.0))[:, None, None]
        obs = (np.clip((clean ** 2.2) * gain_lin, 0.0, 1.0) ** (1.0 / 2.2)).astype(np.float32)
        out, info = restore_array(obs, sensor_artifacts=True, skip_cnn=True, periodic=False)
        self.assertTrue(info["sensor_artifacts"]["rolling_shutter"]["accepted"])
        self.assertEqual(out.shape, obs.shape)
        self.assertGreater(psnr(out, clean), psnr(obs, clean) + 6.0)


if __name__ == "__main__":
    unittest.main()
