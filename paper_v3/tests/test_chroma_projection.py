"""Verify chroma projection and disclose gamut-clipping exceptions."""
import unittest

from paper_v3.experiments.exp14_chroma_projection import chroma_prediction
import numpy as np


class ChromaProjectionTests(unittest.TestCase):
    def test_achromatic_network_change_is_completely_rejected(self):
        rng = np.random.default_rng(17)
        obs = np.full((96, 96, 3), 0.5, np.float32)
        pred = obs + rng.uniform(-0.1, 0.1, (96, 96, 1)).astype(np.float32)
        output, info = chroma_prediction(obs, pred)
        np.testing.assert_allclose(output, obs, atol=1e-7, rtol=0)
        self.assertEqual(info["clipped_channel_fraction"], 0)

    def test_chromatic_change_keeps_rgb_mean_in_gamut(self):
        rng = np.random.default_rng(18)
        obs = rng.uniform(0.4, 0.6, (96, 96, 3)).astype(np.float32)
        output, info = chroma_prediction(obs, obs + rng.uniform(-0.05, 0.05, obs.shape).astype(np.float32))
        self.assertGreater(float(np.abs(output-obs).mean()), 0.01)
        np.testing.assert_allclose(output.mean(axis=2), obs.mean(axis=2), atol=1.2e-7, rtol=0)
        self.assertEqual(info["clipped_channel_fraction"], 0)

    def test_gamut_clipping_is_measured_not_claimed_mean_preserving(self):
        obs = np.full((96, 96, 3), [0, 0.5, 1], dtype=np.float32)
        pred = obs.copy()
        pred[40:56, 40:56, 1] += 0.45
        output, info = chroma_prediction(obs, pred)
        self.assertGreater(info["clipped_channel_fraction"], 0)
        self.assertGreater(info["final_rgb_mean_max_error"], 0.01)
        self.assertLess(info["unclipped_rgb_mean_max_error"], 1e-7)
        self.assertTrue(np.all((output >= 0) & (output <= 1)))


if __name__ == "__main__":
    unittest.main()
