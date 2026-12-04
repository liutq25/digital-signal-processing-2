import unittest
from unittest.mock import patch

from PIL import Image
import numpy as np

from paper_v3.src import component_varpro as estimator
from paper_v3.src.regional_amplitude import subtract_components


def evidence(spread, fraction, gain):
    return {"background_spread": spread, "fine": {"context_fraction": fraction, "context_gain": gain}}


class ComponentVarproTest(unittest.TestCase):
    def test_rank_two_and_ambiguous_companions_are_judged_separately(self):
        rank_two = {"gate_reason": "accepted_fixed_rank2", "rank2_ratio": 0.28}
        opponent = {"gate_reason": "accepted_opponent", "rank2_ratio": 0.024}
        peaks = [opponent, rank_two, opponent]
        records = [evidence(0.01, 0.5, 0.9), evidence(0.07, 0.0, 0.0), evidence(0.08, 0.2, 0.6)]
        self.assertEqual(estimator.reference_selection(peaks, records), [False, True, True])
        records[1] = evidence(0.01, 0.0, 0.0)
        self.assertIsNone(estimator.reference_selection(peaks, records))
        self.assertIsNone(estimator.reference_selection([], []))

    def test_partial_selection_keeps_original_tile_gains_after_an_earlier_rejection(self):
        y, x = np.mgrid[:57, :69]
        waves = [(np.cos(x/3 + y/6)[..., None] * [0.1, 0.02, -0.11]).astype(np.float32),
                 (np.sin(x/5 - y/4)[..., None] * [-0.02, 0.12, -0.08]).astype(np.float32)]
        obs = (0.5 + waves[0] + waves[1]).astype(np.float32)
        # The reference fit originally contained three columns, and column zero was removed for low support.
        gains = np.empty((4, 4, 3))
        gains[..., 0] = 0.05
        gains[..., 1] = np.linspace(0.35, 0.9, 4)[:, None]
        gains[..., 2] = 1.0
        previous, _ = subtract_components(obs, waves, gains[..., 1:], "regional")
        peaks = [{"gate_reason": "accepted_fixed_rank2", "rank2_ratio": 0.31},
                 {"gate_reason": "accepted_opponent", "rank2_ratio": 0.02}]
        details = {"component_waves": waves, "regional_amplitude": {
            "tile_gains": gains.tolist(), "applied": [False, True, True]}}
        records = [evidence(0.06, 0.1, 0.4), evidence(0.01, 0.3, 0.7)]
        expected, _ = subtract_components(obs, [waves[0]], gains[..., 1:2], "regional")
        with patch.object(estimator, "estimate_gpu_varpro", return_value=(previous, peaks, details)), \
             patch.object(estimator, "fit_context", return_value=([], records)):
            output, kept, info = estimator.estimate_components(obs, device="cpu", compare=True)
            ordinary, ordinary_kept, ordinary_info = estimator.estimate_components(obs, device="cpu")
        np.testing.assert_array_equal(output, expected)
        np.testing.assert_array_equal(ordinary, expected)
        self.assertEqual(kept, [peaks[0]])
        self.assertEqual(ordinary_kept, kept)
        self.assertEqual(info["reference_kept"], [True, False])
        self.assertFalse(info["whole_image_rank_rule"])
        self.assertNotIn("previous_output", ordinary_info)

    def test_empty_public_call_preserves_non_square_pixels(self):
        obs = np.random.default_rng(43).random((23, 37, 3), dtype=np.float32)
        restored, kept, info = estimator.estimate_components(obs, device="cpu")
        np.testing.assert_array_equal(restored, obs)
        self.assertEqual(kept, [])
        self.assertEqual(info["branch"], "context")


if __name__ == "__main__":
    unittest.main()
