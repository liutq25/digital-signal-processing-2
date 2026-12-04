import unittest

from PIL import Image
import numpy as np

from paper_v3.src.cycle_validation import MIN_CYCLE_SCORE, cross_cycle_score


class CrossCycleTest(unittest.TestCase):
    def test_stable_phase_generalizes_across_cycles_and_a_color_plane(self):
        y, x = np.mgrid[:83, :101]
        phase = 2*np.pi*(x/8.7 + y/13 + 0.0001*x*y) + 0.2
        stripe = np.cos(phase)[..., None]*[0.09, -0.06, 0.02]
        plane = 0.3 + x[..., None]*[0.003, -0.002, 0.001] + y[..., None]*[0.001, 0.0, 0.002]
        self.assertAlmostEqual(cross_cycle_score(stripe + plane, phase), 1.0, places=9)

    def test_opposite_folds_or_a_flat_frame_do_not_validate(self):
        y, x = np.mgrid[:89, :75]
        phase = 2*np.pi*(x/10 + y/21)
        stripe = np.sin(phase)[..., None]*[0.12, -0.08, 0.03]
        flip = 1 - 2 * (np.floor(phase/(2*np.pi)).astype(int) % 2)
        self.assertLess(cross_cycle_score(stripe*flip[..., None], phase), 0)
        self.assertLess(cross_cycle_score(np.zeros_like(stripe), phase), MIN_CYCLE_SCORE)


if __name__ == "__main__":
    unittest.main()
