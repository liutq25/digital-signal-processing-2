import unittest
from unittest.mock import Mock

from paper_v3.src import real_screen
import numpy as np


class RealScreenTests(unittest.TestCase):
    def test_grayscale_pattern_does_not_activate_chroma_gate(self):
        mono = np.zeros((64, 64), dtype=np.float32)
        mono[:, ::2] = 0.75
        rgb = np.repeat(mono[:, :, None], 3, axis=2)
        self.assertLess(real_screen.chroma_detail_8bit(rgb), 1e-5)
        filtered = rgb*0.97
        cnn = Mock(side_effect=AssertionError("CNN should be bypassed"))
        restored, route = real_screen.restore_crop(rgb, filtered, cnn, 1)
        np.testing.assert_array_equal(restored, filtered)
        self.assertFalse(route["applied_cnn"])

    def test_gate_uses_raw_detail_but_restores_the_filtered_input(self):
        raw = np.full((64, 64, 3), 0.5, np.float32)
        raw[:, ::2, 0] += 0.2
        raw[:, ::2, 1] -= 0.2
        filtered = np.full_like(raw, 0.5)
        predict = Mock(return_value=filtered+0.1)
        out, route = real_screen.restore_crop(raw, filtered, predict, 1)
        self.assertTrue(route["applied_cnn"])
        self.assertIs(predict.call_args.args[0], filtered)
        np.testing.assert_allclose(out, filtered, atol=1e-6)
        self.assertFalse(real_screen.use_cnn(route["chroma_detail_8bit"], None))


if __name__ == "__main__":
    unittest.main()
