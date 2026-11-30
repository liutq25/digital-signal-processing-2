"""Regressions for localization, experiment isolation, and ambiguous periodic content."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from run_paper_supplements import match_ccd_columns
from run_v2_universality_study import create_run_directory
from restore_rank2 import restore_array
from color_guard_moire import accepts, color_shift


class ReviewMetricsTest(unittest.TestCase):
    def test_color_guard_uses_channel_means_and_includes_limit(self):
        original = np.full((3, 4, 3), 200, dtype=np.uint8)
        shifted = original - 8
        shift = color_shift(original, shifted)
        self.assertEqual(shift, 8.0)
        self.assertTrue(accepts(shift, 8))
        self.assertFalse(accepts(shift, 7))
        with self.assertRaises(ValueError):
            accepts(shift, float("nan"))

    def test_duplicate_detection_and_missing_lamp_do_not_cancel(self):
        truth = np.zeros(40, bool)
        truth[4:10] = truth[24:30] = True
        result = match_ccd_columns(truth, [dict(x0=4, x1=9), dict(x0=5, x1=10)])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 1))
        self.assertEqual(match_ccd_columns(truth, [])["fn"], 2)
        self.assertEqual(match_ccd_columns(truth, [dict(x0=4,x1=6)])["tp"], 1)

    def test_existing_run_rejected_before_any_write(self):
        with TemporaryDirectory() as tmp:
            folder = create_run_directory(Path(tmp) / "run")
            signature = folder / "protocol.json"
            signature.write_bytes(b"original protocol")
            with self.assertRaises(FileExistsError):
                create_run_directory(folder)
            self.assertEqual(signature.read_bytes(), b"original protocol")

    def test_opt_out_preserves_intentional_phase_shifted_artwork(self):
        y,x = np.mgrid[:96,:96]
        phase = 2*np.pi*(14*x/96 + 7*y/96)
        image = (.5+.12*np.cos(phase[:,:,None]+np.array([0.,2.,4.1]))).astype(np.float32)
        safe,_ = restore_array(image, periodic=False, skip_cnn=True)
        np.testing.assert_array_equal(safe, image)
