"""Regression tests for non-frozen fixes and previously uncovered paths."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from censored_restoration import refine_censored
from refinement_diagnostic import censored_moments as diag_censored_moments
from restore_ui_panel import export_panel, refine_panel
from spectral_estimation import estimate_interference


class RegressionFixesTest(unittest.TestCase):
    def test_spectral_estimation_rejects_nan_threshold(self):
        img = np.full((32, 32, 3), 0.5, dtype=np.float32)
        with self.assertRaises(ValueError):
            estimate_interference(img, threshold=np.nan)

    def test_refinement_diagnostic_zero_sigma_finite(self):
        obs = np.array([0.0, 0.5, 1.0], dtype=np.float64)
        latent, var = diag_censored_moments(obs, obs, 0.0)
        self.assertTrue(np.isfinite(latent).all())
        self.assertTrue(np.isfinite(var).all())

    def test_restore_ui_panel_narrow_probe_and_bad_base(self):
        # Narrow panel (1200x70) should keep probe short side >= 64
        img = np.full((80, 1220, 3), 200, dtype=np.uint8)
        _, info = refine_panel(img, img, (10, 5, 1200, 70))
        self.assertGreaterEqual(min(info["probe_size"]), 64)

        # Invalid --base folder missing expected keys should raise ValueError, not KeyError
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "in.png"
            Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(src)
            base_dir = root / "base"
            base_dir.mkdir()
            (base_dir / "inference.json").write_text(json.dumps({"other": 1}), encoding="utf-8")
            with self.assertRaises(ValueError):
                export_panel(src, base_dir, (0, 0, 64, 64), root / "out")

    def test_censored_refinement_iterative_loop(self):
        rng = np.random.default_rng(1234)
        clean = np.full((32, 32, 3), 0.04, dtype=np.float32)
        obs = np.clip(clean + rng.normal(0, 0.12, clean.shape).astype(np.float32), 0.0, 1.0)
        out, info = refine_censored(obs, obs, [], lambda a, s: np.full_like(a, float(a.mean())), iterations=2)
        self.assertEqual(info["iterations_run"], 2)
        self.assertTrue(np.isfinite(out).all())
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)


if __name__ == "__main__":
    unittest.main()
