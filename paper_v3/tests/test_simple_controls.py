"""Check the physical invariants of the fixed diagnostic controls."""
import unittest

from paper_v3.experiments.exp13_simple_controls import predictions
import numpy as np


class SimpleControlTests(unittest.TestCase):
    def test_uniform_colors_are_not_modified(self):
        for rgb in ([0, 0, 0], [1, 1, 1], [0.2, 0.5, 0.8]):
            image = np.broadcast_to(np.array(rgb, np.float32), (128, 128, 3)).copy()
            for output in predictions(image).values():
                np.testing.assert_allclose(output, image, atol=2e-7, rtol=0)

    def test_chroma_controls_leave_achromatic_texture_unchanged(self):
        gray = np.random.default_rng(912).uniform(0.2, 0.8, (128, 128, 1)).astype(np.float32)
        image = np.repeat(gray, 3, axis=2)
        outputs = predictions(image)
        for name in ("chroma_s1", "chroma_s2"):
            np.testing.assert_allclose(outputs[name], image, atol=2e-7, rtol=0)
        self.assertGreater(float(np.abs(outputs["rgb_s1"] - image).mean()), 0.01)

    def test_chroma_correction_preserves_rgb_mean_without_clipping(self):
        image = np.random.default_rng(913).uniform(0.4, 0.6, (128, 128, 3)).astype(np.float32)
        for name, output in predictions(image).items():
            if name.startswith("chroma"):
                np.testing.assert_allclose(output.mean(axis=2), image.mean(axis=2), atol=2e-7, rtol=0)


if __name__ == "__main__":
    unittest.main()
