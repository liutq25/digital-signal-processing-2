"""Regression tests for color moiré, its input formats and native-resolution tiling."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from restore_photo import denoise_moire_background, denoise_screen_background, read_photo, restore_photo
from restore_ui_panel import refine_panel
from screen_moire import suppress_ui_moire


class ColorMoireTest(unittest.TestCase):
    def test_neutral_periodic_graph_and_small_input_are_unchanged(self):
        y, x = np.mgrid[:131, :199]
        value = .5+.29*np.cos(x*.69+y*.08)
        graph = np.repeat(value[:, :, None].astype(np.float32), 3, axis=2)
        for image in (graph, graph[:57]):
            result, support, record = suppress_ui_moire(image)
            np.testing.assert_array_equal(result, image)
            self.assertIsNone(support)
            self.assertFalse(record["accepted"])

    def test_changing_color_frequency_and_colored_icon(self):
        h, w = 257, 355
        y, x = np.mgrid[:h, :w]
        phase = 2*np.pi*(x*.04+.0001*x**2+y*.022)
        field = np.stack([.055*np.sin(phase+k) for k in (0., 2.1, 4.2)], axis=2)
        image = (.72+field).astype(np.float32)
        image[26:59, 35:84] = [.09, .48, .88]
        result, _, record = suppress_ui_moire(image)
        self.assertTrue(record["accepted"])
        before, after = [np.mean((v[100:-32, 66:-32]-.72)**2) for v in (image, result)]
        self.assertLess(after, .35*before)
        np.testing.assert_array_equal(result[33:50, 43:75], image[33:50, 43:75])

    def test_opaque_png_export_and_transparency(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root/"pane.png"
            rgb = np.full((83, 97, 3), (189, 195, 203), dtype=np.uint8)
            Image.fromarray(rgb).save(path)
            with patch("restore_photo.denoise_moire_background") as network:
                record = restore_photo(path, root/"out", screen_moire=True)
                network.assert_not_called()
            self.assertEqual(record["source_format"], "PNG")
            with Image.open(root/"out/restored_srgb.png") as im:
                np.testing.assert_array_equal(im, rgb)
            with self.assertRaisesRegex(ValueError, "camera JPEG"):
                read_photo(path)
            Image.new("RGBA", (64, 64), (120, 120, 120, 5)).save(path)
            with self.assertRaisesRegex(ValueError, "opaque"):
                read_photo(path, allow_png=True)

    def test_tiling_matches_full_cnn_at_internal_boundaries(self):
        old_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            rng = np.random.default_rng(29)
            image = rng.uniform(.16, .86, (71, 447, 3)).astype(np.float32)
            support = rng.uniform(0, 1, image.shape[:2]).astype(np.float32)
            full, full_info = denoise_screen_background(image, support)
            tiled, tiled_info = denoise_moire_background(image, support)
            self.assertEqual(full_info["weights_sha256"], tiled_info["weights_sha256"])
            self.assertGreater(tiled_info["cnn_calls"], 1)
            np.testing.assert_allclose(full, tiled, atol=2e-6, rtol=0)
        finally:
            torch.set_num_threads(old_threads)

    def test_panel_preserves_surroundings_luminance_and_colored_icon(self):
        y, x = np.mgrid[:249, :337]
        phase = 2*np.pi*(x/16 + y/55 + .00008*x*y)
        src = np.rint(202+17*np.stack([np.cos(phase+k) for k in (0., 2.1, 4.2)], axis=2)).astype(np.uint8)
        src[51:79, 39:68] = (28, 139, 226)
        region = (16, 13, 302, 224)
        result, info = refine_panel(src, src, region)
        self.assertTrue(info["accepted"])
        outside = np.ones(src.shape[:2], dtype=bool)
        outside[13:237, 16:318] = False
        np.testing.assert_array_equal(result[outside], src[outside])
        np.testing.assert_array_equal(result[53:76, 43:65], src[53:76, 43:65])
        delta = result.astype(float)-src
        self.assertLessEqual(np.abs(delta @ [.2126,.7152,.0722]).max(), .5001)
        before, after = [np.std(a[110:204, 78:282, 0].astype(float)-a[110:204, 78:282, 1]) for a in (src, result)]
        self.assertLess(after, .72*before)
        with self.assertRaisesRegex(ValueError, "inside"):
            refine_panel(src, src, (75, 13, 302, 224))


if __name__ == "__main__":
    unittest.main()
