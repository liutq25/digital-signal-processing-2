"""Regressions for the weak screen-band fit, abstention and region protection."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from restore_photo import restore_screen_page
from screen_banding import fit_frequency, trend


class ScreenBandTest(unittest.TestCase):
    def test_variable_projection_gradient(self):
        rng = np.random.default_rng(2021)
        xy = rng.uniform(-.5, .5, (320, 2))
        t = trend(xy)
        values = t @ rng.normal(size=(6, 3)) + rng.normal(size=(len(xy), 3))
        f = np.array([4.32, -2.61])
        _, gradient = fit_frequency(f, xy, t, values)
        approx = []
        for axis in np.eye(2):
            delta = axis*1.e-5
            plus = fit_frequency(f+delta, xy, t, values)[0]
            minus = fit_frequency(f-delta, xy, t, values)[0]
            approx.append((plus-minus)/2.e-5)
        np.testing.assert_allclose(gradient, approx, rtol=1e-5, atol=1e-8)

    def test_smooth_page_and_narrow_rectangle_abstain(self):
        h, w = 129, 157
        y, x = np.mgrid[:h, :w]
        shade = np.asarray(.01*x/w + .04*(y/h)**2, dtype=np.float32)
        photo = np.array([.70, .65, .50], np.float32) + shade[:, :, None]
        with patch("restore_photo.restore_cubic_jpeg") as cnn:
            for region in ((0, 0, w, h), (1, 2, 18, h-3)):
                restored, info = restore_screen_page(photo, region)
                np.testing.assert_array_equal(restored, photo)
                self.assertFalse(info["screen"]["accepted"])
            with self.assertRaisesRegex(ValueError, "rectangle"):
                restore_screen_page(photo, (-1, 0, w, h))
            cnn.assert_not_called()

    def test_estimated_band_is_local_and_preserves_ink(self):
        h, w = 257, 321
        y, x = np.mgrid[:h, :w]
        shade = np.asarray(9*y/h - 4*x/w, dtype=np.float32)
        clean = (np.array([197, 180, 156], np.float32) + shade[:, :, None])/255
        cv2.putText(clean, "Signal", (29, 139), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (.1, .1, .1), 3)
        band = (4/255*np.sin(2*np.pi*(4.35*x/w-2.1*y/h)+.3)).astype(np.float32)
        data = (clean + band[:, :, None]).astype(np.float32)
        photo = np.pad(data, ((7, 11), (13, 15), (0, 0)), mode="edge")
        region = (13, 7, w, h)
        with patch("restore_photo.restore_cubic_jpeg", side_effect=lambda image, periodic: (image, {"peaks": []})):
            restored, info = restore_screen_page(photo, region)
            bypass, _ = restore_screen_page(photo, region, periodic=False)
        np.testing.assert_array_equal(bypass, photo)
        self.assertTrue(info["screen"]["subtracted"])
        np.testing.assert_allclose(info["screen"]["frequency_xy"], [4.35, -2.1], atol=.12)
        inside = restored[7:7+h, 13:13+w]
        ink = clean[:, :, 0] < .2
        np.testing.assert_array_equal(inside[ink], data[ink])
        outside = np.ones(photo.shape[:2], bool)
        outside[7:7+h, 13:13+w] = False
        np.testing.assert_array_equal(restored[outside], photo[outside])
        self.assertLess(np.mean((inside-clean)**2), .32*np.mean((data-clean)**2))


if __name__ == "__main__":
    unittest.main()
