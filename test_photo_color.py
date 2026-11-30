"""Regression tests for the real-photo color export and its optional tone correction."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageCms, ImageOps

from restore_photo import restore_photo


class PhotoColorTest(unittest.TestCase):
    def test_tagged_pixels_and_portable_render_follow_camera_profile(self):
        sample = Path(__file__).resolve().parent / "results/photo_cases/inputs/sunset.jpg"
        with Image.open(sample) as photo:
            sky = photo.crop((880, 300, 976, 364))
            p3 = photo.info["icc_profile"]
        with TemporaryDirectory() as work:
            work = Path(work)
            path = work / "sky.jpg"
            exif = Image.Exif()
            exif[274] = 6
            sky.save(path, quality=92, icc_profile=p3, exif=exif)
            with Image.open(path) as jpeg:
                expected_native = ImageOps.exif_transpose(jpeg)
            expected_srgb = ImageCms.profileToProfile(
                expected_native, ImageCms.ImageCmsProfile(BytesIO(p3)), ImageCms.createProfile("sRGB"),
                outputMode="RGB", renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC)
            self.assertFalse(np.array_equal(expected_native, expected_srgb))
            with patch("restore_photo.restore_cubic_jpeg", side_effect=lambda obs, periodic: (obs, {"peaks": []})):
                restore_photo(path, work / "out")
            with Image.open(work / "out/restored.png") as native:
                self.assertEqual(native.info["icc_profile"], p3)
                np.testing.assert_array_equal(native, expected_native)
            with Image.open(work / "out/restored_srgb.png") as portable:
                self.assertIn("sRGB", ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(BytesIO(portable.info["icc_profile"]))))
                np.testing.assert_array_equal(portable, expected_srgb)

    def test_preserve_broad_tones_only_when_nothing_was_subtracted(self):
        with TemporaryDirectory() as work:
            work = Path(work)
            path = work / "gray.jpg"
            Image.new("RGB", (40, 40), (96, 96, 96)).save(path)
            for peaks, expected, applied in (([], 96, True), ([{"ky": 12}], 112, False)):
                with self.subTest(peaks=peaks):
                    def biased(obs, periodic):
                        return obs + np.float32(16/255), {"peaks": peaks}
                    with patch("restore_photo.restore_cubic_jpeg", side_effect=biased):
                        info = restore_photo(path, work / "out", keep_tone=True)
                    self.assertEqual(info["keep_tone_applied"], applied)
                    self.assertIsNone(info["embedded_icc_sha256"])
                    with Image.open(work / "out/restored.png") as result:
                        np.testing.assert_array_equal(np.asarray(result), np.full((40, 40, 3), expected))


if __name__ == "__main__":
    unittest.main()
