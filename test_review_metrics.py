"""Regressions for localization, experiment isolation, and ambiguous periodic content."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import json
import sys

import numpy as np
from PIL import Image

import restore_rank2
import color_guard_moire
from run_paper_supplements import match_ccd_columns
from run_v2_universality_study import create_run_directory
from restore_rank2 import restore_array
from color_guard_moire import accepts, color_shift


class ReviewMetricsTest(unittest.TestCase):
    def test_dsp_only_respects_color_limit_without_loading_model(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, output = root / "input.png", root / "output.png"
            raw = np.full((20, 24, 3), 100, dtype=np.uint8)
            candidate = raw + 9
            Image.fromarray(raw).save(source)
            with patch.object(color_guard_moire, "weights_info", side_effect=AssertionError("loaded CNN")), \
                    patch.object(color_guard_moire, "frequency_input", return_value=candidate):
                for limit, expected in ((8, raw), (9, candidate)):
                    meta = color_guard_moire.restore(source, output, limit, dsp_only=True)
                    with Image.open(output) as saved:
                        np.testing.assert_array_equal(np.asarray(saved), expected)
                    self.assertEqual(meta["mode"], "dsp-only")
                    self.assertEqual(meta["stage_seconds"]["cnn"], 0.0)

    def test_local_mask_preserves_only_selected_oriented_pixels(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            data = np.random.default_rng(51).integers(16, 230, (32, 48, 3), dtype=np.uint8)
            exif = Image.Exif()
            exif[274] = 6
            source, stencil = root / "pattern.jpg", root / "mask.png"
            Image.fromarray(data).save(source, exif=exif)
            keep = np.zeros((48,32), dtype=bool)
            keep[3:39, 4:27] = True
            Image.fromarray(keep.astype(np.uint8)*255).save(stencil)
            obs = restore_rank2.read_rgb_safe(source)[0]
            ordinary, _ = restore_array(obs, periodic=False)
            with patch.object(sys, "argv", ["restore_rank2.py", "--noisy", str(source), "--no-periodic",
                                            "--protect-mask", str(stencil), "--out", str(root/"out")]):
                restore_rank2.main()
            with Image.open(root / "out/restored.png") as f:
                saved = np.array(f)
            np.testing.assert_array_equal(saved[keep], np.rint(obs[keep]*255).astype(np.uint8))
            np.testing.assert_array_equal(saved[~keep], np.rint(ordinary[~keep]*255).astype(np.uint8))
            meta = json.loads((root/"out/inference.json").read_bytes())
            self.assertEqual(meta["protected_pixels"], int(keep.sum()))
            self.assertEqual(meta["protect_mask_sha256"], restore_rank2.sha256(stencil.read_bytes()).hexdigest())

    def test_mask_reader_rejects_wrong_size_and_ambiguous_gray(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "mask.png"
            Image.new("L", (8, 5), 128).save(path)
            with self.assertRaisesRegex(ValueError, "size"):
                restore_rank2.read_protection_mask(path, (5,8))
            with self.assertRaisesRegex(ValueError, "white"):
                restore_rank2.read_protection_mask(path, (8,5))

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
