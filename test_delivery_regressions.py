"""Regression tests for isolated submission, atomic audit results and batch inference."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from audit_paper_extension import audit_report
from factorial_infer import load_arm
from factorial_train import infer, input_array
from jpeg_restoration import tensor_features
import package_submission as submission
import restore_rank2 as rank2
from train_spectral_unet_jpeg import load_unet_arm


class DeliveryRegressionTests(unittest.TestCase):
    def test_audit_self_link_then_broken_link_then_missing_index(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            html = folder / "index.html"
            result = folder / "audit.json"
            def check():
                return dict(passed=True, checks=2)
            html.write_text('<a href="audit.json">Report</a>', encoding="utf-8")
            self.assertEqual(audit_report(folder, check), dict(passed=True, checks=3))
            html.write_text('<img src="missing.png">', encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "missing.png"):
                audit_report(folder, check)
            self.assertFalse(json.loads(result.read_bytes())["passed"])
            html.unlink()
            with self.assertRaises(FileNotFoundError):
                audit_report(folder, check)
            self.assertFalse(json.loads(result.read_bytes())["passed"])

    def test_archive_includes_runtime_and_failure_preserves_previous_zip(self):
        files = set(submission.collect_files())
        for name in [submission.BASE_WEIGHT, submission.SAMPLE, "third_party/dpir/network_unet.py",
                     "third_party/dpir/LICENSE", "data/paired_moire/protocol.json"]:
            self.assertIn(submission.ROOT / name, files)
        with TemporaryDirectory() as tmp:
            previous = Path(tmp) / "work.zip"
            previous.write_bytes(b"previous delivery")
            # A deliberately incomplete ZIP cannot pass the extracted CLI check.
            with self.assertRaises(subprocess.CalledProcessError):
                submission.build_archive(previous, [submission.ROOT / "restore_rank2.py"])
            self.assertEqual(previous.read_bytes(), b"previous delivery")

    def test_cached_backbones_match_original_loaders_and_invalidate_on_change(self):
        obs = np.random.default_rng(17).random((32, 32, 3), dtype=np.float32)
        batch = tensor_features(input_array(obs))
        with TemporaryDirectory() as tmp:
            weights = Path(tmp)
            for name in ["D_511.pt", "D_733.pt", "frozen_weights.json"]:
                shutil.copyfile(rank2.FACTORIAL_OUT / name, weights / name)
            rank2._inference_backbone.cache_clear()
            with patch.object(rank2, "FACTORIAL_OUT", weights), patch.object(
                rank2, "load_verified_backbone", wraps=rank2.load_verified_backbone
            ) as loader:
                for kind, seed, factory in [("course", 511, load_arm), ("course", 733, load_arm),
                                            ("unet", 511, load_unet_arm)]:
                    expected = infer(factory("D", seed), batch)
                    for _ in range(2):
                        out, _ = rank2.restore_array(obs, backbone=kind, seed=seed, periodic=False)
                        np.testing.assert_array_equal(out, expected)
                self.assertEqual(loader.call_count, 3)
                (weights / "D_511.pt").write_bytes(b"changed checkpoint")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    rank2.restore_array(obs, periodic=False)
                rank2.restore_array(obs, periodic=False, skip_cnn=True)
                self.assertEqual(loader.call_count, 4)

    def test_batch_cli_writes_one_record_per_image(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = [root / "first.png", root / "second.png"]
            for i, path in enumerate(inputs):
                Image.new("RGB", (32, 32), (80 + i, 70, 60)).save(path)
            out = root / "out"
            with patch.object(sys, "argv", ["restore_rank2.py", "--noisy", *map(str, inputs),
                                           "--no-periodic", "--out", str(out)]):
                rank2.main()
            for path in inputs:
                self.assertTrue((out / path.stem / "restored.png").is_file())
                info = json.loads((out / path.stem / "inference.json").read_bytes())
                self.assertEqual(info["weight_file"], "D_511.pt")
                self.assertEqual(info["input_sha256"], rank2.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
