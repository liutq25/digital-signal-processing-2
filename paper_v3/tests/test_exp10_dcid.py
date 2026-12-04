"""Checks for registration sign, reference masks and the unit of replication in Exp10."""
import unittest

from paper_v3.experiments import exp10_dcid as study
import numpy as np


class DcidEvaluationTests(unittest.TestCase):
    def test_offset_checks_use_observation_coordinates(self):
        rng = np.random.default_rng(74)
        ref = rng.random((256, 256, 3), dtype=np.float32)
        recovered = study.alignment(np.roll(ref, (-3, 4), axis=(0, 1)), ref)
        self.assertEqual((recovered["dx"], recovered["dy"]), (4, -3))
        self.assertFalse(recovered["usable"])
        self.assertTrue(study.alignment(ref, ref)["usable"])

    def test_flat_reference_has_no_texture_measurement(self):
        ref = np.full((256, 256, 3), 0.4, np.float32)
        obs = ref.copy()
        obs[:, ::4, 0] += 0.15
        masks = study.reference_masks(ref)
        metrics = study.measure(obs, ref, masks)
        self.assertIsNone(metrics["texture_psnr"])
        self.assertGreater(metrics["flat_chroma_rms"], 0)
        self.assertFalse(study.alignment(obs, ref)["usable"])

    def test_crops_and_duplicate_families_do_not_get_extra_votes(self):
        def view(delta, aligned):
            scores = {m: {k: (delta if m == "exp9" else 0.0) for k in study.METRICS} for m in study.METHODS}
            return {"alignment": {"usable": aligned}, "scores": scores}

        rows = [
            dict(group="a", family="shared", views=[view(4, True), view(0, False)]),
            dict(group="a", family="shared", views=[view(0, True)]),
            dict(group="a", family="distinct", views=[view(3, True)]),
            dict(group="b", family="shared", views=[view(6, True)]),
        ]
        full = study.pooled(study.capture_means(rows), "psnr")
        # A averages to (mean(2,0) + 3)/2=2. B averages to 6.
        self.assertEqual(full["differences"]["exp9_vs_cnn"]["mean"], 4)
        self.assertEqual((full["families"], full["captures"]), (2, 4))
        restricted = study.pooled(study.capture_means(rows, aligned=True), "psnr")
        self.assertEqual(restricted["means"]["exp9"], 4.25)


if __name__ == "__main__":
    unittest.main()
