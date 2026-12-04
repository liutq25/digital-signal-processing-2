"""Protect capture weighting and paired-device resampling in the diagnostic audit."""
import unittest

from paper_v3.experiments.exp12_context_audit import pooled
import numpy as np


def record(group, family, gain):
    return dict(group=group, family=family, views=[dict(
        scores={"input": {"psnr": 20.0}, "method": {"psnr": 20.0 + gain}},
        alignment={"usable": True})])


def summarize(rows):
    return pooled(rows, "psnr", ("input", "method"), (("method", "input"),))


class ContextStatisticsTests(unittest.TestCase):
    def test_duplicating_a_family_does_not_increase_its_weight(self):
        rows = [record("A", "a1", 1), record("A", "a2", 3), record("B", "b1", 8)]
        original = summarize(rows)
        duplicated = summarize(rows + [record("A", "a1", 1)] * 7)
        # Equal source-group means: ((1+3)/2 + 8)/2 = 5, not a capture-weighted mean.
        self.assertAlmostEqual(original["differences"]["method_vs_input"]["mean"], 5.0)
        self.assertEqual(original["means"], duplicated["means"])
        self.assertEqual(original["differences"], duplicated["differences"])

    def test_identical_second_device_does_not_artificially_shrink_interval(self):
        one = [record("phone_A", f"sequence_{i}", gain) for i, gain in enumerate([-3, -1, 1, 5])]
        paired = one + [{**r, "group": "phone_B"} for r in one]
        first = summarize(one)["differences"]["method_vs_input"]
        second = summarize(paired)["differences"]["method_vs_input"]
        self.assertEqual(first["mean"], second["mean"])
        np.testing.assert_allclose(first["ci95"], second["ci95"], rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
