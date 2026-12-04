"""Verify that author-padding replay preserves pixels and uses the specified RGB boundary."""
import unittest

from paper_v3.experiments.exp12_official_padding import MEAN, original_forward
import numpy as np
import torch


class CaptureIdentity(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.received = None

    def forward(self, x):
        self.received = x.clone()
        return (x + self.anchor,)


class OfficialPaddingTests(unittest.TestCase):
    def test_native_video_frame_uses_eight_rows_of_rgb_constants_per_side(self):
        image = np.random.default_rng(51).random((720, 1280, 3), dtype=np.float32)
        model = CaptureIdentity()
        np.testing.assert_array_equal(original_forward(model, image), image)
        padded = model.received[0].permute(1, 2, 0).numpy()
        self.assertEqual(padded.shape, (736, 1280, 3))
        np.testing.assert_array_equal(padded[8:-8], image)
        for border in (padded[:8], padded[-8:]):
            np.testing.assert_allclose(border, np.broadcast_to(MEAN, border.shape), rtol=0, atol=3e-8)

    def test_odd_size_preserves_origin_and_both_horizontal_edges(self):
        image = np.random.default_rng(52).random((65, 97, 3), dtype=np.float32)
        model = CaptureIdentity()
        np.testing.assert_array_equal(original_forward(model, image), image)
        padded = model.received[0].permute(1, 2, 0).numpy()
        self.assertEqual(padded.shape, (96, 128, 3))
        np.testing.assert_array_equal(padded[15:80, 15:112], image)
        for border in (padded[:, :15], padded[:, 112:]):
            np.testing.assert_allclose(border, np.broadcast_to(MEAN, border.shape), rtol=0, atol=3e-8)


if __name__ == "__main__":
    unittest.main()
