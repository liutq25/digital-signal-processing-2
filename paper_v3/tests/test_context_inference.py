"""Guard the pixel coordinates used to compare crop and context inference."""
import unittest

from PIL import Image
import numpy as np
import torch

from paper_v3.src.context_inference import feature_array, predict_esdnet, surrounding_crop


class IdentityNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, image):
        return (image + self.anchor,)


class ContextInferenceTests(unittest.TestCase):
    def test_context_contains_exact_native_box_even_at_photo_corner(self):
        image = np.random.default_rng(42).random((719, 1281, 3), dtype=np.float32)
        for box in ([0, 0, 256, 256], [1025, 463, 1281, 719], [317, 219, 573, 475]):
            context, _ = surrounding_crop(image, box)
            x0, y0, x1, y1 = box
            np.testing.assert_array_equal(context[128:384, 128:384], image[y0:y1, x0:x1])
        with self.assertRaises(ValueError):
            surrounding_crop(image, [-1, 0, 255, 256])

    def test_network_padding_preserves_odd_image_origin_and_dimensions(self):
        image = np.random.default_rng(44).random((719, 1281, 3), dtype=np.float32)
        np.testing.assert_array_equal(predict_esdnet(IdentityNet(), image), image)

    def test_noise_channel_is_explicit_and_spatially_constant(self):
        image = np.zeros((32, 48, 3), np.float32)
        inputs = feature_array(image, 0.035)
        np.testing.assert_array_equal(inputs[..., :3], image)
        np.testing.assert_allclose(inputs[..., 3], 0.035)


if __name__ == "__main__":
    unittest.main()
