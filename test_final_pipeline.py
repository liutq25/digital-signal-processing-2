import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import unittest
import numpy as np
from joint_spectral import estimate_interference_joint
from tiny_cnn import CourseRestorer
from final_restoration import denoise_tiled


class FinalPipelineTests(unittest.TestCase):
    def pair(self, spacing):
        h, w = 128, 160; y, x = np.mgrid[:h, :w]; y, x = y/h-.5, x/w-.5
        stripe = np.zeros((h, w, 3)); rng = np.random.default_rng(991)
        for ky, kx, qy, qx, qxy in [(21.5,-26.6,-2.5,-.8,-1.1), (21.5+spacing,-26.2,-1.7,-2.2,1.)]:
            phase = 2*np.pi*(ky*y+kx*x+qy*y*y+qx*x*x+qxy*x*y)
            stripe += rng.uniform(.08,.20,3)*np.cos(phase[:,:,None]+rng.uniform(-np.pi,np.pi,3))
        observation = .5+stripe+rng.normal(0,.2,stripe.shape)
        return observation, stripe

    def test_close_pairs_including_merged_peak(self):
        for spacing in (1., 1.5, 2., 2.6):
            with self.subTest(spacing=spacing):
                image, stripe = self.pair(spacing)
                result, peaks = estimate_interference_joint(image)
                self.assertEqual(len(peaks), 2)
                self.assertLess(np.mean((image-result-stripe)**2), .00015)

    def test_constant_and_gaussian_bypass(self):
        for sigma in (0., .1, .2):
            image = np.random.default_rng(54).normal(.5, sigma, (96,128,3)).astype('float32')
            result, peaks = estimate_interference_joint(image)
            self.assertEqual(peaks, [])
            np.testing.assert_array_equal(result, image)

    def test_localized_texture_protected(self):
        y, x = np.mgrid[:128,:160]
        stripe = .2*np.cos(2*np.pi*(17.3*x/160+11.2*y/128))
        stripe[(y>=64)|(x>=80)] = 0
        image = .5+stripe[:,:,None]+np.random.default_rng(90).normal(0,.02,(128,160,3))
        _, peaks = estimate_interference_joint(image)
        self.assertEqual(peaks, [])

    def test_invalid_input_and_zero_component_budget(self):
        image = np.zeros((32,32,3), dtype='float32')
        result, peaks = estimate_interference_joint(image, max_pairs=0)
        np.testing.assert_array_equal(result, image); self.assertEqual(peaks, [])
        for bad in ({'threshold':float('nan')}, {'candidate_limit':1.2}, {'max_pairs':-1}):
            with self.assertRaises(ValueError): estimate_interference_joint(image, **bad)

    def test_trained_cnn_quality_and_tiling(self):
        model = CourseRestorer()
        image = np.random.default_rng(16).normal(.5, .1, (99,137,3)).astype('float32')
        full = model.denoise(image, .1)
        self.assertLess(np.mean((full-.5)**2), np.mean((image-.5)**2)/5)
        tiled = denoise_tiled(model, image, .1, tile_size=32, halo=16)
        np.testing.assert_allclose(full, tiled, atol=2e-6, rtol=1e-5)
        self.assertEqual(full.shape, image.shape)


if __name__ == '__main__':
    unittest.main()
