import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import unittest
import numpy as np
from robust_spectral import _projection, _joint_projection, estimate_interference_robust


class RobustSpectralTests(unittest.TestCase):
    def test_projection_gradient_matches_finite_difference(self):
        rng = np.random.default_rng(42)
        xy = rng.uniform(-.5, .5, (1000, 2)); y, x = xy.T
        features = np.column_stack((y, x, y*y, x*x, y*x))
        plane = np.column_stack((np.ones(len(x)), x, y))
        target = rng.normal(size=(len(x), 3)); weights = rng.uniform(.05, 1, len(x))
        parameters = np.array([12.3, 9.7, 2.2, -1.8, .9])
        _, gradient = _projection(features, plane, target, weights, parameters, gradient=True)
        numerical = []
        for i in range(5):
            delta = np.eye(5)[i]*1e-5
            numerical.append((_projection(features, plane, target, weights, parameters+delta)[0]
                              -_projection(features, plane, target, weights, parameters-delta)[0])/2e-5)
        np.testing.assert_allclose(gradient, numerical, rtol=2e-4, atol=1e-8)

    def test_joint_projection_gradient(self):
        rng = np.random.default_rng(61)
        y, x = rng.uniform(-.5, .5, (2, 800))
        features = np.column_stack((y, x, y*y, x*x, y*x))
        plane = np.column_stack((np.ones(len(x)), x, y))
        target = rng.normal(size=(len(x), 3)); weights = rng.uniform(.05, 1, len(x))
        parameters = np.array([12.3, 9.7, 2.2, -1.8, .9, -8.2, 15.7, -.8, 1.1, -.4])
        _, gradient = _joint_projection(features, plane, target, weights, parameters, gradient=True)
        numerical = []
        for i in range(10):
            delta = np.eye(10)[i]*1e-5
            numerical.append((_joint_projection(features, plane, target, weights, parameters+delta)[0]
                              -_joint_projection(features, plane, target, weights, parameters-delta)[0])/2e-5)
        np.testing.assert_allclose(gradient, numerical, rtol=2e-4, atol=1e-8)

    def test_three_chirps_with_channel_dependent_phase(self):
        h, w = 128, 160; yy, xx = np.mgrid[:h, :w]; y, x = yy/h-.5, xx/w-.5
        rng = np.random.default_rng(81); stripe = np.zeros((h, w, 3))
        for ky, kx, qyy, qxx, qxy in [(34.3, 26.9, 2.9, .13, -1.49),
                                      (-12.65, 21.87, -1.54, -2.59, 1.21),
                                      (-19.93, 32.34, -2.1, -2.55, .33)]:
            phase = 2*np.pi*(ky*y+kx*x+qyy*y*y+qxx*x*x+qxy*x*y)
            stripe += rng.uniform(.1, .2, 3)*np.cos(phase[:, :, None]+rng.uniform(-np.pi, np.pi, 3))
        noise = rng.normal(0, .2, stripe.shape)
        observation = .5+stripe+noise
        out, peaks = estimate_interference_robust(observation)
        self.assertEqual(len(peaks), 3)
        self.assertLess(np.mean((observation-out-stripe)**2), .00015)
        self.assertTrue(all(p['coherent_blocks'] >= 3 for p in peaks))

    def test_no_false_subtraction_for_gaussian_or_constant(self):
        constant = np.full((96, 128, 3), .5, dtype='float32')
        noisy = constant+np.random.default_rng(123).normal(0, .2, constant.shape).astype('float32')
        for image in (constant, noisy):
            output, peaks = estimate_interference_robust(image)
            self.assertEqual(peaks, [])
            np.testing.assert_array_equal(output, image)

    def test_spatially_localized_pattern_is_rejected(self):
        h, w = 128, 160; yy, xx = np.mgrid[:h, :w]
        stripe = .2*np.cos(2*np.pi*(17.3*xx/w+11.2*yy/h))
        stripe[(yy >= h//2) | (xx >= w//2)] = 0
        image = .5+stripe[:, :, None]+np.random.default_rng(90).normal(0, .02, (h, w, 3))
        _, peaks = estimate_interference_robust(image)
        self.assertEqual(peaks, [])

    def test_subsample_bound_and_invalid_inputs(self):
        yy, xx = np.mgrid[:96, :128]
        stripe = .2*np.cos(2*np.pi*(15.3*xx/128+9.7*yy/96))
        _, peaks = estimate_interference_robust(np.repeat((.5+stripe)[:, :, None], 3, axis=2), sample_limit=4000)
        self.assertEqual(len(peaks), 1)
        self.assertLessEqual(peaks[0]['fit_samples'], 4000)
        for kwargs in ({'threshold':float('nan')}, {'max_pairs':1.5}, {'sample_limit':1}):
            with self.assertRaises(ValueError):
                estimate_interference_robust(np.zeros((32, 32, 3)), **kwargs)


if __name__ == '__main__':
    unittest.main()
