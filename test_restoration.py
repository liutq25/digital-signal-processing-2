import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import unittest
import numpy as np
from restoration import suppress_periodic, estimate_sigma, Restorer
from spectral_estimation import estimate_interference


class RestorationTests(unittest.TestCase):
    def test_quadratic_phase_and_cross_term(self):
        yy,xx=np.mgrid[:96,:128];yy,xx=yy/96-.5,xx/128-.5
        stripe=.2*np.cos(2*np.pi*(14.27*xx+9.33*yy+2.5*xx**2-1.2*yy**2+.7*xx*yy))
        noisy=(.5+stripe[:,:,None]+np.random.default_rng(31).normal(0,.025,(96,128,3))).astype('float32')
        out,peaks=estimate_interference(noisy,phase_order=2)
        self.assertEqual(len(peaks),1)
        sign=1 if peaks[0]['kx']>0 else -1
        self.assertAlmostEqual(peaks[0]['qxx']*sign,2.5,delta=.07)
        self.assertAlmostEqual(peaks[0]['qyy']*sign,-1.2,delta=.07)
        self.assertAlmostEqual(peaks[0]['qxy']*sign,.7,delta=.10)
        self.assertLess(np.mean((out-.5)**2),.0008)

    def test_offgrid_frequency_and_noise_recovery(self):
        yy,xx=np.mgrid[:96,:128]
        stripe=.2*np.sin(2*np.pi*(11.27*xx/128+7.33*yy/96))
        noisy=(.5+stripe[:,:,None]+np.random.default_rng(12).normal(0,.03,(96,128,3))).astype('float32')
        recovered,peaks=estimate_interference(noisy)
        self.assertEqual(len(peaks),1)
        self.assertAlmostEqual(abs(peaks[0]['kx']),11.27,delta=.03)
        self.assertAlmostEqual(abs(peaks[0]['ky']),7.33,delta=.03)
        self.assertLess(np.mean((recovered-.5)**2),.0011)
        coarse,_=suppress_periodic(noisy)
        self.assertLess(np.mean((recovered-.5)**2),np.mean((coarse-.5)**2)/3)

    def test_continuous_bypasses_constant(self):
        x=np.full((37,51,3),.6,dtype='float32')
        out,peaks=estimate_interference(x)
        self.assertEqual(peaks,[])
        np.testing.assert_allclose(x,out,atol=1e-6)

    def test_zero_pairs_bypasses(self):
        x=np.random.default_rng(2).normal(size=(32,48,3)).astype('float32')
        for method in [suppress_periodic,estimate_interference]:
            out,peaks=method(x,max_pairs=0)
            self.assertEqual(peaks,[])
            np.testing.assert_array_equal(out,x)

    def test_invalid_sigma_input(self):
        for x in [np.zeros((1,10,3)),np.full((16,16,3),np.nan)]:
            with self.assertRaises(ValueError):estimate_sigma(x)

    def test_constant_preserved(self):
        x = np.full((73, 91, 3), .42, dtype=np.float32)
        y, peaks = suppress_periodic(x)
        np.testing.assert_allclose(x, y, atol=1e-6)
        self.assertEqual(peaks, [])

    def test_observed_frequency_recovery(self):
        rng = np.random.default_rng(7)
        yy, xx = np.mgrid[:128, :160]
        x = .5 + .2*np.sin(2*np.pi*(17*xx/160+9*yy/128))
        y = np.repeat(x[:, :, None], 3, axis=2) + rng.normal(0, .03, (128,160,3))
        out, peaks = suppress_periodic(y)
        self.assertLess(np.mean((out-.5)**2), np.mean((y-.5)**2)/10)
        self.assertTrue(any(abs(abs(p['fx'])-17/160)<1e-8 for p in peaks))

    def test_sigma_estimator(self):
        x = np.random.default_rng(8).normal(.5, .1, (256,256,3)).astype('float32')
        self.assertAlmostEqual(estimate_sigma(x), .1, delta=.004)

    def test_cnn_shape_and_quality(self):
        model = Restorer()
        x = np.random.default_rng(9).normal(.5, .1, (37,51,3)).astype('float32')
        out = model.denoise(x, .1)
        self.assertEqual(out.shape, x.shape)
        self.assertTrue(np.isfinite(out).all())
        self.assertGreaterEqual(out.min(), 0)
        self.assertLessEqual(out.max(), 1)
        self.assertLess(np.mean((out-.5)**2), np.mean((x-.5)**2)/5)


if __name__ == '__main__':
    unittest.main()
