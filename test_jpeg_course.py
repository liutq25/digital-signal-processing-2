import os
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import unittest
import numpy as np
import torch

from jpeg_restoration import features, select_channels, tensor_features
from jpeg_local import residual_stripes, correct
from phase_candidate import KEYS, refine_phase
from review_scene_transfer import phase_filtered


class JPEGFeaturesTest(unittest.TestCase):
    def test_gray_noise_only_has_luminance_energy(self):
        gray = np.random.default_rng(9).normal(.5,.1,(129,135,1)).astype("float32")
        rgb = np.repeat(gray,3,axis=-1)
        t = tensor_features(features(rgb,rgb))
        yc = select_channels(t, "adapted_yc")
        self.assertAlmostEqual(float(yc[0,3,0,0]),.1,delta=.006)
        self.assertLess(float(yc[0,4].abs().max()),1e-6)
        torch.testing.assert_close(t[0,6:],torch.zeros_like(t[0,6:]))

    def test_chromatic_noise_has_low_luminance_and_nonzero_chroma(self):
        # Independent red and blue excursions, with green chosen so Y stays flat.
        red,blue=np.random.default_rng(69).normal(0,.055,(2,101,103))
        green=-(.299*red+.114*blue)/.587
        rgb=(.5+np.stack([red,green,blue],axis=-1)).astype("float32")
        yc = select_channels(tensor_features(features(rgb,rgb)), "adapted_yc")
        self.assertLess(float(yc[0,3,0,0]),1e-6)
        self.assertGreater(float(yc[0,4,0,0]),.002)

    def test_pooled_chroma_statistic_for_single_axis_noise(self):
        delta=np.random.default_rng(69).normal(0,.055,(101,103,1))
        rgb=(.5+delta*np.array([1.,-.299/.587,0.])).astype("float32")
        measured=float(features(rgb,rgb)[0,0,5])
        y=rgb.astype(float)@np.array([.299,.587,.114])
        chroma=np.stack([.564*(rgb[:,:,2]-y),.713*(rgb[:,:,0]-y)],axis=-1)
        a=chroma[:100,:102]
        detail=.5*(a[::2,::2]-a[::2,1::2]-a[1::2,::2]+a[1::2,1::2])
        absolute=np.abs(detail-np.median(detail,axis=(0,1)))
        self.assertAlmostEqual(measured,np.median(absolute)/.67448975,places=6)
        self.assertGreater(np.median(absolute[:,:,1])/.67448975,.025)


class PhaseTest(unittest.TestCase):
    def test_close_chirps_and_empty_control(self):
        h,w=91,113
        yy,xx=np.mgrid[:h,:w]
        y,x=yy/h-.5,xx/w-.5
        params=np.array([[18.,12.,1.6,-1.3,.6],[19.4,12.6,-1.2,1.4,-.5]])
        base=np.random.default_rng(61).normal(.5,.03,(h,w,3)).astype("float32")
        observed=base.copy()
        for p,offset in zip(params,([.1,.5,2.],[-.5,1.5,-1.])):
            angle=2*np.pi*(p[0]*y+p[1]*x+p[2]*y*y+p[3]*x*x+p[4]*x*y)
            observed+=.14*np.cos(angle[:,:,None]+offset)
        start=params.copy()
        start[:,2:]*=.55
        start[0,0]-=.2
        start[1,0]+=.2
        peaks=[dict(zip(KEYS,p)) for p in start]
        old=phase_filtered(observed,peaks)
        new,_,decision=refine_phase(observed,old,peaks)
        self.assertTrue(decision["accepted"])
        self.assertLess(np.mean((new-base)**2),.22*np.mean((old-base)**2))
        fallback,_,meta=refine_phase(base,base,[])
        self.assertFalse(meta["accepted"])
        np.testing.assert_array_equal(fallback,base)


class ResidualTest(unittest.TestCase):
    def test_local_fit_tracks_modulated_amplitude_and_preserves_colorless_planes(self):
        h,w=103,121
        y,x=np.mgrid[:h,:w]; y,x=y/h-.5,x/w-.5
        plane=(.5+.14*y-.18*x)[:,:,None]*np.ones(3)
        p=np.array([15.,-12.,1.1,-.9,.45])
        angle=2*np.pi*(p[0]*y+p[1]*x+p[2]*y*y+p[3]*x*x+p[4]*y*x)
        stripe=(.055+.06*x)[:,:,None]*np.cos(angle[:,:,None]+[.1,1.1,2.2])
        wave=dict(zip(KEYS,p))
        observed=(plane+stripe).astype("float32")
        fit=residual_stripes(observed,[wave])
        self.assertLess(np.mean((fit-stripe)**2),.08*np.mean(stripe**2))
        chroma=correct(observed,fit,"chroma",1.)
        lum=np.array([.299,.587,.114])
        np.testing.assert_allclose(observed@lum,chroma@lum,atol=6e-8)
        self.assertLess(np.abs(residual_stripes(plane.astype("float32"),[wave])).max(),1e-6)
        np.testing.assert_array_equal(correct(observed,residual_stripes(observed,[]),"rgb",1.),observed)


if __name__=="__main__":
    unittest.main()
