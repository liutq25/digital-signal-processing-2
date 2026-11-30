import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import unittest
import numpy as np
from scipy.stats import truncnorm
from censored_restoration import censored_moments,refine_censored,estimate_middle_sigma
from optimized_tiling import denoise_tiled_optimized,_axis_cores
from tiny_cnn import CourseRestorer


class CensoredTests(unittest.TestCase):
    def test_conditional_moments_against_truncated_normal(self):
        obs=np.array([0.,0.,0.,1.,1.,1.,.42]); mean=np.array([-.2,.1,.7,.3,.9,1.2,.6]); sigma=.17
        latent,var=censored_moments(obs,mean,sigma)
        for i in range(6):
            a,b=(-np.inf,-mean[i]/sigma) if obs[i]==0 else ((1-mean[i])/sigma,np.inf)
            expected_mean,expected_var=truncnorm.stats(a,b,loc=mean[i],scale=sigma,moments='mv')
            self.assertAlmostEqual(latent[i],expected_mean,places=10)
            self.assertAlmostEqual(var[i],expected_var,places=10)
        self.assertEqual(latent[-1],obs[-1]); self.assertEqual(var[-1],0)

    def test_remote_tails_and_validation(self):
        obs=np.array([0.,1.]); mean=np.array([30.,-30.])
        latent,var=censored_moments(obs,mean,.1)
        self.assertTrue(np.isfinite(latent).all()); self.assertTrue(np.isfinite(var).all())
        self.assertLessEqual(latent[0],0); self.assertGreaterEqual(latent[1],1)
        for args in [(obs,mean,np.nan),(obs,mean,-.1),(np.array([1.1]),np.array([1.]),.1)]:
            with self.assertRaises(ValueError): censored_moments(*args)

    def test_middle_estimation_and_fallback(self):
        rng=np.random.default_rng(7601); observation=rng.normal(.5,.12,(128,160,3)).clip(0,1).astype('float32')
        sigma,info=estimate_middle_sigma(observation,observation,np.full_like(observation,.5))
        self.assertAlmostEqual(sigma,.12,delta=.006); self.assertGreater(info['samples'],1000)
        _,fallback=estimate_middle_sigma(observation,observation,np.zeros_like(observation))
        self.assertEqual(fallback['method'],'global_Haar_MAD_fallback')

    def test_zero_iterations_and_invalid_censored_input(self):
        obs=np.full((32,32,3),.5,dtype='float32')
        out,info=refine_censored(obs,obs,[],lambda a,s:a,iterations=0)
        np.testing.assert_array_equal(out,obs); self.assertEqual(info['iterations_run'],0)
        with self.assertRaises(ValueError):refine_censored(obs+1,obs,[],lambda a,s:a)
        with self.assertRaises(ValueError):refine_censored(obs,obs,[],lambda a,s:a,iterations=-1)

    def test_partition_covers_exactly_and_bounds_context(self):
        for size in (1,16,99,128,401,473,512,768,1025):
            for halo in (0,16,192):
                cores=_axis_cores(size,128,halo); coverage=np.zeros(size)
                for start,end,cstart,cend in cores:
                    coverage[start:end]+=1
                    self.assertLessEqual(cend-cstart,128+2*halo)
                    self.assertEqual(cstart%8,0)
                    if cend!=size:self.assertEqual(cend%8,0)
                    if cstart:self.assertGreaterEqual(start-cstart,halo)
                    if cend!=size:self.assertGreaterEqual(cend-end,halo)
                np.testing.assert_array_equal(coverage,np.ones(size))

    def test_actual_course_cnn_boundary_merge_consistency(self):
        model=CourseRestorer(); image=np.random.default_rng(945).normal(.5,.1,(99,137,3)).astype('float32')
        full=model.denoise(image,.1)
        output,info=denoise_tiled_optimized(model,image,.1,32,16,True)
        np.testing.assert_allclose(output,full,atol=2e-6,rtol=1e-5)
        self.assertLess(info['cnn_calls'],4*5); self.assertLessEqual(max(info['max_input_shape']),64)
        for bad in ({'tile_size':True},{'tile_size':7},{'halo':1},{'sigma':np.nan}):
            args=dict(sigma=.1,tile_size=32,halo=16); args.update(bad)
            with self.assertRaises(ValueError):denoise_tiled_optimized(model,image,**args)


if __name__=='__main__':unittest.main()
