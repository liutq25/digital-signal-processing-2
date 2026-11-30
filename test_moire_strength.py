"""Regression checks for per-image 8-bit energy matching."""
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER","SEQUENTIAL")
import numpy as np
from PIL import Image

from fit_moire_strength import linear_generator, match, residual_generator
from prepare_screen_pairs import contaminate
from train_moire_ablation import psnr8


class StrengthMatchingTests(unittest.TestCase):
    def test_tied_half_levels_are_distributed_deterministically(self):
        clean=np.full((64,64,3),100,np.uint8)
        captured=clean+20
        target_db=10*np.log10(255**2/30.5)
        generator=residual_generator(clean,captured)
        result,gain,ties=match(clean,generator,target_db)
        repeat,_,_=match(clean,generator,target_db)
        self.assertTrue(np.array_equal(result,repeat))
        self.assertEqual(ties,clean.size//2)
        self.assertEqual(set(np.unique(result)),{105,106})
        self.assertAlmostEqual(gain,.275,places=10)
        self.assertAlmostEqual(psnr8(result,clean),target_db,places=8)

    def test_exact_anchor_keeps_its_original_pixels(self):
        rng=np.random.default_rng(72)
        clean=rng.integers(20,220,(64,64,3),dtype=np.uint8)
        observed=np.clip(clean.astype(int)+rng.integers(-17,18,clean.shape),0,255).astype(np.uint8)
        result,gain,ties=match(clean,residual_generator(clean,observed),psnr8(observed,clean))
        self.assertEqual(gain,1)
        self.assertEqual(ties,0)
        self.assertTrue(np.array_equal(result,observed))

    def test_original_linear_light_generator_is_reproduced(self):
        rng=np.random.default_rng(95)
        target=rng.integers(0,256,(67,104,3),dtype=np.uint8)
        layer=rng.integers(0,256,(42,52,3),dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"layer.png"
            Image.fromarray(layer).save(path)
            render=linear_generator(target,path)
            self.assertTrue(np.array_equal(render(0),target))
            self.assertTrue(np.array_equal(render(.15),contaminate(target,path)[0]))


if __name__=="__main__":
    unittest.main()
