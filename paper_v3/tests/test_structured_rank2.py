import unittest

from PIL import Image
import numpy as np

from paper_v3.src.structured_rank2 import colliding_peaks, structured_support


class StructuredRankTest(unittest.TestCase):
    def test_chromatic_print_has_no_evidence_beyond_its_material(self):
        y, x = np.mgrid[:160, :160]/160 - 0.5
        phase = 2*np.pi*(14*x + 11*y)
        wave = (0.12*np.cos(phase[..., None]+np.arange(3)*2*np.pi/3)).astype(np.float32)
        base = np.broadcast_to(0.45 + (0.06*x - 0.03*y)[..., None], wave.shape).astype(np.float32)
        mat = structured_support(base+wave, base, wave, wave, phase, 0.04)
        self.assertTrue(mat["single_material"])
        self.assertFalse(mat["predicts_elsewhere"])
        textured = base + (0.12*np.sin(2*np.pi*(2*x+y)))[..., None].astype(np.float32)
        observed = textured + wave
        self.assertTrue(structured_support(observed, textured, wave, wave, phase, 0.04)["predicts_elsewhere"])

    def test_nearby_conjugate_descriptions_of_the_same_phase(self):
        y, x = np.mgrid[:96, :96]/96 - 0.5
        peaks = [{"ky": 13., "kx": 9.}, {"ky": -13.1, "kx": -8.95}, {"ky": 9., "kx": 12.}]
        phases = [2*np.pi*(p["ky"]*y + p["kx"]*x) for p in peaks]
        self.assertEqual(colliding_peaks(peaks, phases), [True, True, False])


if __name__ == "__main__":
    unittest.main()
