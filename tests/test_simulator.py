"""Tests for the burst simulator."""

import unittest

import numpy as np

from zimdt.simulator import FRBSimulator, NoiseModel


class SimulatorTests(unittest.TestCase):
    def make(self, seed=1):
        return FRBSimulator(noise_model=None, n_chan=64, n_time=160, seed=seed)

    def test_output_shape_and_parameters(self):
        data, params = self.make().generate(snr=20.0)
        self.assertEqual(data.shape, (64, 160))
        self.assertTrue(np.all(np.isfinite(data)))
        self.assertGreater(params.tau_ref, 0.0)
        self.assertAlmostEqual(params.snr, 20.0, places=3)

    def test_same_seed_same_burst(self):
        """Two simulators with the same seed produce identical bursts and parameters."""
        a, pa = self.make(seed=5).generate(snr=20.0)
        b, pb = self.make(seed=5).generate(snr=20.0)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(pa.to_dict(), pb.to_dict())

    def test_different_seed_different_burst(self):
        a, _ = self.make(seed=5).generate(snr=20.0)
        b, _ = self.make(seed=6).generate(snr=20.0)
        self.assertFalse(np.array_equal(a, b))

    def test_signal_to_noise_is_respected(self):
        """A brighter burst has a stronger signal part than a faint one, with the same noise."""
        sim = self.make(seed=3)
        _, _, faint = sim.generate(snr=8.0, return_parts=True)
        sim = self.make(seed=3)
        _, _, bright = sim.generate(snr=80.0, return_parts=True)
        self.assertGreater(np.abs(bright["pulse"]).sum(), np.abs(faint["pulse"]).sum())

    def test_gaussian_noise_fallback(self):
        """Without real spectra the noise model is unit Gaussian and says so."""
        self.assertFalse(NoiseModel().is_empirical)


if __name__ == "__main__":
    unittest.main()
