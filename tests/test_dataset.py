"""Tests for preprocessing and the on-the-fly dataset."""

import unittest

import numpy as np
import torch

from tests.helpers import N_CHAN, N_TIME, tiny_data_config
from zimdt.dataset import OnTheFlyFRBDataset, band_profile, metadata_row, normalize_dynspec


class PreprocessingTests(unittest.TestCase):
    def test_noise_is_normalised_per_channel(self):
        rng = np.random.default_rng(0)
        data = 5.0 + 3.0 * rng.standard_normal((N_CHAN, 400))
        norm, valid = normalize_dynspec(data)
        self.assertTrue(valid.all())
        self.assertLess(abs(float(np.median(norm))), 0.05)
        self.assertAlmostEqual(float(norm.std()), 1.0, delta=0.1)

    def test_masked_channels_become_zero(self):
        """A channel that is all zeros (flagged RFI) must not produce NaNs or enter the profile."""
        rng = np.random.default_rng(1)
        data = rng.standard_normal((N_CHAN, 200))
        data[10] = 0.0
        norm, valid = normalize_dynspec(data)
        self.assertTrue(np.all(np.isfinite(norm)))
        self.assertTrue(np.all(norm[10] == 0.0))
        self.assertEqual(band_profile(norm, valid).shape, (200,))

    def test_band_profile_has_unit_variance_noise(self):
        rng = np.random.default_rng(2)
        norm, valid = normalize_dynspec(rng.standard_normal((N_CHAN, 2000)))
        self.assertAlmostEqual(float(band_profile(norm, valid).std()), 1.0, delta=0.1)

    def test_metadata_row_order(self):
        row = metadata_row(0.98304, 400.0, 800.0, 256)
        np.testing.assert_allclose(row, [0.98304, 400.0, 256.0, 400.0 / 256.0, 600.0], rtol=1e-6)


class DatasetTests(unittest.TestCase):
    def dataset(self, seed=0):
        return OnTheFlyFRBDataset(tiny_data_config(), N_CHAN, batch_size=4, noise_model=None, seed=seed)

    def test_batch_contents(self):
        batch = self.dataset().fixed_batches(1)[0]
        self.assertEqual(tuple(batch["dynspec"].shape), (4, 1, N_CHAN, N_TIME))  # (burst, 1, channel, time)
        for key in ("tau_ms", "alpha", "width_ms", "n_comp"):
            self.assertEqual(len(batch["targets"][key]), 4)
        self.assertTrue(torch.isfinite(batch["dynspec"]).all())

    def test_fixed_batches_are_reproducible(self):
        a = self.dataset(seed=9).fixed_batches(2)
        b = self.dataset(seed=9).fixed_batches(2)
        for x, y in zip(a, b):
            torch.testing.assert_close(x["dynspec"], y["dynspec"])
            torch.testing.assert_close(x["targets"]["tau_ms"], y["targets"]["tau_ms"])

    def test_alpha_labels_stay_in_training_range(self):
        batch = self.dataset().fixed_batches(3)
        alphas = torch.cat([b["targets"]["alpha"] for b in batch])
        self.assertTrue(((alphas >= 2.0) & (alphas <= 6.0)).all())


if __name__ == "__main__":
    unittest.main()
