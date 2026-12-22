"""Tests for the network: every ablation variant builds, runs and behaves sensibly."""

import unittest

import torch

from tests.helpers import tiny_inputs, tiny_model
from zimdt.model import ABLATIONS, count_parameters


class ModelTests(unittest.TestCase):
    def test_every_variant_runs(self):
        x, meta = tiny_inputs()
        for name in ABLATIONS:
            with self.subTest(variant=name):
                pred = tiny_model(name).predict(x, meta, mc_samples=0)
                self.assertEqual(pred["tau_ms"].shape, (3,))
                self.assertTrue(torch.isfinite(pred["tau_ms"]).all())

    def test_output_ranges(self):
        pred = tiny_model().predict(*tiny_inputs(), mc_samples=0)
        self.assertTrue(((pred["p_resolved"] >= 0) & (pred["p_resolved"] <= 1)).all())
        self.assertTrue((pred["tau_ms_lo"] <= pred["tau_ms_hi"]).all())
        self.assertTrue((pred["width_ms_lo"] <= pred["width_ms_hi"]).all())
        probs = pred["n_components_probs"]
        torch.testing.assert_close(probs.sum(dim=1), torch.ones(3))

    def test_prediction_is_deterministic_without_dropout(self):
        model, (x, meta) = tiny_model(), tiny_inputs()
        a = model.predict(x, meta, mc_samples=0)["tau_ms"]
        b = model.predict(x, meta, mc_samples=0)["tau_ms"]
        torch.testing.assert_close(a, b)

    def test_mc_dropout_adds_spread_to_uncertainty(self):
        """Averaging dropout passes widens the reported interval compared with one pass."""
        model, (x, meta) = tiny_model(), tiny_inputs()
        torch.manual_seed(0)
        single = model.predict(x, meta, mc_samples=0)["log10_tau_sigma_dex"]
        torch.manual_seed(0)
        mc = model.predict(x, meta, mc_samples=10)["log10_tau_sigma_dex"]
        self.assertTrue((mc >= single - 1e-6).all())

    def test_time_only_has_fewer_parameters_than_full(self):
        """Dropping a stream removes weights; the paper's time-only model adds layers to compensate."""
        self.assertLess(count_parameters(tiny_model("time_only")), count_parameters(tiny_model("full")))

    def test_batch_items_do_not_interact(self):
        """Predictions for one burst do not depend on what else is in the batch."""
        model, (x, meta) = tiny_model(), tiny_inputs(batch=3)
        alone = model.predict(x[:1], meta[:1], mc_samples=0)["tau_ms"]
        together = model.predict(x, meta, mc_samples=0)["tau_ms"][:1]
        torch.testing.assert_close(alone, together, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
