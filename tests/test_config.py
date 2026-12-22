"""Tests for the configuration helpers."""

import unittest

from zimdt.config import DataConfig, TrainConfig, model_config, tau_ref_freq


class ConfigTests(unittest.TestCase):
    def test_tau_reference_frequency(self):
        """tau is defined at the bottom of the band by default and at the centre on request."""
        cfg = DataConfig(f_lo=400.0, f_hi=800.0)
        self.assertEqual(tau_ref_freq(cfg), 400.0)
        cfg.tau_at = "centre"
        self.assertEqual(tau_ref_freq(cfg), 600.0)

    def test_model_config_records_channel_count(self):
        cfg = model_config(256, False, DataConfig())
        self.assertEqual(cfg["n_freq"], 256)
        self.assertEqual(cfg["max_components"], 5)

    def test_defaults_are_the_published_setup(self):
        """The default training run is the one reported in the paper."""
        cfg = TrainConfig()
        self.assertEqual(cfg.total_steps, 50_000)
        self.assertEqual(cfg.batch_size, 32)
        self.assertEqual(DataConfig().alpha_range, (2.0, 6.0))


if __name__ == "__main__":
    unittest.main()
