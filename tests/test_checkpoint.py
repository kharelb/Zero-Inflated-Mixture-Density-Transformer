"""Tests for saving and loading checkpoints and for the prediction command."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tests.helpers import N_CHAN, N_TIME, tiny_data_config, tiny_inputs, tiny_model
from zimdt.config import TrainConfig
from zimdt.predict import PRETRAINED, find_pretrained, load_model, load_pretrained
from zimdt.train import save_checkpoint


class CheckpointTests(unittest.TestCase):
    def test_round_trip_reproduces_predictions(self):
        model, (x, meta) = tiny_model(), tiny_inputs()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            save_checkpoint(path, model, None, None, step=7, best_val=-1.0,
                            data_cfg=tiny_data_config(), train_cfg=TrainConfig())
            loaded, ckpt = load_model(str(path), torch.device("cpu"))
        self.assertEqual(ckpt["step"], 7)
        a = model.predict(x, meta, mc_samples=0)["tau_ms"]
        b = loaded.predict(x, meta, mc_samples=0)["tau_ms"]
        torch.testing.assert_close(a, b)

    def test_predict_command_writes_one_row_per_spectrum(self):
        """End to end: .npy spectra in, CSV of predictions out."""
        from zimdt import predict as predict_module
        model = tiny_model()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            save_checkpoint(tmp / "m.pt", model, None, None, 0, 0.0, tiny_data_config(), TrainConfig())
            rng = np.random.default_rng(0)
            for i in range(3):
                np.save(tmp / f"burst{i}.npy", rng.standard_normal((N_CHAN, N_TIME)).astype(np.float32))
            argv = ["predict", "--checkpoint", str(tmp / "m.pt"), "--inputs", str(tmp / "burst*.npy"),
                    "--out", str(tmp / "out.csv"), "--mc-samples", "0", "--device", "cpu"]
            import sys
            old_argv, sys.argv = sys.argv, argv
            try:
                predict_module.main()
            finally:
                sys.argv = old_argv
            with open(tmp / "out.csv") as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 3)
        self.assertIn("tau_ms", rows[0])
        self.assertIn("p_ncomp_1", rows[0])


class PretrainedModelTests(unittest.TestCase):
    """The two released models can be picked by name."""

    def test_both_names_resolve_to_existing_files(self):
        for name in PRETRAINED:
            with self.subTest(model=name):
                self.assertTrue(find_pretrained(name).is_file())

    def test_unknown_name_is_rejected(self):
        with self.assertRaises(ValueError):
            find_pretrained("tiny")

    def test_fiducial_is_single_stream_and_full_has_two(self):
        fiducial, _ = load_pretrained("fiducial")
        full, _ = load_pretrained("full")
        self.assertEqual(fiducial.cfg["streams"], "time")
        self.assertEqual(full.cfg["streams"], "both")
        for model in (fiducial, full):                      # same input and output interface
            x, meta = tiny_inputs_for(model)
            pred = model.predict(x, meta, mc_samples=0)
            self.assertEqual(pred["tau_ms"].shape, (2,))


def tiny_inputs_for(model):
    """Random spectra with the channel count the model was trained on, and its metadata rows."""
    n_chan = model.cfg["n_freq"]
    x = torch.randn(2, n_chan, 200, generator=torch.Generator().manual_seed(0))
    meta = torch.tensor([[0.98304, 400.0, n_chan, 400.0 / n_chan, 600.0]] * 2)
    return x, meta


if __name__ == "__main__":
    unittest.main()
