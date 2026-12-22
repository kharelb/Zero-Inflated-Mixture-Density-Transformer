"""Small shared pieces for the tests: a tiny model and a tiny data configuration.

Everything here runs on the CPU in a few seconds, so the whole test suite stays quick.
"""

import torch

from zimdt.config import DataConfig, model_config
from zimdt.model import ABLATIONS, FRBScatteringNet

N_CHAN = 64
N_TIME = 160


def tiny_data_config() -> DataConfig:
    """Simulator settings with no real noise spectra, short windows and 64 channels."""
    return DataConfig(data_dir=None, n_chan=N_CHAN, t_min=N_TIME, t_max=N_TIME)


def tiny_model(variant: str = "full", **overrides) -> FRBScatteringNet:
    """A small version of the network (2 layers, d_model 32) for fast tests."""
    cfg = model_config(N_CHAN, False, tiny_data_config())
    cfg.update(d_model=32, nhead=4, num_layers=2, stem_channels=8)
    cfg.update(ABLATIONS[variant])
    cfg.update(overrides)
    return FRBScatteringNet(cfg).eval()


def tiny_inputs(batch: int = 3, seed: int = 0):
    """Random spectra and the matching metadata rows (time step, bandwidth, channels, channel width, centre)."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, N_CHAN, N_TIME, generator=gen)
    bw = 400.0
    row = [0.98304, bw, N_CHAN, bw / N_CHAN, 600.0]
    return x, torch.tensor([row] * batch, dtype=torch.float32)
