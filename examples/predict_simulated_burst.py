"""
Quick start: simulate a scattered burst, run the released model on it, compare with the truth.

    python examples/predict_simulated_burst.py
    python examples/predict_simulated_burst.py --snr 40 --tau 25 --alpha 4.4
    python examples/predict_simulated_burst.py --model full

The simulator uses unit Gaussian noise here (no real CHIME spectra are needed), so this
is an easier case than real data.  tau is given at the bottom of the CHIME band, the
reference frequency of the model.
"""

import argparse

import numpy as np
import torch

from zimdt.config import DataConfig, tau_ref_freq
from zimdt.dataset import band_profile, metadata_row, normalize_dynspec
from zimdt.model import pad_batch
from zimdt.predict import PRETRAINED, load_model, load_pretrained
from zimdt.simulator import FRBSimulator


def main():
    """Simulate one burst, predict its parameters and print them next to the truth."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(PRETRAINED), default="fiducial",
                        help="released model: single-stream 'fiducial' or two-stream 'full'")
    parser.add_argument("--checkpoint", default=None, help="your own checkpoint (overrides --model)")
    parser.add_argument("--snr", type=float, default=30.0, help="signal-to-noise ratio of the burst")
    parser.add_argument("--tau", type=float, default=20.0, help="scattering time at the reference frequency [ms]")
    parser.add_argument("--alpha", type=float, default=4.0, help="scattering index")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    if args.checkpoint:
        model, ckpt = load_model(args.checkpoint, torch.device("cpu"))
    else:
        model, ckpt = load_pretrained(args.model)
    dc = ckpt["data_cfg"]
    n_chan = model.cfg["n_freq"]
    ref_mhz = tau_ref_freq(DataConfig(f_lo=dc["f_lo"], f_hi=dc["f_hi"], tau_at=dc.get("tau_at", "centre")))

    # One burst on the grid the model was trained on, with the scattering we ask for.
    sim = FRBSimulator(n_chan=n_chan, n_time=300, f_lo=dc["f_lo"], f_hi=dc["f_hi"],
                       dt=dc["dt_choices"][0], nu_ref=ref_mhz, seed=args.seed)
    truth = sim.pulse_model.sample_params(sim.rng, allow_multicomponent=False, tau_range=(args.tau, args.tau))
    truth.alpha_sc = args.alpha
    data, truth = sim.generate(params=truth, snr=args.snr)

    # Same preprocessing as in training: per-channel normalisation plus the band-summed profile.
    norm, valid = normalize_dynspec(data, dc.get("norm_off_pulse_bins"))
    x, ts, pad = pad_batch([torch.from_numpy(norm)], [torch.from_numpy(band_profile(norm, valid))])
    meta = torch.from_numpy(metadata_row(dc["dt_choices"][0], dc["f_lo"], dc["f_hi"], n_chan))[None]

    torch.manual_seed(0)
    pred = model.predict(x, meta, ts=ts, pad_mask=pad, mc_samples=20)

    print(f"scattering times refer to {ref_mhz:.1f} MHz\n")
    print(f"P(resolved)          {pred['p_resolved'].item():.3f}")
    print(f"tau   [ms]  true {truth.tau_ref:8.2f}   predicted {pred['tau_ms'].item():8.2f} "
          f"(68%: {pred['tau_ms_lo'].item():.2f} to {pred['tau_ms_hi'].item():.2f})")
    print(f"alpha       true {truth.alpha_sc:8.2f}   predicted {pred['alpha'].item():8.2f} "
          f"+/- {pred['alpha_sigma'].item():.2f}")
    print(f"width [ms]  true {np.mean(truth.sigma):8.2f}   predicted {pred['width_ms'].item():8.2f}")
    print(f"components  true {truth.n_components:8d}   predicted {pred['n_components'].item():8d}")


if __name__ == "__main__":
    main()
