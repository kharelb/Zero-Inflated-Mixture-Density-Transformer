"""
Apply a trained model to dynamic spectra stored as 2-D .npy files (n_chan, n_time).

    python -m zimdt.predict --model fiducial --inputs "bursts/*.npy" --out predictions.csv
    python -m zimdt.predict --model full     --inputs "bursts/*.npy" --out predictions.csv
    python -m zimdt.predict --checkpoint runs/frb_scatter/final.pt --inputs "bursts/*.npy"

`--model` picks one of the two released models: "fiducial" is the single-stream (time-token) model
used for every result in the paper, and "full" is the two-stream model with cross-attention from
the ablation study.  `--checkpoint` loads any checkpoint you trained yourself.

The spectra must have the channel count and channel order the model was trained
with; the number of time steps can be anything.  Preprocessing is the same
per-channel normalisation used in training.  Telescope settings default to the
values stored in the checkpoint and can be overridden.

When p_resolved is low, report tau as an upper limit (tau_ms_upper_limit) and
ignore tau_ms and alpha.
"""

import argparse
import csv
import glob
import os
from pathlib import Path

import numpy as np
import torch

from .config import DataConfig, tau_ref_freq
from .dataset import band_profile, metadata_row, normalize_dynspec
from .model import FRBScatteringNet, pad_batch


# The two released models and the files that hold them (see checkpoints/README.md).
PRETRAINED = {
    "fiducial": "zimdt_fiducial.pt",    # single stream, 22 layers: the model of the paper
    "full": "zimdt_two_stream.pt",      # time and frequency streams with cross-attention
}


def find_pretrained(name: str) -> Path:
    """
    Path of a released checkpoint, "fiducial" or "full".

    Looks in the folder named by the ZIMDT_CHECKPOINTS environment variable, then in `checkpoints/`
    of the current directory, then in the `checkpoints/` folder of the repository this package
    was installed from (an editable install, `pip install -e .`).
    """
    if name not in PRETRAINED:
        raise ValueError(f"unknown model {name!r}; choose one of {sorted(PRETRAINED)}")
    folders = [os.environ.get("ZIMDT_CHECKPOINTS"), "checkpoints", Path(__file__).resolve().parents[2] / "checkpoints"]
    for folder in filter(None, folders):
        path = Path(folder) / PRETRAINED[name]
        if path.is_file():
            return path
    raise FileNotFoundError(f"{PRETRAINED[name]} not found.  Run from the repository root, or set ZIMDT_CHECKPOINTS "
                            f"to the folder that holds it.")


def load_pretrained(name: str = "fiducial", device="cpu"):
    """Load one of the released models by name ("fiducial" or "full"); returns (model, checkpoint)."""
    return load_model(str(find_pretrained(name)), torch.device(device))


def load_model(path: str, device):
    """Load a checkpoint and return (model in eval mode, the raw checkpoint dictionary)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = FRBScatteringNet(ckpt["model_cfg"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


def main():
    """Normalise each input spectrum, run the network and write one CSV row per spectrum.

    Dropout stays active for `--mc-samples` passes (Monte Carlo dropout), and the spread of
    the means across passes is added to the predicted variance.  Use `--mc-samples 0` for a
    single deterministic pass.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", choices=sorted(PRETRAINED),
                        help="released model: 'fiducial' (single stream, used in the paper) or 'full' (two streams)")
    source.add_argument("--checkpoint", help="path to a checkpoint you trained yourself")
    ap.add_argument("--inputs", required=True, nargs="+", help=".npy files or glob patterns")
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--dt-ms", type=float, default=None, help="time resolution of the inputs")
    ap.add_argument("--f-lo", type=float, default=None, help="bottom of the band [MHz]")
    ap.add_argument("--f-hi", type=float, default=None, help="top of the band [MHz]")
    ap.add_argument("--mc-samples", type=int, default=20, help="MC-dropout passes (0 = single pass)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    checkpoint = args.checkpoint or str(find_pretrained(args.model))
    model, ckpt = load_model(checkpoint, device)
    print(f"model: {checkpoint}")
    dc = ckpt["data_cfg"]
    dt = args.dt_ms if args.dt_ms is not None else dc["dt_choices"][0]
    f_lo = args.f_lo if args.f_lo is not None else dc["f_lo"]
    f_hi = args.f_hi if args.f_hi is not None else dc["f_hi"]
    n_freq = model.cfg["n_freq"]
    off_bins = dc.get("norm_off_pulse_bins")
    # frequency the scattering time refers to (band centre for checkpoints from before tau_at existed)
    ref_mhz = tau_ref_freq(DataConfig(f_lo=dc["f_lo"], f_hi=dc["f_hi"], tau_at=dc.get("tau_at", "centre")))
    print(f"scattering times are at {ref_mhz:g} MHz")

    files = sorted({f for pattern in args.inputs for f in glob.glob(pattern)})
    if not files:
        raise SystemExit("No input files found.")

    k_max = model.cfg["max_components"]
    header = ["file", "p_resolved", "tau_ms", "tau_ms_lo", "tau_ms_hi", "tau_ms_upper_limit",
              "alpha", "alpha_sigma", "width_ms", "width_ms_lo", "width_ms_hi",
              "n_components"] + [f"p_ncomp_{k}" for k in range(1, k_max)] + [f"p_ncomp_{k_max}plus"] \
             + ["n_components_label", "tau_ref_mhz"]
    scalar_keys = header[1:11]

    rows = []
    for start in range(0, len(files), args.batch_size):
        names, specs, profiles = [], [], []
        for path in files[start:start + args.batch_size]:
            data = np.load(path, allow_pickle=False)
            if data.ndim != 2 or data.shape[0] != n_freq:
                print(f"skipped {path}: shape {data.shape}, expected ({n_freq}, n_time)")
                continue
            norm, valid = normalize_dynspec(data, off_bins)
            names.append(path)
            specs.append(torch.from_numpy(norm))
            profiles.append(torch.from_numpy(band_profile(norm, valid)))
        if not names:
            continue

        x, ts, pad = pad_batch(specs, profiles)
        meta = torch.from_numpy(np.tile(metadata_row(dt, f_lo, f_hi, n_freq), (len(names), 1)))
        pred = model.predict(x.to(device), meta.to(device), ts=ts.to(device),
                             pad_mask=pad.to(device), mc_samples=args.mc_samples)
        pred = {k: v.cpu() for k, v in pred.items()}
        for i, name in enumerate(names):
            rows.append([name]
                        + [f"{pred[k][i].item():.6g}" for k in scalar_keys]
                        + [int(pred["n_components"][i])]
                        + [f"{p:.4f}" for p in pred["n_components_probs"][i].tolist()]
                        + [f"{int(pred['n_components'][i])}" + ("+" if int(pred["n_components"][i]) == k_max else "")]
                        + [f"{ref_mhz:g}"])

    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"wrote {len(rows)} predictions to {args.out}")


if __name__ == "__main__":
    main()
