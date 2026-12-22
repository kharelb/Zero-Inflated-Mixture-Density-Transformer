"""
Score several trained models on the SAME simulated test set (the ablation table).

    python -m zimdt.ablations \
        full_s0=runs/abl_full_s0/final.pt full_s1=runs/abl_full_s1/final.pt \
        time_only_s0=runs/abl_time_only_s0/final.pt ... \
        --n-batches 128 --out ablations.csv

Names ending in _s<number> are treated as seeds of the same variant: the second
table gives their mean and the spread between seeds (half the range).

Every model sees exactly the same bursts (one test set, built once from the first
checkpoint's simulator settings), so differences are due to the models, not the data.
Errors are in dex for tau and width (resolved bursts only for tau), absolute for the index.
"""

import argparse
import re

import numpy as np
import pandas as pd
import torch

from .dataset import OnTheFlyFRBDataset, build_noise_model
from .diagnose import calibrate, collect, load
from .model import count_parameters


def auc(score, label):
    """Area under the ROC curve (Mann-Whitney), label True = positive."""
    label = np.asarray(label, bool)
    pos, neg = score[label], score[~label]
    if pos.size == 0 or neg.size == 0:
        return np.nan
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return (ranks[:pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size)


def score(d, model):
    """Summary metrics of one model on the shared test set `d` (as returned by `diagnose.collect`).
    """
    res = d["resolved"]
    e_t, e_w, e_a = d["tau_err_dex"][res], d["width_err_dex"], d["alpha_err"][res]
    z_t, z_w = d["tau_z"][res], d["width_z"]
    return {
        "params": count_parameters(model),
        "tau_rmse_dex": np.sqrt(np.mean(e_t ** 2)),
        "tau_med_dex": np.median(np.abs(e_t)),
        "tau_cov68": np.mean(np.abs(z_t) < 1.0),
        "tau_cov95": np.mean(np.abs(z_t) < 1.96),
        "alpha_rmse": np.sqrt(np.mean(e_a ** 2)),
        "alpha_cov68": np.mean(np.abs(e_a) < d["alpha_sigma"][res]),
        "width_rmse_dex": np.sqrt(np.mean(e_w ** 2)),
        "width_cov68": np.mean(np.abs(z_w) < 1.0),
        "resolved_acc": np.mean((d["p_resolved"] >= 0.5) == res),
        "resolved_auc": auc(d["p_resolved"], res),
        "ncomp_acc": np.mean(d["pred_ncomp"] == d["true_ncomp_cls"]),
    }


def main():
    """Score every checkpoint on one shared simulated test set and print the per-run and per-variant tables.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="name=path/to/checkpoint.pt")
    ap.add_argument("--n-batches", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20251206, help="test-set seed (keep it fixed)")
    ap.add_argument("--calibrate-batches", type=int, default=32,
                    help="calibrate sigma on a separate set for checkpoints that are not calibrated yet")
    ap.add_argument("--mc-samples", type=int, default=0)
    ap.add_argument("--data-dir", default=None, help="override the noise-model folder")
    ap.add_argument("--out", default="ablations.csv")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)

    runs = [r.split("=", 1) for r in args.runs]
    assert all(len(r) == 2 for r in runs), "give each run as name=path"

    # one test set and one calibration set, from the first checkpoint's settings
    _, data_cfg, _ = load(runs[0][1], "cpu", args.data_dir)
    noise = build_noise_model(data_cfg)
    n_chan = data_cfg.n_chan

    def batches(seed, n):
        """Fixed set of `n` simulated batches from this seed, so different models see the same bursts."""
        return OnTheFlyFRBDataset(data_cfg, n_chan, args.batch_size, noise, seed=seed).fixed_batches(n)

    print(f"simulating {args.n_batches} test batches ({args.n_batches * args.batch_size} bursts) ...")
    test = batches(args.seed, args.n_batches)
    calib = batches(args.seed + 1, args.calibrate_batches) if args.calibrate_batches > 0 else None

    rows = []
    for name, path in runs:
        model, cfg_i, ckpt = load(path, device, args.data_dir)
        if cfg_i.n_chan != n_chan or tuple(cfg_i.dt_choices) != tuple(data_cfg.dt_choices):
            print(f"  warning: {name} was trained with different data settings")
        if calib is not None and torch.allclose(model.sigma_scale, torch.ones_like(model.sigma_scale)):
            calibrate(model, calib, device)
        d = collect(model, test, device, args.mc_samples)
        r = {"run": name, "step": ckpt.get("step"), **score(d, model)}
        rows.append(r)
        print(f"  {name:20s} tau rmse {r['tau_rmse_dex']:.3f} dex  cov68 {r['tau_cov68']:.2f}  "
              f"alpha rmse {r['alpha_rmse']:.3f}  width rmse {r['width_rmse_dex']:.3f}  "
              f"res AUC {r['resolved_auc']:.3f}  ncomp {r['ncomp_acc']:.3f}  ({r['params']:,} params)")

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    pd.set_option("display.width", 200)
    print("\nPER RUN")
    print(df.round(3).to_string(index=False))

    df["variant"] = df["run"].map(lambda s: re.sub(r"_s\d+$", "", s))
    num = [c for c in df.columns if c not in ("run", "variant", "step")]
    g = df.groupby("variant", sort=False)[num]
    mean, spread, n = g.mean(), (g.max() - g.min()) / 2, g.size()
    out = mean.round(3).astype(str) + " ± " + spread.round(3).astype(str)
    out["params"] = mean["params"].astype(int).map("{:,}".format)
    out.insert(0, "seeds", n)
    print("\nBY VARIANT (mean ± half the range between seeds)")
    print(out.to_string())
    out.to_csv(args.out.replace(".csv", "_by_variant.csv"))
    print(f"\nwritten {args.out} and {args.out.replace('.csv', '_by_variant.csv')}")


if __name__ == "__main__":
    main()
