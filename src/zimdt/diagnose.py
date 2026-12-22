"""
Break a trained model's errors down by burst properties, on freshly simulated bursts.

    python -m zimdt.diagnose --checkpoint runs/frb_scatter/best.pt
    python -m zimdt.diagnose --checkpoint runs/frb_scatter/best.pt --n-batches 128 --out-csv diag.csv

The question it answers: is the error set by the data (faint or barely scattered
bursts cannot be measured better) or by the model?  If bright, clearly scattered,
single-component bursts are far better than the average, the limit is the data.

It can run while training is still going; it only reads the checkpoint.  The
simulator settings are taken from the checkpoint, so the bursts follow the
training distribution (use --snr-min / --snr-max to probe outside it).

Columns
-------
N          bursts in the bin              N_res   of which resolved (tau statistics)
rmse       root-mean-square error [dex]   med     median absolute error [dex]
sig        half the 68% range [dex]       cov     fraction of true values inside the
                                                  predicted 68% range (ideal 0.68)
Errors are always scored in dex so that log-normal and normal models compare.
res_acc    resolved / unresolved accuracy nc_acc  component-count accuracy
A "dex" error e means a factor 10**e: 0.04 = 10%, 0.08 = 20%, 0.11 = 29%, 0.18 = 51%.
"""

import argparse
import csv

import numpy as np
import torch

from .config import DataConfig, tau_ref_freq
from .dataset import OnTheFlyFRBDataset, build_noise_model
from .model import FRBScatteringNet


def to_device(obj, device):
    """Move every tensor in a (nested) dictionary to `device`."""
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    return obj.to(device) if torch.is_tensor(obj) else obj


def load(path, device, data_dir=None):
    """Load a checkpoint and return (model in eval mode, DataConfig, checkpoint dictionary).

    `data_dir` replaces the noise-spectra folder stored in the checkpoint; pass "" to use
    Gaussian noise.  The stored folder only exists on the machine that trained the model.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = FRBScatteringNet(ckpt["model_cfg"])
    model.load_state_dict(ckpt["model"])
    saved = dict(ckpt["data_cfg"])
    saved.setdefault("width_label", "brightest")     # checkpoints from before the label change
    saved.setdefault("tau_at", "centre")             # ... and from before tau_at existed
    saved.setdefault("alpha_range", None)            # ... and from before the index was set in config
    if saved["alpha_range"] is not None:
        saved["alpha_range"] = tuple(saved["alpha_range"])
    data_cfg = DataConfig(**saved)
    data_cfg.dt_choices = tuple(data_cfg.dt_choices)
    data_cfg.snr_range = tuple(data_cfg.snr_range)
    if data_dir is not None:
        data_cfg.data_dir = data_dir or None
    return model.to(device).eval(), data_cfg, ckpt


@torch.no_grad()
def calibrate(model, batches, device):
    """Fit the sigma scale factors on a separate set (what train.py does for final.pt)."""
    outs, encs = [], []
    for batch in batches:
        b = to_device(batch, device)
        outs.append(model(b["dynspec"], b["meta"], ts=b["ts"], pad_mask=b["pad_mask"]))
        encs.append(model.encode_targets(b["meta"], b["targets"]))
    model.calibrate_sigma({k: torch.cat([o[k] for o in outs]) for k in outs[0]},
                          {k: torch.cat([e[k] for e in encs]) for k in encs[0]})


@torch.no_grad()
def collect(model, batches, device, mc_samples):
    """Per-burst truth, predictions and errors as numpy arrays."""
    cols = {}

    def add(name, tensor):
        """Append a batch of values to the column `name`."""
        cols.setdefault(name, []).append(tensor.detach().float().cpu().numpy())

    for batch in batches:
        b = to_device(batch, device)
        pred = model.predict(b["dynspec"], b["meta"], ts=b["ts"], pad_mask=b["pad_mask"],
                             mc_samples=mc_samples)
        enc = model.encode_targets(b["meta"], b["targets"])
        tg, t_res = b["targets"], b["meta"][:, model.i_tres]
        add("snr", b["snr"])
        add("n_time", (~b["pad_mask"]).sum(1))
        add("true_tau_ms", tg["tau_ms"])
        add("true_alpha", tg["alpha"])
        add("true_width_ms", tg["width_ms"])
        add("true_ncomp", tg["n_comp"])
        add("tau_samples", tg["tau_ms"] / t_res)
        add("width_samples", tg["width_ms"] / t_res)
        add("resolved", enc["mask"][:, 0])
        add("p_resolved", pred["p_resolved"])
        add("pred_tau_ms", pred["tau_ms"])
        add("tau_sigma_dex", pred["log10_tau_sigma_dex"])
        add("pred_alpha", pred["alpha"])
        add("alpha_sigma", pred["alpha_sigma"])
        add("pred_width_ms", pred["width_ms"])
        add("width_sigma_dex", pred["log10_width_sigma_dex"])
        add("pred_ncomp", pred["n_components"])
        # coverage and standardised errors in the model's own space (dex or ms)
        add("tau_hit", ((tg["tau_ms"] >= pred["tau_ms_lo"]) & (tg["tau_ms"] <= pred["tau_ms_hi"])).float())
        add("width_hit", ((tg["width_ms"] >= pred["width_ms_lo"]) & (tg["width_ms"] <= pred["width_ms_hi"])).float())
        if model.normal:
            add("tau_z", (pred["tau_ms"] - tg["tau_ms"]) / pred["tau_ms_sigma"])
            add("width_z", (pred["width_ms"] - tg["width_ms"]) / pred["width_ms_sigma"])
        else:
            add("tau_z", (pred["log10_tau_ms"] - torch.log10(tg["tau_ms"].clamp_min(1e-12))) / pred["log10_tau_sigma_dex"])
            add("width_z", (pred["log10_width_ms"] - torch.log10(tg["width_ms"])) / pred["log10_width_sigma_dex"])
    d = {k: np.concatenate(v) for k, v in cols.items()}
    d["resolved"] = d["resolved"] > 0.5
    # the last class means "k_max or more": compare predictions with the truth capped there
    d["true_ncomp_cls"] = np.minimum(d["true_ncomp"], model.cfg["max_components"])
    d["tau_err_dex"] = np.log10(d["pred_tau_ms"]) - np.log10(np.maximum(d["true_tau_ms"], 1e-12))
    d["width_err_dex"] = np.log10(d["pred_width_ms"]) - np.log10(d["true_width_ms"])
    d["alpha_err"] = d["pred_alpha"] - d["true_alpha"]
    d["tau_over_width"] = d["true_tau_ms"] / d["true_width_ms"]
    return d


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #

def stats(err, sigma, hit):
    """rmse, median |err|, median sigma, coverage; '-' when the bin is empty."""
    if err.size == 0:
        return ["    -"] * 4
    return [f"{np.sqrt(np.mean(err ** 2)):5.3f}", f"{np.median(np.abs(err)):5.3f}",
            f"{np.median(sigma):5.3f}", f"{np.mean(hit):5.2f}"]


def row(label, d, sel):
    """One table row of statistics for the bursts selected by the boolean mask `sel`."""
    res = sel & d["resolved"]
    acc = lambda a, b: f"{np.mean(a[sel] == b[sel]):5.3f}" if sel.any() else "    -"
    return ([f"{label:>16s}", f"{sel.sum():6d}", f"{res.sum():6d}"]
            + stats(d["tau_err_dex"][res], d["tau_sigma_dex"][res], d["tau_hit"][res])
            + stats(d["width_err_dex"][sel], d["width_sigma_dex"][sel], d["width_hit"][sel])
            + [acc(d["p_resolved"] > 0.5, d["resolved"]), acc(d["pred_ncomp"], d["true_ncomp_cls"])])


HEADER = (f"{'':>16s} {'N':>6s} {'N_res':>6s} | {'tau: rmse':>9s} {'med':>5s} {'sig':>5s} {'cov':>5s}"
          f" | {'width: rmse':>11s} {'med':>5s} {'sig':>5s} {'cov':>5s} | {'res_acc':>7s} {'nc_acc':>6s}")


def print_row(cells):
    """Print a row made by `row` with the column layout of `HEADER`."""
    print(f"{cells[0]} {cells[1]} {cells[2]} | {cells[3]:>9s} {cells[4]} {cells[5]} {cells[6]}"
          f" | {cells[7]:>11s} {cells[8]} {cells[9]} {cells[10]} | {cells[11]:>7s} {cells[12]:>6s}")


def table(title, d, x, n_bins=5, base=None, categories=None):
    """Statistics in quantile bins of x (or per category), within the selection `base`."""
    base = np.ones(x.shape, dtype=bool) if base is None else base
    print(f"\n{title}\n{HEADER}")
    if categories is not None:
        for c in categories:
            print_row(row(str(c), d, base & (x == c)))
        return
    edges = np.unique(np.quantile(x[base], np.linspace(0, 1, n_bins + 1)))
    for i in range(len(edges) - 1):
        last = i == len(edges) - 2
        sel = base & (x >= edges[i]) & ((x <= edges[i + 1]) if last else (x < edges[i + 1]))
        print_row(row(f"{edges[i]:.3g} - {edges[i + 1]:.3g}", d, sel))


def alpha_table(title, d, x, n_bins=5):
    """Scattering-index statistics for resolved bursts, in quantile bins of x."""
    res = d["resolved"]
    print(f"\n{title}\n{'':>16s} {'N':>6s} | {'rmse':>5s} {'med':>5s} {'bias':>6s} {'sig':>5s} {'cov':>5s} {'corr':>5s}")
    edges = np.unique(np.quantile(x[res], np.linspace(0, 1, n_bins + 1)))
    for i in range(len(edges) - 1):
        last = i == len(edges) - 2
        sel = res & (x >= edges[i]) & ((x <= edges[i + 1]) if last else (x < edges[i + 1]))
        label = f"{edges[i]:.3g} - {edges[i + 1]:.3g}"
        if sel.sum() < 3:
            print(f"{label:>16s} {sel.sum():6d} |     -     -      -     -     -     -")
            continue
        err, sig = d["alpha_err"][sel], d["alpha_sigma"][sel]
        corr = np.corrcoef(d["pred_alpha"][sel], d["true_alpha"][sel])[0, 1]
        print(f"{label:>16s} {sel.sum():6d} | {np.sqrt(np.mean(err ** 2)):5.3f} {np.median(np.abs(err)):5.3f} "
              f"{np.mean(err):+6.3f} {np.median(sig):5.3f} {np.mean(np.abs(err) < sig):5.2f} {corr:+5.2f}")


def main():
    """Simulate a fresh test set and print the error breakdown tables (optionally save the per-burst table).
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n-batches", type=int, default=64, help="test batches to simulate")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--calibrate-batches", type=int, default=16,
                    help="extra batches used to calibrate sigma if the checkpoint is uncalibrated (0 = skip)")
    ap.add_argument("--mc-samples", type=int, default=0, help="MC-dropout passes (0 = single pass)")
    ap.add_argument("--data-dir", default=None, help="override the noise folder stored in the checkpoint ('' = Gaussian)")
    ap.add_argument("--snr-min", type=float, default=None)
    ap.add_argument("--snr-max", type=float, default=None)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out-csv", default=None, help="write the per-burst table here")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model, data_cfg, ckpt = load(args.checkpoint, device, args.data_dir)
    data_cfg.snr_range = (args.snr_min if args.snr_min is not None else data_cfg.snr_range[0],
                          args.snr_max if args.snr_max is not None else data_cfg.snr_range[1])
    noise = build_noise_model(data_cfg)
    n_chan = model.cfg["n_freq"]
    print(f"checkpoint {args.checkpoint} (step {ckpt.get('step')}), {n_chan} channels, "
          f"S/N {data_cfg.snr_range[0]:g}-{data_cfg.snr_range[1]:g}, width label '{data_cfg.width_label}', "
          f"distribution '{model.cfg['target_dist']}', tau at {tau_ref_freq(data_cfg):g} MHz")

    def batches(seed, n):
        """Fixed set of `n` simulated batches from this seed, so different models see the same bursts."""
        return OnTheFlyFRBDataset(data_cfg, n_chan, args.batch_size, noise, seed=seed).fixed_batches(n)

    if args.calibrate_batches > 0 and torch.allclose(model.sigma_scale, torch.ones_like(model.sigma_scale)):
        print(f"simulating {args.calibrate_batches} batches to calibrate sigma ...")
        calibrate(model, batches(args.seed + 1, args.calibrate_batches), device)
    print("sigma scale factors (tau, alpha, width):", [round(v, 3) for v in model.sigma_scale.tolist()])

    print(f"simulating {args.n_batches} test batches ...")
    d = collect(model, batches(args.seed, args.n_batches), device, args.mc_samples)
    res = d["resolved"]
    everything = np.ones(res.shape, dtype=bool)

    # ---------------- overall ----------------
    print(f"\nOVERALL\n{HEADER}")
    print_row(row("all bursts", d, everything))
    for name, err in [("tau (resolved)", np.abs(d["tau_err_dex"][res])), ("width", np.abs(d["width_err_dex"]))]:
        q = np.percentile(err, [50, 68, 90, 99])
        print(f"  |error| of {name:15s} 50% < {q[0]:.3f}   68% < {q[1]:.3f}   90% < {q[2]:.3f}   99% < {q[3]:.3f} dex")
    a_err, a_sig = d["alpha_err"][res], d["alpha_sigma"][res]
    print(f"  alpha (resolved): rmse {np.sqrt(np.mean(a_err ** 2)):.3f}   spread of true values "
          f"{d['true_alpha'][res].std():.3f}   median sigma {np.median(a_sig):.3f}   "
          f"cov {np.mean(np.abs(a_err) < a_sig):.2f}   corr(pred, true) "
          f"{np.corrcoef(d['pred_alpha'][res], d['true_alpha'][res])[0, 1]:+.2f}")

    # Is a Gaussian in log space (a log-normal in ms) the right shape, tails included?
    space = "ms" if model.normal else "log space"
    print(f"  shape of the errors in {space}, z = error / sigma "
          "(a correct Gaussian shape gives 0.954, 0.023, 0.023 and skew 0):")
    for name, z in [("tau (resolved)", d["tau_z"][res]), ("width", d["width_z"])]:
        skew = float(np.mean((z - z.mean()) ** 3) / z.std() ** 3)
        print(f"    {name:15s} within 2 sigma {np.mean(np.abs(z) < 2):.3f}   predicted too high by > 2 sigma "
              f"{np.mean(z > 2):.3f}   too low by > 2 sigma {np.mean(z < -2):.3f}   skew {skew:+.2f}")

    # ---------------- breakdowns ----------------
    table("BY S/N", d, d["snr"])
    table("BY NUMBER OF COMPONENTS", d, d["true_ncomp"], categories=sorted(set(d["true_ncomp"].astype(int))))
    table("BY TAU / WIDTH  (resolved accuracy shows where the threshold bites)", d, d["tau_over_width"])
    table("BY TAU IN SAMPLES", d, d["tau_samples"])
    table("BY WIDTH IN SAMPLES", d, d["width_samples"])
    table("BY NUMBER OF TIME STEPS", d, d["n_time"], n_bins=4)
    table("BY S/N, SINGLE-COMPONENT BURSTS ONLY  (the cleanest test of the data limit)",
          d, d["snr"], base=d["true_ncomp"] == 1)

    # ---------------- scattering index ----------------
    print("\nSCATTERING INDEX, resolved bursts only "
          "(bias = mean of predicted - true; corr = correlation within the bin)")
    alpha_table("INDEX BY PREDICTED SIGMA  (does a small sigma mean a small error?)", d, d["alpha_sigma"])
    alpha_table("INDEX BY S/N", d, d["snr"])
    alpha_table("INDEX BY TAU IN SAMPLES", d, d["tau_samples"])
    alpha_table("INDEX BY TAU / WIDTH", d, d["tau_over_width"])
    alpha_table("INDEX BY TRUE INDEX  (bias shows pull towards the middle of the range)", d, d["true_alpha"])

    # ---------------- scattering time at other frequencies ----------------
    # error at frequency nu = (tau error at the reference) + log10(f_ref / nu) * (index error)
    f_ref = tau_ref_freq(data_cfg)
    f_c = 0.5 * (data_cfg.f_lo + data_cfg.f_hi)
    e_tau, e_alpha = d["tau_err_dex"][res], d["alpha_err"][res]
    s_tau, s_alpha = d["tau_sigma_dex"][res], d["alpha_sigma"][res]
    rho = float(np.corrcoef(e_tau / s_tau, e_alpha / s_alpha)[0, 1])
    print(f"\nSCATTERING TIME CONVERTED TO OTHER FREQUENCIES, resolved bursts only\n"
          f"  correlation between the tau and index errors: rho = {rho:+.2f}"
          f"   ->  convert_ref_freq.py --rho {rho:.2f}\n"
          f"  'independent' ignores that correlation (rho = 0); cov is ideally 0.68\n"
          f"{'':>16s} | {'rmse':>5s} {'med':>5s} | {'independent: sig':>16s} {'cov':>5s} | {'with rho: sig':>13s} {'cov':>5s}")
    for nu in (data_cfg.f_lo, f_c, data_cfg.f_hi):
        k = np.log10(f_ref / nu)
        err = e_tau + k * e_alpha
        s_ind = np.sqrt(s_tau ** 2 + (k * s_alpha) ** 2)
        s_rho = np.sqrt(np.maximum(s_tau ** 2 + (k * s_alpha) ** 2 + 2 * rho * k * s_tau * s_alpha, 1e-12))
        print(f"{nu:12.0f} MHz | {np.sqrt(np.mean(err ** 2)):5.3f} {np.median(np.abs(err)):5.3f} | "
              f"{np.median(s_ind):16.3f} {np.mean(np.abs(err) < s_ind):5.2f} | "
              f"{np.median(s_rho):13.3f} {np.mean(np.abs(err) < s_rho):5.2f}")

    # ---------------- component confusion ----------------
    k = model.cfg["max_components"]
    print(f"\nCOMPONENT COUNT: rows = true, columns = predicted (the last row and column are '{k} or more')")
    print("        " + " ".join(f"{j:6d}" for j in range(1, k + 1)))
    for i in range(1, k + 1):
        print(f"  {i:4d}  " + " ".join(f"{int(np.sum((d['true_ncomp_cls'] == i) & (d['pred_ncomp'] == j))):6d}"
                                       for j in range(1, k + 1)))

    if args.out_csv:
        keys = list(d.keys())
        with open(args.out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(keys)
            for i in range(res.size):
                w.writerow([f"{float(d[key][i]):.6g}" for key in keys])
        print(f"\nper-burst table written to {args.out_csv}")


if __name__ == "__main__":
    main()
