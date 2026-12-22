"""
Does the error in the scattering time depend on the burst width? (Appendix D of the paper)

    python -m analysis.width_vs_tau \
        --catalog data/catalog2/CHIME_FRB_Catalog2_20251231.csv \
        --predictions data/results/catalog2_predictions_fiducial.csv \
        --simulations data/results/simulation_diagnostics_fiducial.csv \
        --out-dir analysis_output

A wide pulse looks like a scattered one, so tau and the intrinsic width w are partly degenerate.  A
trustworthy estimator should return a tau whose error does not depend on w.

* Simulations (resolved bursts): the error in log10(tau) against the injected w and against the injected
  tau / w, where the truth is known.
* Catalog 2: the catalog gives `fitburst` widths, so the network's tau, the catalog tau and the
  residual between them are compared with the catalog width.  Both catalog numbers come from one fit,
  so a correlation between them can reflect `fitburst` as much as the sky.

All estimates are from the fiducial single-stream model.  Spearman rank correlations are used throughout.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analysis.catalog_tools import (DEFAULT_CATALOG, DEFAULT_PREDICTIONS, PAPER_STYLE, load_event_catalog,
                                    load_predictions, match_catalog, resolved_rows, rmse)

log = np.log10
RATIO_BINS = [0, 1, 2, 5, 10, 30, 1e6]


def rho(x, y) -> str:
    """Spearman correlation and its p-value as text."""
    r, p = spearmanr(x, y)
    return f"rho = {r:+.3f} (p = {p:.2g})"


def simulation_report(sims: pd.DataFrame) -> pd.DataFrame:
    """Correlations of the simulated tau error with the injected width and with tau / w."""
    res = sims[sims["resolved"] == 1]
    print(f"SIMULATIONS: {len(res)} resolved bursts")
    print(f"  tau error vs injected width     {rho(log(res.true_width_ms), res.tau_err_dex)}")
    print(f"  tau error vs injected tau/w     {rho(log(res.tau_over_width), res.tau_err_dex)}")
    print(f"  tau error vs width error        {rho(res.width_err_dex, res.tau_err_dex)}")
    bins = pd.cut(res["tau_over_width"], RATIO_BINS)
    table = res.groupby(bins, observed=True).agg(N=("tau_err_dex", "size"), mean_bias=("tau_err_dex", "mean"),
                                                 rmse=("tau_err_dex", rmse), coverage68=("tau_hit", "mean"))
    print(table.round(3).to_string())
    return table


def real_report(rows: pd.DataFrame) -> pd.DataFrame:
    """Width dependence of the network's tau on real bursts, using the catalog width."""
    rows = rows[rows["cat_width_ms"] > 0].copy()
    rows["cat_ratio"] = rows["cat_tau_ms"] / rows["cat_width_ms"]
    print(f"\nCATALOG 2: {len(rows)} resolved bursts with a catalog width")
    pairs = [("network tau vs catalog width", rows.tau_ms, rows.cat_width_ms),
             ("catalog tau vs catalog width", rows.cat_tau_ms, rows.cat_width_ms),
             ("network width vs catalog width", rows.width_ms, rows.cat_width_ms)]
    for label, a, b in pairs:
        print(f"  {label:34s} {rho(log(a), log(b))}")
    dw = log(rows.width_ms) - log(rows.cat_width_ms)
    print(f"  network width minus catalog width: median {dw.median():+.3f} dex, "
          f"{(dw.abs() < 0.3).mean():.0%} within 0.3 dex")
    print(f"  residual vs catalog width       {rho(log(rows.cat_width_ms), rows.err_dex)}")
    print(f"  residual vs catalog tau/w       {rho(log(rows.cat_ratio), rows.err_dex)}")
    quartile = pd.qcut(rows["cat_width_ms"], 4)
    print(rows.groupby(quartile, observed=True).agg(N=("err_dex", "size"), mean=("err_dex", "mean"),
                                                    rmse=("err_dex", rmse)).round(3).to_string())
    ratio = pd.cut(rows["cat_ratio"], RATIO_BINS)
    table = rows.groupby(ratio, observed=True).agg(N=("err_dex", "size"), mean=("err_dex", "mean"),
                                                   rmse=("err_dex", rmse))
    print(table.round(3).to_string())
    return rows


def binned_percentiles(x, y, edges, min_count=15):
    """Median and 16-84% range of y in log-spaced bins of x (bins with fewer than min_count bursts are skipped)."""
    centre, med, lo, hi = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        keep = (x >= a) & (x < b)
        if keep.sum() >= min_count:
            centre.append(np.sqrt(a * b))
            med.append(np.median(y[keep]))
            lo.append(np.percentile(y[keep], 16))
            hi.append(np.percentile(y[keep], 84))
    return np.array(centre), np.array(med), np.array(lo), np.array(hi)


def error_panel(axis, x, y, colour, edges, ylim, xlabel, ylabel, vline=None):
    """Scatter of an error against a log-scaled quantity, with its binned median and 16-84% range."""
    axis.scatter(x, y, s=5, c=colour, alpha=0.3, rasterized=True, lw=0)
    centre, med, lo, hi = binned_percentiles(x, y, edges)
    axis.errorbar(centre, med, yerr=[med - lo, hi - med], fmt="o-", c="k", ms=5, capsize=3, lw=1.2)
    axis.axhline(0, c="r", ls="--", lw=1)
    if vline:
        axis.axvline(vline, c="gray", ls=":", lw=1)
    axis.set_xscale("log")
    axis.set_ylim(*ylim)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.text(0.04, 0.95, rf"Spearman $\rho={spearmanr(np.log10(x), y)[0]:+.2f}$", transform=axis.transAxes, va="top")


def make_figure(sims: pd.DataFrame, real: pd.DataFrame, path):
    """Top row: simulations (injected truth).  Bottom row: real bursts (catalog width)."""
    plt.rcParams.update(PAPER_STYLE)
    sim = sims[sims["resolved"] == 1]
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 8.4))
    sim_ylabel = r"$\log_{10}(\tau_{\rm ML}/\tau_{\rm true})$"
    error_panel(ax[0, 0], sim.true_width_ms.values, sim.tau_err_dex.values, "tab:blue",
                np.logspace(np.log10(0.3), np.log10(8), 9), (-0.8, 0.8), "Injected intrinsic width $w$ (ms)", sim_ylabel)
    error_panel(ax[0, 1], sim.tau_over_width.values, sim.tau_err_dex.values, "tab:blue",
                np.logspace(-0.3, 3.2, 11), (-0.8, 0.8), r"Injected $\tau/w$", sim_ylabel, vline=1)
    ax[1, 0].scatter(real.cat_width_ms, real.tau_ms, s=5, c="tab:green", alpha=0.35, rasterized=True, lw=0)
    ax[1, 0].set_xscale("log")
    ax[1, 0].set_yscale("log")
    ax[1, 0].set_xlabel("fitburst catalog width $w$ (ms)")
    ax[1, 0].set_ylabel(r"ZI-MDT $\tau$ (ms)")
    ax[1, 0].text(0.04, 0.95, rf"Spearman $\rho={spearmanr(log(real.tau_ms), log(real.cat_width_ms))[0]:+.2f}$",
                  transform=ax[1, 0].transAxes, va="top")
    error_panel(ax[1, 1], real.cat_width_ms.values, real.err_dex.values, "tab:green",
                np.logspace(-1, np.log10(30), 9), (-1, 1), "fitburst catalog width $w$ (ms)",
                r"$\log_{10}(\tau_{\rm ML}/\tau_{\rm catalog})$")
    fig.tight_layout()
    fig.savefig(path, dpi=200, format="jpeg", pil_kwargs={"quality": 95})
    plt.close(fig)


def main():
    """Parse the command line and run the analysis described in the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalog", default=DEFAULT_CATALOG)
    parser.add_argument("--predictions", default=DEFAULT_PREDICTIONS)
    parser.add_argument("--simulations", default="data/results/simulation_diagnostics_fiducial.csv")
    parser.add_argument("--out-dir", default="analysis_output")
    args = parser.parse_args()

    sims = pd.read_csv(args.simulations)
    rows = resolved_rows(match_catalog(load_predictions(args.predictions), load_event_catalog(args.catalog)))
    simulation_report(sims)
    real = real_report(rows)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    make_figure(sims, real, out_dir / "width_tau_correlation.jpg")
    print(f"\nfigure written to {out_dir / 'width_tau_correlation.jpg'}")


if __name__ == "__main__":
    main()
