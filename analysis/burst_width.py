"""
The intrinsic burst width: recovery on simulations and agreement with `fitburst` and baseband (Section 3.12 of the paper).

    python -m analysis.burst_width \
        --catalog data/catalog2/CHIME_FRB_Catalog2_20251231.csv \
        --predictions data/results/catalog2_predictions_fiducial.csv \
        --simulations data/results/simulation_diagnostics_fiducial.csv \
        --baseband-catalog data/baseband/basecat1_catalog.json \
        --out-dir analysis_output

"Width" is the Gaussian sigma of the intrinsic pulse (for simulated multi-component bursts the fluence-weighted
mean over components).  Three comparisons are made, all for the fiducial model:

1. Simulations: the predicted width against the injected one, in bins of S/N, width, number of components
   and tau / w.
2. Catalog 2: the predicted width against the `fitburst` width.  Every event has one, whether or not its
   scattering is resolved.  The simulator draws widths between 0.3 and 5 samples (0.295-4.91 ms), so the
   comparison is made over all events and, separately, over the events whose catalog width lies inside that
   range, since the network cannot be expected to extrapolate.
3. Baseband: single-component events whose baseband width lies inside the trained range.  Both the network and
   `fitburst` are compared with it, which tells whether a disagreement between them favours one of the two.
   The baseband widths (tens of microseconds for many bursts) are mostly below the resolution of the
   total-intensity data, so this is a rank-order and slope check, not an absolute calibration.

The catalog `fitburst` width is a model-fit value, not a measurement of the true width.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analysis.catalog_tools import (DEFAULT_CATALOG, DEFAULT_PREDICTIONS, PAPER_STYLE, load_event_catalog,
                                    load_predictions, match_catalog, r2_score, rmse)

log = np.log10
SAMPLE_MS = 0.98304
WIDTH_RANGE_MS = (0.3 * SAMPLE_MS, 5.0 * SAMPLE_MS)    # injected widths of the simulator, 0.3 to 5 samples


def robust_sigma(x) -> float:
    """Scatter from the median absolute deviation (equal to the standard deviation for a Gaussian)."""
    x = np.asarray(x, dtype=float)
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def agreement(label: str, truth, pred) -> dict:
    """Agreement of predicted widths with a reference, in log10: R^2, rank correlation, offset, scatter, slope."""
    truth, pred = np.asarray(truth, dtype=float), np.asarray(pred, dtype=float)
    diff = log(pred) - log(truth)
    return {"group": label, "N": len(truth), "rho": spearmanr(truth, pred)[0], "R2": r2_score(log(truth), log(pred)),
            "RMSE_dex": rmse(diff), "median_dex": float(np.median(diff)), "robust_sigma_dex": robust_sigma(diff),
            "within_0.3dex": float((np.abs(diff) < 0.3).mean()), "slope": float(np.polyfit(log(truth), log(pred), 1)[0])}


def simulation_table(sims: pd.DataFrame) -> pd.DataFrame:
    """Width recovery on simulations, overall and by regime.  R^2 is only meaningful for wide groups."""
    def row(label, d):
        """Error statistics of one group of simulated bursts."""
        err = d["width_err_dex"]
        return {"group": label, "N": len(d), "RMSE_dex": rmse(err), "mean_dex": err.mean(), "median_dex": err.median(),
                "coverage68": float((d["width_z"].abs() < 1).mean()), "sigma_dex": d["width_sigma_dex"].median()}
    rows = [row("all", sims), row("resolved", sims[sims.resolved == 1]), row("unresolved", sims[sims.resolved == 0])]
    for low, high in [(8, 15), (15, 30), (30, 60), (60, np.inf)]:
        rows.append(row(f"S/N {low:g}-{high:g}", sims[(sims.snr >= low) & (sims.snr < high)]))
    for low, high in [(0.2, 0.5), (0.5, 1), (1, 2), (2, 5)]:
        rows.append(row(f"injected w {low:g}-{high:g} ms", sims[(sims.true_width_ms >= low) & (sims.true_width_ms < high)]))
    rows += [row("1 component", sims[sims.true_ncomp == 1]), row("2 components", sims[sims.true_ncomp == 2]),
             row(">=3 components", sims[sims.true_ncomp >= 3])]
    resolved = sims[sims.resolved == 1]
    for low, high in [(0, 2), (2, 5), (5, 30), (30, np.inf)]:
        rows.append(row(f"resolved, tau/w {low:g}-{high:g}", resolved[(resolved.tau_over_width >= low) & (resolved.tau_over_width < high)]))
    return pd.DataFrame(rows)


def real_table(events: pd.DataFrame) -> pd.DataFrame:
    """Agreement of the network's width with the catalog `fitburst` width, in the regimes of the paper."""
    inside = events[events["in_range"]]
    rows = [agreement("all events", events.cat_width_ms, events.width_ms),
            agreement("catalog width inside trained range", inside.cat_width_ms, inside.width_ms)]
    below, above = events[events.cat_width_ms < WIDTH_RANGE_MS[0]], events[events.cat_width_ms > WIDTH_RANGE_MS[1]]
    rows += [agreement("catalog width below range", below.cat_width_ms, below.width_ms),
             agreement("catalog width above range", above.cat_width_ms, above.width_ms)]
    for label, mask in [("catalog-resolved", inside.cat_resolved), ("catalog-unresolved", ~inside.cat_resolved),
                        ("one-off", ~inside.is_repeater), ("repeater", inside.is_repeater),
                        ("one component", inside.n_subbursts == 1), ("several components", inside.n_subbursts > 1),
                        ("S/N < 12", inside.snr_fitb < 12), ("S/N 12-30", inside.snr_fitb.between(12, 30, inclusive="left")),
                        ("S/N >= 30", inside.snr_fitb >= 30)]:
        rows.append(agreement("inside range, " + label, inside[mask].cat_width_ms, inside[mask].width_ms))
    return pd.DataFrame(rows)


def load_baseband_widths(path: str) -> pd.DataFrame:
    """Baseband width [ms] per burst, for bursts with exactly one baseband component."""
    table = pd.DataFrame(json.load(open(path)))
    single = table["Widths(s)"].map(lambda w: isinstance(w, list) and len(w) == 1)
    return pd.DataFrame({"frb_name": table["tns_name"][single],
                         "bb_width_ms": table["Widths(s)"][single].map(lambda w: w[0] * 1e3)})


def baseband_comparison(events: pd.DataFrame, baseband_path: str, event_map_path: str, seed: int = 3):
    """
    Network and `fitburst` widths against the baseband width of single-component bursts whose baseband
    width is inside the trained range.  Returns the table of both comparisons, the 95% bootstrap interval of
    the slope difference (fitburst minus network) and the joined data.
    """
    names = pd.read_csv(event_map_path).drop_duplicates("event_id")[["event_id", "frb_name"]]
    joined = events.merge(names, on="event_id").merge(load_baseband_widths(baseband_path), on="frb_name")
    joined = joined[joined.bb_width_ms.between(*WIDTH_RANGE_MS)]
    rows = [agreement("network vs baseband", joined.bb_width_ms, joined.width_ms),
            agreement("fitburst vs baseband", joined.bb_width_ms, joined.cat_width_ms),
            agreement("network vs fitburst (same bursts)", joined.cat_width_ms, joined.width_ms)]
    rng = np.random.default_rng(seed)
    x, net, fit = log(joined.bb_width_ms.to_numpy()), log(joined.width_ms.to_numpy()), log(joined.cat_width_ms.to_numpy())
    diffs = []
    for _ in range(4000):
        k = rng.integers(0, len(x), len(x))
        diffs.append(np.polyfit(x[k], fit[k], 1)[0] - np.polyfit(x[k], net[k], 1)[0])
    return pd.DataFrame(rows), tuple(np.percentile(diffs, [2.5, 97.5])), joined


def binned(x, y, edges, min_count=15):
    """Median and 16-84% range of y in log-spaced bins of x."""
    centre, med, lo, hi = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        keep = (x >= a) & (x < b)
        if keep.sum() >= min_count:
            centre.append(np.sqrt(a * b))
            med.append(np.median(y[keep]))
            lo.append(np.percentile(y[keep], 16))
            hi.append(np.percentile(y[keep], 84))
    return np.array(centre), np.array(med), np.array(lo), np.array(hi)


def make_figure(sims, events, baseband, path):
    """Four panels: simulations, Catalog 2, error against width for both, and the baseband comparison."""
    plt.rcParams.update(PAPER_STYLE)
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 8.4))
    lims, edges = (0.1, 30), np.logspace(np.log10(0.2), np.log10(8), 11)
    for a in ax[0]:
        a.axvspan(*WIDTH_RANGE_MS, color="0.9", zorder=0)
        a.plot(lims, lims, "k--", lw=1)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlim(*lims)
        a.set_ylim(*lims)
        a.set_ylabel(r"ZI-MDT width $w$ (ms)")

    ax[0, 0].scatter(sims.true_width_ms, sims.pred_width_ms, s=5, c="tab:blue", alpha=0.3, rasterized=True, lw=0)
    ax[0, 0].set_xlim(0.2, 8)
    ax[0, 0].set_ylim(0.2, 8)
    ax[0, 0].set_xlabel("Injected width $w$ (ms)")
    ax[0, 0].text(0.04, 0.95, rf"$R^2={r2_score(log(sims.true_width_ms), log(sims.pred_width_ms)):.2f}$, $N={len(sims)}$",
                  transform=ax[0, 0].transAxes, va="top")

    ax[0, 1].scatter(events.cat_width_ms, events.width_ms, s=5, c="tab:green", alpha=0.3, rasterized=True, lw=0)
    ax[0, 1].set_xlim(0.03, 30)
    ax[0, 1].set_ylim(0.2, 8)
    ax[0, 1].set_xlabel(r"fitburst catalog width $w$ (ms)")
    inside = events[events.in_range]
    ax[0, 1].text(0.04, 0.95, rf"inside the shaded range: $R^2={r2_score(log(inside.cat_width_ms), log(inside.width_ms)):.2f}$, "
                              rf"$N={len(inside)}$", transform=ax[0, 1].transAxes, va="top", fontsize=9.5)

    for x, y, colour, label in [(sims.true_width_ms.to_numpy(), sims.width_err_dex.to_numpy(), "tab:blue", "simulations (vs. injected)"),
                                (events.cat_width_ms.to_numpy(), events.dw.to_numpy(), "tab:green", "Catalog 2 (vs. fitburst)")]:
        centre, med, lo, hi = binned(x, y, edges)
        ax[1, 0].errorbar(centre * (0.97 if colour == "tab:blue" else 1.03), med, yerr=[med - lo, hi - med], fmt="o-", c=colour,
                          capsize=3, ms=5, label=label)
    ax[1, 0].axvspan(*WIDTH_RANGE_MS, color="0.9", zorder=0)
    ax[1, 0].axhline(0, c="r", ls="--", lw=1)
    ax[1, 0].set_xscale("log")
    ax[1, 0].set_ylim(-0.9, 0.9)
    ax[1, 0].set_xlabel("Injected or catalog width $w$ (ms)")
    ax[1, 0].set_ylabel(r"$\log_{10}(w_{\rm ML}/w_{\rm reference})$")
    ax[1, 0].legend(frameon=False, fontsize=9, loc="upper right")

    lim = (0.1, 6)
    ax[1, 1].plot(lim, lim, "k--", lw=1)
    ax[1, 1].scatter(baseband.bb_width_ms, baseband.cat_width_ms, s=26, c="tab:orange", edgecolor="k", lw=0.4, label="fitburst", zorder=3)
    ax[1, 1].scatter(baseband.bb_width_ms, baseband.width_ms, s=26, c="tab:green", edgecolor="k", lw=0.4, label="ZI-MDT", zorder=3)
    for column, colour in (("cat_width_ms", "tab:orange"), ("width_ms", "tab:green")):
        slope, intercept = np.polyfit(log(baseband.bb_width_ms), log(baseband[column]), 1)
        xs = np.logspace(np.log10(0.3), np.log10(4.9), 20)
        ax[1, 1].plot(xs, 10 ** (intercept + slope * log(xs)), c=colour, lw=2, label=f"fit, slope {slope:.2f}")
    ax[1, 1].set_xscale("log")
    ax[1, 1].set_yscale("log")
    ax[1, 1].set_xlim(*lim)
    ax[1, 1].set_ylim(*lim)
    ax[1, 1].set_xlabel("Baseband width $w$ (ms)")
    ax[1, 1].set_ylabel(r"Total-intensity width $w$ (ms)")
    ax[1, 1].legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, format="jpeg", pil_kwargs={"quality": 95})
    plt.close(fig)


def main():
    """Parse the command line, print the width analysis and write the figure."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalog", default=DEFAULT_CATALOG)
    parser.add_argument("--predictions", default=DEFAULT_PREDICTIONS)
    parser.add_argument("--simulations", default="data/results/simulation_diagnostics_fiducial.csv")
    parser.add_argument("--baseband-catalog", default="data/baseband/basecat1_catalog.json")
    parser.add_argument("--event-map", default="data/baseband/baseband_event_map.csv")
    parser.add_argument("--out-dir", default="analysis_output")
    args = parser.parse_args()
    pd.set_option("display.width", 200)

    sims = pd.read_csv(args.simulations)
    print(f"SIMULATIONS: {len(sims)} bursts, injected widths {sims.true_width_ms.min():.3f} to {sims.true_width_ms.max():.3f} ms")
    sim_table = simulation_table(sims)
    print(sim_table.round(3).to_string(index=False))
    print("overall:", {k: round(v, 3) if isinstance(v, float) else v for k, v in
                       agreement("sim", sims.true_width_ms, sims.pred_width_ms).items()})

    events = match_catalog(load_predictions(args.predictions), load_event_catalog(args.catalog))
    events = events[(events.cat_width_ms > 0) & (events.width_ms > 0)].copy()
    events["dw"] = log(events.width_ms) - log(events.cat_width_ms)
    events["in_range"] = events.cat_width_ms.between(*WIDTH_RANGE_MS)
    print(f"\nCATALOG 2: {len(events)} events with a catalog width; catalog widths below the trained range "
          f"{(events.cat_width_ms < WIDTH_RANGE_MS[0]).mean():.1%}, above {(events.cat_width_ms > WIDTH_RANGE_MS[1]).mean():.1%}")
    inside = events[events.in_range]
    print(f"median fractional catalog width uncertainty {np.median(inside.cat_width_err_ms / inside.cat_width_ms):.3f}; "
          f"68% interval of the network contains the catalog width for "
          f"{((inside.cat_width_ms >= inside.width_ms_lo) & (inside.cat_width_ms <= inside.width_ms_hi)).mean():.2f} "
          f"of the in-range events")
    real = real_table(events)
    print(real.round(3).to_string(index=False))

    baseband_table, slope_ci, joined = baseband_comparison(events, args.baseband_catalog, args.event_map)
    print(f"\nBASEBAND: {len(joined)} single-component events with a baseband width inside the trained range")
    print(baseband_table.round(3).to_string(index=False))
    print(f"slope(fitburst vs baseband) - slope(network vs baseband): 95% bootstrap interval {slope_ci[0]:.2f} to {slope_ci[1]:.2f}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sim_table.to_csv(out_dir / "width_simulations.csv", index=False)
    real.to_csv(out_dir / "width_catalog2.csv", index=False)
    make_figure(sims, events, joined, out_dir / "width_catalog2.jpg")
    print(f"\nfigure written to {out_dir / 'width_catalog2.jpg'}")


if __name__ == "__main__":
    main()
