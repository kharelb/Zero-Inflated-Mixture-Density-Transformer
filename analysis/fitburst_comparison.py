"""
ZI-MDT against `fitburst` on simulated bursts (Section 3.6 of the paper).

    python -m analysis.fitburst_comparison --data-dir data/results/fitburst_comparison --out-dir results/fitburst

The inputs are written by `scripts/make_fitburst_testset.py`, `scripts/run_fitburst.py` and `python -m zimdt.predict`
(one truth file, one ZI-MDT file and several `fitburst` files per test set).  The script prints

* Table 1: R^2 and RMSE of log10(tau) for the bursts with resolved scattering, for every method and test set, with the
  bursts for which the F-test finds scattering significant (p < 0.05) counted separately, and the 95% coverage;
* the same numbers by signal-to-noise ratio and the fraction of bursts with a significant F-test;
* how often the second fit stays near its starting value;
* the runs in which `fitburst` also fits the scattering index;

and writes the three panels of Figure 14.  All scattering times are at the bottom of the band (400.195 MHz).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SETS = {
    "alpha4": "Matched index, simple pulses (alpha = 4)",
    "alpha_uniform": "Unmatched index (alpha ~ U(2, 6))",
    "alpha4_structured": "Matched index, scintillation and band-limited spectra",
}
ARMS = {"start_width": "fitburst, start at first-fit width", "start_10ms": "fitburst, start at 10 ms"}
P_SIGNIFICANT = 0.05


def r2(truth, pred):
    """Coefficient of determination of pred against truth."""
    truth, pred = np.asarray(truth, float), np.asarray(pred, float)
    return 1.0 - ((pred - truth) ** 2).sum() / ((truth - truth.mean()) ** 2).sum()


def log_stats(truth, pred):
    """R^2 and RMSE (dex) of log10(pred) against log10(truth)."""
    err = np.log10(pred) - np.log10(truth)
    return r2(np.log10(truth), np.log10(pred)), float(np.sqrt(np.mean(err ** 2)))


def load_set(data_dir: Path, key: str, arm: str) -> pd.DataFrame:
    """One row per burst: injected values, the ZI-MDT estimate and the `fitburst` fit."""
    truth = pd.read_csv(data_dir / f"{key}_truth.csv")
    ml = pd.read_csv(data_dir / f"{key}_zimdt.csv")
    fb = pd.read_csv(data_dir / f"{key}_fitburst_{arm}.csv")
    ml = ml.rename(columns={"tau_ms": "ml_tau", "tau_ms_lo": "ml_lo", "tau_ms_hi": "ml_hi", "p_resolved": "ml_pres"})
    d = truth.merge(fb, on="name", suffixes=("", "_fb")).merge(ml[["name", "ml_tau", "ml_lo", "ml_hi", "ml_pres"]], on="name")
    d["truth"] = d["tau_ms_label"]
    half = (d.ml_hi - d.ml_lo) / 2
    d["ml_lo95"] = (d.ml_tau - 1.96 * half).clip(lower=1e-3)
    d["ml_hi95"] = d.ml_tau + 1.96 * half
    d["fb_sigma"] = d.tau_ms_hi - d.tau_ms
    d["significant"] = (d.status == "ok") & (d.p_value_scattering < P_SIGNIFICANT)
    return d


def fitted(d: pd.DataFrame) -> pd.DataFrame:
    """Bursts with resolved injected scattering and a successful fit with tau > 0."""
    return d[(d.resolved == 1) & (d.status == "ok") & (d.tau_ms > 0)]


def comparison_table(data_dir: Path) -> pd.DataFrame:
    """Table 1 of the paper."""
    rows = []
    for key, title in SETS.items():
        d = load_set(data_dir, key, "start_width")
        res = d[d.resolved == 1]
        r, e = log_stats(res.truth, res.ml_tau)
        cov = np.mean((res.truth >= res.ml_lo95) & (res.truth <= res.ml_hi95))
        rows.append(dict(set=title, method="ZI-MDT", N=len(res), R2=r, RMSE=e, N_ftest=np.nan, R2_ftest=np.nan,
                         RMSE_ftest=np.nan, coverage95=cov))
        for arm, label in ARMS.items():
            d = load_set(data_dir, key, arm)
            u = fitted(d)
            g = u[u.significant]
            r, e = log_stats(u.truth, u.tau_ms)
            rg, eg = log_stats(g.truth, g.tau_ms)
            cov = np.mean((g.truth >= g.tau_ms - 1.96 * g.fb_sigma) & (g.truth <= g.tau_ms + 1.96 * g.fb_sigma))
            rows.append(dict(set=title, method=label, N=len(u), R2=r, RMSE=e, N_ftest=len(g), R2_ftest=rg,
                             RMSE_ftest=eg, coverage95=cov))
    return pd.DataFrame(rows)


def snr_table(data_dir: Path) -> pd.DataFrame:
    """Matched, simple set: accuracy and F-test detection by signal-to-noise ratio."""
    rows = []
    for arm, label in ARMS.items():
        d = load_set(data_dir, "alpha4", arm)
        for lo, hi in [(0, 10), (10, 20), (20, np.inf)]:
            res = d[(d.resolved == 1) & (d.snr > lo) & (d.snr <= hi)]
            u = fitted(res)
            r_fb, e_fb = log_stats(u.truth, u.tau_ms)
            r_ml, e_ml = log_stats(res.truth, res.ml_tau)
            rows.append(dict(method=label, snr=f"({lo}, {hi}]", N=len(res), R2_fitburst=r_fb, RMSE_fitburst=e_fb,
                             R2_zimdt=r_ml, RMSE_zimdt=e_ml, f_test_significant=res.significant.mean()))
    return pd.DataFrame(rows)


def stuck_fits(data_dir: Path) -> dict:
    """Second fit stays near its starting value: fitted tau below a third of the injected one."""
    u = fitted(load_set(data_dir, "alpha4", "start_width"))
    stuck = u[u.tau_ms < u.truth / 3]
    u10 = fitted(load_set(data_dir, "alpha4", "start_10ms"))
    return dict(n_fitted=len(u), n_stuck=len(stuck), n_stuck_not_significant=int((~stuck.significant).sum()),
                median_fitted_tau_ms=float(stuck.tau_ms.median()), median_start_ms=float(1000 * stuck.tau_start_s.median()),
                n_stuck_start_10ms=int((u10.tau_ms < u10.truth / 3).sum()),
                median_ratio_start_10ms=float((u10.tau_ms / u10.truth).median()))


def index_runs(data_dir: Path) -> dict:
    """Unmatched index: error against alpha - 4, and the run in which fitburst also fits the index."""
    u = fitted(load_set(data_dir, "alpha_uniform", "start_10ms"))
    err = np.log10(u.tau_ms) - np.log10(u.truth)
    all_fi = load_set(data_dir, "alpha_uniform", "start_10ms_fit_index")
    fi = fitted(all_fi)
    r, e = log_stats(fi.truth, fi.tau_ms)
    return dict(corr_error_alpha=float(np.corrcoef(err, u.alpha - 4)[0, 1]), fit_index_R2=r, fit_index_RMSE=e,
                corr_fitted_injected_alpha=float(np.corrcoef(-fi.scattering_index, fi.alpha)[0, 1]),
                n_unconstrained_all_bursts=int((all_fi.tau_flag == "unconstrained").sum()))


def figures(data_dir: Path, out_dir: Path):
    """The three panels of Figure 14 (matched index, simple pulses)."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif"})
    runs = {arm: fitted(load_set(data_dir, "alpha4", arm)) for arm in ARMS}
    snr = pd.concat([r.snr for r in runs.values()])
    size = lambda s: 25 + (s - snr.min()) / (snr.max() - snr.min()) * 160
    lim = [0.5, 1e3]

    def panel(u, y, yerr, colour, cmap, ylabel, cbar_label, name):

        """Scatter plot of one method against the injected tau: 95% bars, marker size set by S/N, colour by the F-test p-value or P(resolved)."""
        fig, ax = plt.subplots(figsize=(6.8, 5.6))
        ax.errorbar(u.truth, y, yerr=yerr, fmt="none", ecolor="0.7", elinewidth=1, zorder=1)
        sc = ax.scatter(u.truth, y, c=colour, cmap=cmap, vmin=0, vmax=1, s=size(u.snr), edgecolors="k", linewidths=0.4, zorder=3)
        ax.plot(lim, lim, "k--", lw=1.4, zorder=2)
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim)
        ax.set_xlabel(r"injected scattering time $\tau$ (ms, at 400 MHz)", fontsize=14)
        ax.set_ylabel(ylabel, fontsize=14)
        fig.colorbar(sc, ax=ax).set_label(cbar_label, fontsize=14)
        ax.tick_params(which="both", direction="out")
        fig.tight_layout()
        fig.savefig(out_dir / name, dpi=200, bbox_inches="tight")
        plt.close(fig)

    for arm, name in [("start_width", "fitburst_measurement_synthetic_data_low_sn.jpg"),
                      ("start_10ms", "fitburst_start10ms_synthetic_data.jpg")]:
        u = runs[arm]
        panel(u, u.tau_ms, (1.96 * u.fb_sigma).where(np.isfinite(u.fb_sigma), 0), u.p_value_scattering, "plasma",
              r"fitburst scattering time $\tau$ (ms, at 400 MHz)", r"F-test $p$-value", name)
    u = runs["start_width"]
    yerr = np.vstack([(u.ml_tau - u.ml_lo95).clip(lower=0), (u.ml_hi95 - u.ml_tau).clip(lower=0)])
    panel(u, u.ml_tau, yerr, u.ml_pres, "viridis", r"ZI-MDT scattering time $\tau$ (ms, at 400 MHz)",
          r"$P(\mathrm{resolved})$", "model_performance_synthetic_data_low_sn.jpg")


def main():
    """Print the tables and write the figure panels."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/results/fitburst_comparison")
    parser.add_argument("--out-dir", default="results/fitburst")
    args = parser.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    table = comparison_table(data_dir)
    table.to_csv(out_dir / "fitburst_comparison_table.csv", index=False)
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))
    print("\nBy signal-to-noise ratio (matched index, simple pulses)")
    print(snr_table(data_dir).round(3).to_string(index=False))
    print("\nSecond fit stuck near its starting value:", {k: round(v, 3) for k, v in stuck_fits(data_dir).items()})
    print("Unmatched index:", {k: round(v, 3) for k, v in index_runs(data_dir).items()})
    figures(data_dir, out_dir)
    print(f"\nwrote the table and three figure panels to {out_dir}")


if __name__ == "__main__":
    main()
