"""
Scattering index alpha of Catalog 2 bursts and how far it can be trusted (Section 3.10 of the paper).

    python -m analysis.scattering_index \
        --catalog data/catalog2/CHIME_FRB_Catalog2_20251231.csv \
        --predictions data/results/catalog2_predictions_fiducial_run2.csv \
        --simulations data/results/simulation_diagnostics_fiducial.csv \
        --fixed-alpha-simulations data/results/simulation_diagnostics_fiducial_fixed_alpha{3,4,5}.csv

Catalog 2 has no scattering index, so there is nothing to compare with.  Instead the simulations
serve as the reference and the script asks where the estimates can be trusted:

1. In simulations alpha is recovered well only for resolved bursts with tau >= 10 ms and S/N >= 20.
   The same cut on the catalog (using the `fitburst` S/N) gives the "high-fidelity" sample.
2. When the network's predicted uncertainty sigma_alpha is large, the estimate reverts to the middle
   of the training range (alpha = 4 for a uniform 2-6 prior), whatever the true value.  The shrinkage
   table shows this with simulations that have a single injected index (3, 4 or 5).
3. Only the confident estimates (sigma_alpha < 0.5) are informative.  Their distribution is
   compared with simulations using a Kolmogorov-Smirnov test.

The baseband check of Section 3.10 is not part of this script.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr

from analysis.catalog_tools import DEFAULT_CATALOG, load_event_catalog, load_predictions, match_catalog

SIGMA_EDGES = [0, 0.4, 0.6, 0.8, 1.0, 3]
SIGMA_LABELS = ["<0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0", ">1.0"]
CONFIDENT = 0.5            # sigma_alpha below this counts as a confident estimate
MIN_TAU_MS, MIN_SNR = 10.0, 20.0


def high_fidelity_real(events: pd.DataFrame) -> pd.DataFrame:
    """Catalog bursts the network calls resolved with tau >= 10 ms and (fitburst) S/N >= 20."""
    resolved = events[events["p_resolved"] > 0.5]
    return resolved[(resolved["tau_ms"] >= MIN_TAU_MS) & (resolved["snr_fitb"] >= MIN_SNR)].copy()


def high_fidelity_sim(sims: pd.DataFrame) -> pd.DataFrame:
    """The same selection for simulated bursts (their S/N is the injected one)."""
    return sims[(sims["p_resolved"] > 0.5) & (sims["pred_tau_ms"] >= MIN_TAU_MS) & (sims["snr"] >= MIN_SNR)].copy()


def sigma_bins(sample: pd.DataFrame) -> pd.Series:
    """Bin label of each burst's predicted alpha uncertainty."""
    return pd.cut(sample["alpha_sigma"], SIGMA_EDGES, labels=SIGMA_LABELS)


def shrinkage_table(real: pd.DataFrame, fixed: dict) -> pd.DataFrame:
    """
    Median alpha in bins of sigma_alpha for the catalog and for simulations with one injected index.
    Where sigma_alpha is large all the simulated medians converge to about 4.  `f_sim` is the
    fraction of simulated bursts per bin, pooling the runs with injected index 3, 4 and 5.
    """
    pooled = pd.concat([high_fidelity_sim(sims) for sims in fixed.values()])
    by_bin = real.groupby(sigma_bins(real), observed=False)
    table = pd.DataFrame({
        "N": by_bin.size(),
        "f_catalog": by_bin.size() / len(real),
        "f_sim": pooled.groupby(sigma_bins(pooled), observed=False).size() / len(pooled),
        "median_catalog": by_bin["alpha"].median(),
    })
    for injected, sims in fixed.items():
        sims = high_fidelity_sim(sims)
        table[f"sim_alpha{injected:g}"] = sims.groupby(sigma_bins(sims), observed=False)["pred_alpha"].median()
    return table


def confident_subset_report(real: pd.DataFrame, sim_pool: pd.DataFrame, fixed: dict) -> dict:
    """Distribution of the confident (sigma_alpha < 0.5) estimates and how it compares with simulations."""
    sure = real[real["alpha_sigma"] < CONFIDENT]
    sim_sure = sim_pool[sim_pool["alpha_sigma"] < CONFIDENT]
    report = {
        "N": len(sure), "fraction_of_sample": len(sure) / len(real),
        "median": sure["alpha"].median(), "p16": sure["alpha"].quantile(0.16), "p84": sure["alpha"].quantile(0.84),
        "std": sure["alpha"].std(),
        "KS_p_vs_uniform_2_6": ks_2samp(sure["alpha"], sim_sure["pred_alpha"]).pvalue,
    }
    for injected, sims in fixed.items():
        fixed_sure = high_fidelity_sim(sims).query("alpha_sigma < @CONFIDENT")
        report[f"KS_p_vs_fixed_{injected:g}"] = ks_2samp(sure["alpha"], fixed_sure["pred_alpha"]).pvalue
        report[f"std_fixed_{injected:g}"] = fixed_sure["pred_alpha"].std()
    for name, column in (("S/N", "snr_fitb"), ("tau", "tau_ms"), ("DM", "dm_fitb")):
        rho, p = spearmanr(np.log10(sure[column].dropna()), sure.loc[sure[column].notna(), "alpha"])
        report[f"spearman_alpha_vs_{name}"] = (rho, p)
    return report


def main():
    """Parse the command line and run the analysis described in the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalog", default=DEFAULT_CATALOG)
    parser.add_argument("--predictions", default="data/results/catalog2_predictions_fiducial_run2.csv")
    parser.add_argument("--simulations", default="data/results/simulation_diagnostics_fiducial.csv")
    parser.add_argument("--fixed-alpha-simulations", nargs=3,
                        default=[f"data/results/simulation_diagnostics_fiducial_fixed_alpha{a}.csv" for a in (3, 4, 5)],
                        help="simulations with the injected index fixed at 3, 4 and 5 (in this order)")
    parser.add_argument("--out-dir", default="analysis_output")
    args = parser.parse_args()

    events = match_catalog(load_predictions(args.predictions), load_event_catalog(args.catalog))
    real = high_fidelity_real(events)
    sims = pd.read_csv(args.simulations)
    sim_pool = high_fidelity_sim(sims)
    fixed = {float(a): pd.read_csv(path) for a, path in zip((3, 4, 5), args.fixed_alpha_simulations)}

    n_resolved = int((events["p_resolved"] > 0.5).sum())
    sources = real[real["is_repeater"]]["repeater_name"].nunique()
    print(f"{n_resolved} bursts classified as resolved; high-fidelity sample N={len(real)} "
          f"({int((~real['is_repeater']).sum())} one-off, {int(real['is_repeater'].sum())} repeater bursts "
          f"from {sources} sources)\n")

    # In simulations, alpha is accurate when the network is confident.
    sim_res = sims[(sims["p_resolved"] > 0.5) & (sims["pred_tau_ms"] >= MIN_TAU_MS) & (sims["snr"] >= MIN_SNR)]
    sim_sure = sim_res[sim_res["alpha_sigma"] < CONFIDENT]
    err = sim_sure["pred_alpha"] - sim_sure["true_alpha"]
    r2 = 1 - (err ** 2).sum() / ((sim_sure["true_alpha"] - sim_sure["true_alpha"].mean()) ** 2).sum()
    print(f"simulations, sigma_alpha < {CONFIDENT}: N={len(sim_sure)} of {len(sim_res)}, R2={r2:.2f}, "
          f"RMSE={np.sqrt((err ** 2).mean()):.2f}, bias={err.mean():+.3f}")

    print(f"\nreal bursts with sigma_alpha > 0.8: {(real['alpha_sigma'] > 0.8).mean():.2f}   "
          f"simulations: {(sim_pool['alpha_sigma'] > 0.8).mean():.2f}")
    for low, high in ((20, 30), (30, 50), (50, 1e5)):
        r = real[(real.snr_fitb >= low) & (real.snr_fitb < high)]
        s = sim_pool[(sim_pool.snr >= low) & (sim_pool.snr < high)]
        print(f"  fraction with sigma_alpha < 0.5, S/N {low:g}-{high:g}: catalog {(r.alpha_sigma < CONFIDENT).mean():.2f} "
              f"(N={len(r)}), simulations {(s.alpha_sigma < CONFIDENT).mean():.2f}")

    rng = np.random.default_rng(0)
    medians = [np.median(rng.choice(real["alpha"].to_numpy(), len(real))) for _ in range(3000)]
    print(f"\nwhole sample: median alpha {real['alpha'].median():.2f}, bootstrap 95% interval "
          f"{np.percentile(medians, 2.5):.2f} to {np.percentile(medians, 97.5):.2f}, std {real['alpha'].std():.2f}")

    shrink = shrinkage_table(real, fixed)
    print("\nSHRINKAGE TOWARDS alpha = 4 (median alpha in bins of sigma_alpha)")
    print(shrink.round(2).to_string())

    report = confident_subset_report(real, sim_pool, fixed)
    print("\nCONFIDENT SUBSET (sigma_alpha < 0.5)")
    for key, value in report.items():
        print(f"  {key:28s} {value if isinstance(value, tuple) else round(float(value), 4)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shrink.to_csv(out_dir / "alpha_shrinkage_table.csv")


if __name__ == "__main__":
    main()
