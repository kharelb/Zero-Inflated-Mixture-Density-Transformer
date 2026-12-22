"""
Number of components on Catalog 2 (Section 3.11 of the paper).

    python -m analysis.n_components \
        --catalog data/catalog2/CHIME_FRB_Catalog2_20251231.csv \
        --predictions data/results/catalog2_predictions_fiducial_run2.csv \
        --simulations data/results/simulation_diagnostics_fiducial.csv \
        --out-dir analysis_output

The catalog gives no true component count, only the number of sub-bursts that `fitburst` fitted, so
this is a comparison with `fitburst`, not a measurement of accuracy.  Because 92% of the events have a
single component, the question asked here is binary: does the network separate multi-component events
(two or more sub-bursts) from single-component ones?  Printed and plotted:
  * the confusion between the catalog and network counts, and the binary scores;
  * recall and false-flag rate by S/N, next to the same numbers on simulations;
  * recall against the smallest gap between a burst's sub-bursts;
  * false flags against the network's width and scattering time;
  * how well tau agrees with the catalog in each group.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from analysis.catalog_tools import (DEFAULT_CATALOG, PAPER_STYLE, load_event_catalog, load_predictions, match_catalog,
                                    r2_score, rmse, smallest_subburst_gap, wilson_interval)

SNR_BINS = [(0, 20), (20, 30), (30, 50), (50, 1e5)]
GAP_BINS = [-1, 5, 10, 20, 50, 1e4]            # ms
WIDTH_BINS = [0, 0.5, 1, 2, 5]                 # ms
TAU_BINS = [0, 3, 10, 30, 300]                 # ms


def prepare(predictions_path: str, catalog_path: str) -> pd.DataFrame:
    """Catalog and network component counts side by side for every event with a catalog fit."""
    events = match_catalog(load_predictions(predictions_path), load_event_catalog(catalog_path))
    events["cat_n"] = events["n_subbursts"].clip(upper=5)
    events["ml_n"] = events["n_components"]
    return events


def binary_scores(events: pd.DataFrame) -> dict:
    """Multi-component detection scores: network flags a burst when it predicts two or more components."""
    truth, flagged = events["cat_multi"], events["ml_multi"]
    tp, fp = int((truth & flagged).sum()), int((~truth & flagged).sum())
    fn, tn = int((truth & ~flagged).sum()), int((~truth & ~flagged).sum())
    return {"AUC": roc_auc_score(truth, events["p_multi"]), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "recall": tp / (tp + fn), "precision": tp / (tp + fp), "false_flag_rate": fp / (fp + tn),
            "exact_accuracy": float((events["cat_n"] == events["ml_n"]).mean()),
            "always_one_accuracy": float((events["cat_n"] == 1).mean())}


def snr_table(events: pd.DataFrame, sims: pd.DataFrame) -> pd.DataFrame:
    """Recall and false-flag rate in S/N bins, for the catalog and for simulated bursts."""
    rows = []
    for low, high in SNR_BINS:
        real = events[(events["snr_fitb"] >= low) & (events["snr_fitb"] < high)]
        sim = sims[(sims["snr"] >= max(low, 8)) & (sims["snr"] < high)]
        rows.append({"snr": f"{low:g}-{high:g}" if high < 1e4 else f">={low:g}", "N": len(real),
                     "catalog_multi_fraction": real["cat_multi"].mean(),
                     "recall": real[real.cat_multi]["ml_multi"].mean(),
                     "false_flag_rate": real[~real.cat_multi]["ml_multi"].mean(),
                     "sim_recall": sim[sim.true_ncomp_cls > 1]["ml_multi"].mean(),
                     "sim_false_flag_rate": sim[sim.true_ncomp_cls == 1]["ml_multi"].mean()})
    return pd.DataFrame(rows)


def binned_rate(frame: pd.DataFrame, column: str, edges, flag: str = "ml_multi") -> pd.DataFrame:
    """Fraction of `flag` in bins (edges[i], edges[i+1]] of `column`, with 68% Wilson intervals."""
    out = []
    for low, high in zip(edges[:-1], edges[1:]):
        part = frame[(frame[column] > low) & (frame[column] <= high)]
        p, lo, hi = wilson_interval(int(part[flag].sum()), len(part))
        out.append({"low": low, "high": high, "N": len(part), "p": p, "lo": lo, "hi": hi})
    return pd.DataFrame(out)


def tau_agreement_by_group(events: pd.DataFrame) -> pd.DataFrame:
    """Agreement of tau with the catalog when the catalog and network agree, or disagree, on one component."""
    rows = events[(events["cat_tau_ms"] > 0) & (events["tau_ms"] > 0)].copy()
    rows["err"] = np.log10(rows["tau_ms"]) - np.log10(rows["cat_tau_ms"])
    rows["group"] = np.where(rows["cat_n"] > 1, "catalog multi",
                             np.where(rows["ml_multi"], "catalog single, network multi",
                                      "catalog single, network single"))
    return pd.DataFrame([{"group": name, "N": len(g), "R2": r2_score(np.log10(g.cat_tau_ms), np.log10(g.tau_ms)),
                          "RMSE_dex": rmse(g["err"])} for name, g in rows.groupby("group")])


def make_figure(events, gaps, sims, path):
    """The four panels of the paper's component-number figure."""
    plt.rcParams.update(PAPER_STYLE)
    green = "tab:green"
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 8.4))

    # (a) catalog sub-burst count against network count
    counts = pd.crosstab(events["cat_n"], events["ml_n"]).reindex(index=range(1, 6), columns=range(1, 6), fill_value=0)
    shade = counts.div(counts.sum(axis=1), axis=0)
    ax[0, 0].imshow(shade.values, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax[0, 0].text(j, i, f"{counts.values[i, j]}", ha="center", va="center", fontsize=10,
                          color="white" if shade.values[i, j] > 0.55 else "black")
    labels = ["1", "2", "3", "4", "5+"]
    ax[0, 0].set_xticks(range(5), labels)
    ax[0, 0].set_yticks(range(5), labels)
    ax[0, 0].set_xlabel("ZI-MDT number of components")
    ax[0, 0].set_ylabel("fitburst sub-bursts in Catalog 2")

    # (b) recall against the smallest gap between sub-bursts
    multi = events.merge(gaps, on="event_id")
    by_gap = binned_rate(multi, "min_gap_ms", GAP_BINS)
    x = np.arange(len(by_gap))
    ax[0, 1].bar(x, by_gap.p, color=green, alpha=0.6, width=0.7)
    ax[0, 1].errorbar(x, by_gap.p, yerr=[by_gap.p - by_gap.lo, by_gap.hi - by_gap.p], fmt="none", c="k", capsize=3)
    for i, n in enumerate(by_gap.N):
        ax[0, 1].text(i, 0.03, f"N={n}", ha="center", fontsize=9)
    ax[0, 1].annotate("", xy=(-0.4, 1.14), xytext=(1.4, 1.14),
                      arrowprops=dict(arrowstyle="<->", color="gray", lw=1.2))
    ax[0, 1].text(0.5, 1.17, "spacing used in the simulator (2--10 ms)", ha="center", va="bottom",
                  fontsize=9, color="dimgray")
    ax[0, 1].set_xticks(x, ["$\\leq$5", "5--10", "10--20", "20--50", "$>$50"])
    ax[0, 1].set_ylim(0, 1.3)                       # head room for the annotation above the bars
    ax[0, 1].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax[0, 1].set_xlabel("Smallest gap between sub-bursts (ms)")
    ax[0, 1].set_ylabel("Fraction flagged as multi-component")

    # (c), (d) false-flag rate of single-component bursts against width and tau
    single_real = events[events["cat_n"] == 1]
    single_sim = sims[sims["true_ncomp_cls"] == 1]
    panels = [
        (ax[1, 0], binned_rate(single_real, "width_ms", WIDTH_BINS), binned_rate(single_sim, "pred_width_ms", WIDTH_BINS),
         "ZI-MDT width $w$ (ms)", ["$\\leq$0.5", "0.5--1", "1--2", "2--5"]),
        (ax[1, 1], binned_rate(single_real[single_real.p_resolved > 0.5], "tau_ms", TAU_BINS),
         binned_rate(single_sim[single_sim.p_resolved > 0.5], "pred_tau_ms", TAU_BINS),
         "ZI-MDT $\\tau$ at 400 MHz (ms), resolved bursts", ["$\\leq$3", "3--10", "10--30", "30--300"]),
    ]
    for axis, real, sim, xlabel, ticks in panels:
        x = np.arange(len(real))
        axis.errorbar(x - 0.05, real.p, yerr=[real.p - real.lo, real.hi - real.p], fmt="o-", c=green, capsize=3,
                      label="Catalog 2 (catalog-single)")
        axis.errorbar(x + 0.05, sim.p.clip(lower=0), yerr=[(sim.p - sim.lo).clip(lower=0), (sim.hi - sim.p).clip(lower=0)],
                      fmt="s--", c="gray", capsize=3, label="simulations (true single)")
        axis.set_xticks(x, ticks)
        axis.set_ylim(-0.01, 0.34)
        axis.set_xlabel(xlabel)
        axis.set_ylabel("Fraction flagged as multi-component")
        axis.legend(fontsize=9, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, format="jpeg", pil_kwargs={"quality": 95})


def main():
    """Parse the command line and run the analysis described in the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalog", default=DEFAULT_CATALOG)
    parser.add_argument("--predictions", default="data/results/catalog2_predictions_fiducial_run2.csv")
    parser.add_argument("--simulations", default="data/results/simulation_diagnostics_fiducial.csv")
    parser.add_argument("--out-dir", default="analysis_output")
    args = parser.parse_args()

    events = prepare(args.predictions, args.catalog)
    events["cat_multi"] = events["n_subbursts"] > 1
    events["ml_multi"] = events["ml_n"] > 1
    events["p_multi"] = 1.0 - events["p_ncomp_1"]
    sims = pd.read_csv(args.simulations)
    sims["ml_multi"] = sims["pred_ncomp"] > 1
    gaps = smallest_subburst_gap(args.catalog)

    print(f"{len(events)} events; catalog multi-component fraction {events.cat_multi.mean():.3f}, "
          f"flagged by the network {events.ml_multi.mean():.3f}\n")
    scores = binary_scores(events)
    print("BINARY SCORES (multi-component vs single)")
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in scores.items()})
    print("simulations: recall", round(sims[sims.true_ncomp_cls > 1]["ml_multi"].mean(), 3),
          " false-flag rate", round(sims[sims.true_ncomp_cls == 1]["ml_multi"].mean(), 4))

    print("\nBY S/N")
    print(snr_table(events, sims).round(3).to_string(index=False))

    multi = events.merge(gaps, on="event_id")
    print("\nRECALL BY SMALLEST SUB-BURST GAP")
    print(binned_rate(multi, "min_gap_ms", GAP_BINS).round(3).to_string(index=False))
    close = multi[multi.min_gap_ms <= 20]
    print(f"gap <= 20 ms: recall {close.ml_multi.mean():.3f} (N={len(close)}); "
          f"gap > 20 ms: recall {multi[multi.min_gap_ms > 20].ml_multi.mean():.3f} (N={(multi.min_gap_ms > 20).sum()})")

    print("\nTAU AGREEMENT WITH THE CATALOG BY GROUP")
    print(tau_agreement_by_group(events).round(3).to_string(index=False))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    make_figure(events, gaps, sims, out_dir / "ncomp_catalog2.jpg")
    print(f"\nfigure written to {out_dir / 'ncomp_catalog2.jpg'}")


if __name__ == "__main__":
    main()
