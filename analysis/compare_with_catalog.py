"""
Agreement between the model and the Catalog 2 `fitburst` values (Section 3.1 of the paper).

    python -m analysis.compare_with_catalog \
        --catalog data/catalog2/CHIME_FRB_Catalog2_20251231.csv \
        --predictions data/results/catalog2_predictions_fiducial.csv

Prints, for the bursts with a resolved catalog scattering time: R^2, RMSE (dex), median bias
and interval coverage, overall and in bins of S/N, DM and source type.  It also prints the
quality of the resolved/unresolved classifier (ROC AUC, confusion matrix at 0.5).
Tables are saved to --out-dir.

The catalog's own uncertainty is not used.  "Coverage" is the fraction of bursts whose
catalog value lies inside the model's predicted interval, so it measures agreement
with `fitburst`, not with the true scattering time.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

from analysis.catalog_tools import (DEFAULT_CATALOG, DEFAULT_PREDICTIONS, load_event_catalog,
                                    load_predictions, match_catalog, r2_score, resolved_rows, rmse)

SNR_BINS = [(0, 12, "<12"), (12, 30, "12-30"), (30, np.inf, ">=30")]
DM_BINS = [(0, 300, "<300"), (300, 1500, "300-1500"), (1500, np.inf, ">=1500")]


def summarise(rows: pd.DataFrame) -> dict:
    """Agreement statistics of one group of resolved bursts."""
    return {
        "N": len(rows),
        "RMSE_dex": rmse(rows["err_dex"]),
        "median_bias_dex": float(rows["err_dex"].median()),
        "coverage68": float(rows["within_68"].mean()),
        "coverage95": float(rows["within_95"].mean()),
        "R2": r2_score(np.log10(rows["cat_tau_ms"]), np.log10(rows["tau_ms"])),
    }


def stratified_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Overall result followed by the S/N, DM and source-type strata used in the paper."""
    out = [("All", "resolved", summarise(rows))]
    for column, bins, label in (("snr_fitb", SNR_BINS, "S/N"), ("dm_fitb", DM_BINS, "DM")):
        for low, high, name in bins:
            out.append((label, name, summarise(rows[(rows[column] >= low) & (rows[column] < high)])))
    out.append(("Source", "one-off", summarise(rows[~rows["is_repeater"]])))
    out.append(("Source", "repeater", summarise(rows[rows["is_repeater"]])))
    return pd.DataFrame([{"regime": a, "bin": b, **stats} for a, b, stats in out])


def classifier_report(matched: pd.DataFrame, threshold: float = 0.5) -> dict:
    """How well P(resolved) separates bursts the catalog resolved from those it did not."""
    truth, score = matched["cat_resolved"].to_numpy(), matched["p_resolved"].to_numpy()
    predicted = score >= threshold
    (tn, fp), (fn, tp) = confusion_matrix(truth, predicted)
    return {
        "N": len(matched), "AUC": roc_auc_score(truth, score),
        "accuracy": float((tp + tn) / len(matched)), "recall": float(tp / (tp + fn)),
        "precision": float(tp / (tp + fp)),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def main():
    """Parse the command line and run the analysis described in the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalog", default=DEFAULT_CATALOG)
    parser.add_argument("--predictions", default=DEFAULT_PREDICTIONS)
    parser.add_argument("--out-dir", default="analysis_output")
    args = parser.parse_args()

    predictions = load_predictions(args.predictions)
    matched = match_catalog(predictions, load_event_catalog(args.catalog))
    rows = resolved_rows(matched)
    print(f"{len(predictions)} predictions, {len(matched)} events with a catalog fit, "
          f"{len(rows)} resolved in the catalog\n")

    table = stratified_table(rows)
    print("SCATTERING TIME vs CATALOG (dex = log10 of predicted / catalog)")
    print(table.round(3).to_string(index=False))

    report = classifier_report(matched)
    print("\nRESOLVED / UNRESOLVED CLASSIFIER (threshold 0.5)")
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in report.items()})

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "tau_vs_catalog_stratified.csv", index=False)
    pd.Series(report).to_csv(out_dir / "resolved_classifier.csv", header=["value"])
    print(f"\ntables written to {out_dir}/")


if __name__ == "__main__":
    main()
