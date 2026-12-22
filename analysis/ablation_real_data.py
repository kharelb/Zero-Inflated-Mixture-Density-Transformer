"""
Ablation study scored on real bursts (the real-data columns of the ablation table in the paper).

    python -m analysis.ablation_real_data \
        --catalog data/catalog2/CHIME_FRB_Catalog2_20251231.csv \
        --predictions-dir data/results/ablation_real_predictions

Every variant was trained with two seeds (files `<variant>_s0.csv`, `<variant>_s1.csv`, written by
`python -m zimdt.predict` on the Catalog 2 spectra).  For each variant this prints tau's R^2,
RMSE and 68% coverage against the catalog `fitburst` values of the resolved bursts, averaged over
seeds, and half the difference between the seeds, which is the noise floor for comparing variants.
The same variants scored on simulations are produced by `python -m zimdt.ablations`.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.catalog_tools import DEFAULT_CATALOG, load_event_catalog, load_predictions, match_catalog, r2_score, resolved_rows, rmse

VARIANTS = ["full", "no_cross", "no_profile", "time_only", "freq_only", "profile_only"]


def score_run(path: Path, catalog: pd.DataFrame) -> dict:
    """tau agreement of one trained model with the catalog."""
    rows = resolved_rows(match_catalog(load_predictions(str(path)), catalog))
    return {"N": len(rows),
            "R2": r2_score(np.log10(rows["cat_tau_ms"]), np.log10(rows["tau_ms"])),
            "RMSE_dex": rmse(rows["err_dex"]),
            "coverage68": float(rows["within_68"].mean())}


def main():
    """Parse the command line and run the analysis described in the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalog", default=DEFAULT_CATALOG)
    parser.add_argument("--predictions-dir", default="data/results/ablation_real_predictions")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()

    catalog = load_event_catalog(args.catalog)
    table = []
    for variant in VARIANTS:
        runs = [score_run(Path(args.predictions_dir) / f"{variant}_s{seed}.csv", catalog) for seed in args.seeds]
        r2 = [run["R2"] for run in runs]
        table.append({"variant": variant, "N": runs[0]["N"], "R2": np.mean(r2),
                      "R2_seed_half_range": (max(r2) - min(r2)) / 2,
                      "RMSE_dex": np.mean([run["RMSE_dex"] for run in runs]),
                      "coverage68": np.mean([run["coverage68"] for run in runs])})
    print(pd.DataFrame(table).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
