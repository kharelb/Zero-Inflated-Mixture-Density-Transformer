"""
Comparison with independent baseband measurements of the scattering time (Section 3.5 of the paper).

    python -m analysis.baseband_validation \
        --baseband-catalog data/baseband/basecat1_catalog.json \
        --predictions data/baseband/baseband_predictions_600MHz_fiducial.csv \
        --event-map data/baseband/baseband_event_map.csv \
        --out-dir analysis_output

The baseband catalog measures tau at 600 MHz, while the network predicts it at 400 MHz.  The predictions
file already holds the network's tau converted to 600 MHz with its own predicted alpha,
log10 tau_600 = log10 tau_400 - alpha * log10(600 / 400.195).

The comparison uses the bursts that
  * the network classifies as resolved (P(resolved) >= 0.5), and
  * the baseband catalog measures solidly (entries written with a leading "~" are approximate
    values or limits and are left out).
The baseband catalog (CHIME/FRB baseband catalog 1) is not part of this repository: see data/README.md.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.catalog_tools import PAPER_STYLE, r2_score, rmse

TAU_COLUMN = "Scattering_600 MHz(ms)"
ERR_COLUMN = "Scattering_err(ms)"


def load_baseband(path: str) -> pd.DataFrame:
    """Baseband tau at 600 MHz per burst, with a flag for approximate entries ("~0.3" style)."""
    table = pd.DataFrame(json.load(open(path)))
    raw = table[TAU_COLUMN].astype(str).str.strip()
    return pd.DataFrame({
        "frb_name": table["tns_name"],
        "bb_tau_ms": pd.to_numeric(raw.str.replace("~", "", regex=False), errors="coerce"),
        "bb_tau_err_ms": pd.to_numeric(table[ERR_COLUMN], errors="coerce"),
        "bb_approximate": raw.str.startswith("~"),
    })


def join_predictions(predictions_path: str, event_map_path: str, baseband: pd.DataFrame) -> pd.DataFrame:
    """Network predictions and baseband measurements of the same bursts."""
    predictions = pd.read_csv(predictions_path)
    names = pd.read_csv(event_map_path).drop_duplicates("event_id").set_index("event_id")["frb_name"]
    predictions["event_id"] = predictions["file"].str.extract(r"StokesI_(\d+)\.npy")[0].astype(int)
    predictions["frb_name"] = predictions["event_id"].map(names)
    return predictions.merge(baseband, on="frb_name", how="inner")


def agreement(rows: pd.DataFrame) -> dict:
    """R^2, RMSE and median bias (dex) of the network's tau_600 against the baseband value."""
    err = np.log10(rows["tau_600mhz_ms"]) - np.log10(rows["bb_tau_ms"])
    return {"N": len(rows), "R2": r2_score(np.log10(rows["bb_tau_ms"]), np.log10(rows["tau_600mhz_ms"])),
            "RMSE_dex": rmse(err), "median_bias_dex": float(err.median())}


def make_figure(core: pd.DataFrame, measured: pd.DataFrame, path):
    """Left: network against baseband tau.  Right: P(resolved) against baseband tau."""
    plt.rcParams.update(PAPER_STYLE)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
    low = core["tau_600mhz_ms"] - core["tau_600mhz_ms_lo"]
    high = core["tau_600mhz_ms_hi"] - core["tau_600mhz_ms"]
    ax[0].errorbar(core["bb_tau_ms"], core["tau_600mhz_ms"], yerr=np.vstack([low, high]), xerr=core["bb_tau_err_ms"],
                   fmt="o", ms=6, color="C0", ecolor="0.6", elinewidth=0.8, capsize=2, alpha=0.85)
    limits = [0.08, 8]
    ax[0].plot(limits, limits, "k--", lw=1.2)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlim(limits)
    ax[0].set_ylim(limits)
    ax[0].set_aspect("equal")
    ax[0].set_xlabel(r"Baseband $\tau$ at 600 MHz (ms)")
    ax[0].set_ylabel(r"ZI-MDT $\tau$ at 600 MHz (ms)")
    stats = agreement(core)
    ax[0].text(0.05, 0.95, f"$R^2={stats['R2']:.2f}$\n$N={stats['N']}$", transform=ax[0].transAxes, va="top",
               bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))

    ax[1].scatter(measured["bb_tau_ms"], measured["p_resolved"], s=26, color="C0", alpha=0.7, edgecolors="none")
    ax[1].axhline(0.5, color="0.5", ls=":", lw=1.2)
    ax[1].axvline(0.983, color="C3", ls="--", lw=1.4)           # the 0.983 ms sampling time of the data
    ax[1].text(0.97, 0.22, "CHIME total-intensity\nsample (0.98 ms)", transform=ax[1].transAxes, ha="right",
               va="center", color="C3", fontsize=11)
    ax[1].set_xscale("log")
    ax[1].set_xlabel(r"Baseband $\tau$ at 600 MHz (ms)")
    ax[1].set_ylabel(r"ZI-MDT $P(\mathrm{resolved})$")
    ax[1].set_ylim(-0.03, 1.03)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    """Parse the command line and run the analysis described in the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseband-catalog", default="data/baseband/basecat1_catalog.json")
    parser.add_argument("--predictions", default="data/baseband/baseband_predictions_600MHz_fiducial.csv")
    parser.add_argument("--event-map", default="data/baseband/baseband_event_map.csv")
    parser.add_argument("--out-dir", default="analysis_output")
    args = parser.parse_args()

    joined = join_predictions(args.predictions, args.event_map, load_baseband(args.baseband_catalog))
    measured = joined[~joined["bb_approximate"] & (joined["bb_tau_ms"] > 0)]
    core = measured[measured["p_resolved"] >= 0.5]
    print(f"{len(joined)} bursts in both samples; {len(measured)} with a solid baseband tau; "
          f"{len(core)} of those classified as resolved by the network")
    print("resolved by the network:    ", {k: round(v, 3) for k, v in agreement(core).items()})
    print("all solidly measured bursts:", {k: round(v, 3) for k, v in agreement(measured).items()})

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    make_figure(core, measured, out_dir / "baseband_validation.jpg")
    print(f"figure written to {out_dir / 'baseband_validation.jpg'}")


if __name__ == "__main__":
    main()
