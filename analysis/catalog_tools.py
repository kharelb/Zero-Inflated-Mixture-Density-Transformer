"""
Shared helpers for the analysis scripts: reading Catalog 2, matching it to model
predictions, and the few metrics every script needs.

Catalog 2 has one row per sub-burst.  The event-level values, which are what the paper
compares against, are the rows with `sub_num == 0`; the number of rows per event is the
number of components `fitburst` fitted.  Catalog scattering times are stored in seconds
at the bottom of the band and are converted to ms here.  A catalog scattering time of 0
means the scattering is not resolved.
"""

import re

import numpy as np
import pandas as pd

DEFAULT_CATALOG = "data/catalog2/CHIME_FRB_Catalog2_20251231.csv"
DEFAULT_PREDICTIONS = "data/results/catalog2_predictions_fiducial.csv"

# Matplotlib settings shared by all the figures: serif text, Computer Modern maths, outward ticks.
PAPER_STYLE = {"font.family": "serif", "mathtext.fontset": "cm", "font.size": 11, "axes.labelsize": 12,
               "xtick.direction": "out", "ytick.direction": "out", "axes.linewidth": 0.8}


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def rmse(x) -> float:
    """Root mean square of an array of errors."""
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.mean(x ** 2)))


def r2_score(truth, pred) -> float:
    """Coefficient of determination of `pred` against `truth` (1 is perfect, 0 is no better than the mean)."""
    truth, pred = np.asarray(truth, dtype=float), np.asarray(pred, dtype=float)
    return float(1.0 - np.sum((pred - truth) ** 2) / np.sum((truth - truth.mean()) ** 2))


def bootstrap_interval(values, statistic, n=2000, seed=0, level=95):
    """Percentile bootstrap interval of `statistic(sample)` over resamples of `values` (a 1-D array or DataFrame)."""
    rng = np.random.default_rng(seed)
    n_rows = len(values)
    take = values.iloc if isinstance(values, pd.DataFrame) else values.__getitem__
    stats = [statistic(take[rng.integers(0, n_rows, n_rows)]) for _ in range(n)]
    tail = (100 - level) / 2
    return tuple(np.percentile(stats, [tail, 100 - tail]))


# --------------------------------------------------------------------------- #
# Catalog and predictions
# --------------------------------------------------------------------------- #

def load_event_catalog(path: str = DEFAULT_CATALOG) -> pd.DataFrame:
    """
    One row per event with the catalog values the analyses use.

    Columns: event_id, cat_tau_ms (0 if unresolved, NaN if the fit has no scattering time),
    cat_tau_err_ms, cat_width_ms, cat_width_err_ms, snr_fitb, dm_fitb, is_repeater, n_subbursts (sub-bursts
    in the fit), excluded_flag, tns_name, repeater_name.
    """
    table = pd.read_csv(path, low_memory=False)
    n_subbursts = table.groupby("event_id").size().rename("n_subbursts")
    events = table[table["sub_num"] == 0].drop_duplicates("event_id").copy()
    events["cat_tau_ms"] = events["scat_time"] * 1e3
    events["cat_tau_err_ms"] = events["scat_time_err"] * 1e3
    events["cat_width_ms"] = events["width_fitb"] * 1e3
    events["cat_width_err_ms"] = events["width_fitb_err"] * 1e3
    named = events["repeater_name"].notna() & ~events["repeater_name"].astype(str).isin(["", "-9999"])
    events["is_repeater"] = named
    events = events.merge(n_subbursts, on="event_id")
    keep = ["event_id", "cat_tau_ms", "cat_tau_err_ms", "cat_width_ms", "cat_width_err_ms", "snr_fitb", "dm_fitb",
            "is_repeater", "n_subbursts", "excluded_flag", "tns_name", "repeater_name"]
    return events[keep].reset_index(drop=True)


def smallest_subburst_gap(path: str = DEFAULT_CATALOG) -> pd.DataFrame:
    """
    For every multi-component event, the smallest time between two of its sub-bursts [ms],
    from the arrival times (`mjd_400`, days) listed in the catalog.  Columns: event_id,
    min_gap_ms, span_ms.
    """
    table = pd.read_csv(path, low_memory=False, usecols=["event_id", "sub_num", "mjd_400"])
    multi = table[table.groupby("event_id")["sub_num"].transform("size") > 1].copy()
    multi["t_ms"] = multi.groupby("event_id")["mjd_400"].transform(lambda t: (t - t.min()) * 86400e3)
    return multi.groupby("event_id")["t_ms"].agg(
        min_gap_ms=lambda t: np.diff(np.sort(t.to_numpy())).min(),
        span_ms="max").reset_index()


def wilson_interval(k: int, n: int, z: float = 1.0):
    """Fraction k/n with its Wilson score interval (z = 1 gives 68%)."""
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, centre - half, centre + half


def load_predictions(path: str = DEFAULT_PREDICTIONS) -> pd.DataFrame:
    """Predictions written by `python -m zimdt.predict`, with an `event_id` column added if missing."""
    predictions = pd.read_csv(path)
    if "event_id" not in predictions:
        ids = predictions["file"].map(lambda name: re.search(r"(\d{6,})", name).group(1))
        predictions.insert(1, "event_id", ids.astype("int64"))
    return predictions


def match_catalog(predictions: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """
    Predictions joined to the catalog, keeping events that have a catalog scattering time.
    Adds `cat_resolved`, true when the catalog fitted a non-zero scattering time.
    """
    merged = predictions.merge(catalog, on="event_id", how="inner")
    merged = merged[merged["cat_tau_ms"].notna()].copy()
    merged["cat_resolved"] = merged["cat_tau_ms"] > 0
    return merged


def resolved_rows(matched: pd.DataFrame) -> pd.DataFrame:
    """Bursts resolved in the catalog (the ones tau can be compared on), with the log10 error added."""
    rows = matched[matched["cat_resolved"] & (matched["tau_ms"] > 0)].copy()
    rows["err_dex"] = np.log10(rows["tau_ms"]) - np.log10(rows["cat_tau_ms"])
    # The 68% interval is asymmetric; its upper half-width is what coverage is judged against.
    half_width = (rows["tau_ms_hi"] - rows["tau_ms"]).clip(lower=1e-9)
    rows["within_68"] = (rows["tau_ms"] - rows["cat_tau_ms"]).abs() <= half_width
    rows["within_95"] = (rows["tau_ms"] - rows["cat_tau_ms"]).abs() <= 1.96 * half_width
    return rows
