"""Tests for the helpers shared by the analysis scripts, using a tiny made-up catalog."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.catalog_tools import (load_event_catalog, load_predictions, match_catalog, r2_score,
                                    resolved_rows, smallest_subburst_gap, wilson_interval)

# Event 1: one component, resolved.  Event 2: two components 5 ms apart, unresolved (tau = 0), a repeater.
# Event 3: no fitted scattering time.
CATALOG = pd.DataFrame({
    "event_id": [1, 2, 2, 3],
    "sub_num": [0, 0, 1, 0],
    "scat_time": [0.010, 0.0, 0.0, np.nan],            # seconds
    "scat_time_err": [0.001, 0.0, 0.0, np.nan],
    "width_fitb": [0.002, 0.001, 0.001, 0.001],
    "width_fitb_err": [0.0002, 0.0001, 0.0001, 0.0001],
    "snr_fitb": [25.0, 12.0, 12.0, 9.0],
    "dm_fitb": [300.0, 500.0, 500.0, 700.0],
    "repeater_name": [np.nan, "FRB20180916B", "FRB20180916B", np.nan],
    "excluded_flag": [0, 0, 0, 0],
    "tns_name": ["FRB1", "FRB2", "FRB2", "FRB3"],
    "mjd_400": [59000.0, 59001.0, 59001.0 + 5e-3 / 86400.0, 59002.0],
})


class CatalogToolsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = str(Path(self.tmp.name) / "catalog.csv")
        CATALOG.to_csv(self.path, index=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_event_catalog_is_one_row_per_event_in_ms(self):
        events = load_event_catalog(self.path).set_index("event_id")
        self.assertEqual(len(events), 3)
        self.assertAlmostEqual(events.loc[1, "cat_tau_ms"], 10.0)
        self.assertAlmostEqual(events.loc[1, "cat_width_ms"], 2.0)
        self.assertAlmostEqual(events.loc[1, "cat_width_err_ms"], 0.2)
        self.assertEqual(events.loc[2, "n_subbursts"], 2)
        self.assertTrue(events.loc[2, "is_repeater"])
        self.assertFalse(events.loc[1, "is_repeater"])

    def test_gap_between_subbursts(self):
        gaps = smallest_subburst_gap(self.path)
        self.assertEqual(list(gaps["event_id"]), [2])
        self.assertAlmostEqual(gaps["min_gap_ms"].iloc[0], 5.0, places=2)

    def test_matching_drops_events_without_a_catalog_tau(self):
        predictions = pd.DataFrame({"file": [f"data_StokesI_{i}00000.npy" for i in (1, 2, 3)],
                                    "tau_ms": [12.0, 1.0, 1.0], "tau_ms_hi": [15.0, 2.0, 2.0]})
        predictions["event_id"] = [1, 2, 3]
        matched = match_catalog(predictions, load_event_catalog(self.path))
        self.assertEqual(sorted(matched["event_id"]), [1, 2])
        self.assertEqual(matched.set_index("event_id").loc[2, "cat_resolved"], False)
        rows = resolved_rows(matched)                  # only event 1 is resolved in the catalog
        self.assertEqual(list(rows["event_id"]), [1])
        self.assertAlmostEqual(rows["err_dex"].iloc[0], np.log10(12.0 / 10.0))
        self.assertTrue(rows["within_68"].iloc[0])     # |12 - 10| = 2 is inside the 3 ms half-width

    def test_event_id_is_read_from_the_file_name(self):
        path = Path(self.tmp.name) / "pred.csv"
        pd.DataFrame({"file": ["data_fitburst_CHIMEFRB_StokesI_22154974.npy"], "tau_ms": [1.0]}).to_csv(path, index=False)
        self.assertEqual(int(load_predictions(str(path))["event_id"].iloc[0]), 22154974)


class MetricTests(unittest.TestCase):
    def test_r2_is_one_for_a_perfect_prediction_and_zero_for_the_mean(self):
        truth = np.array([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(r2_score(truth, truth), 1.0)
        self.assertAlmostEqual(r2_score(truth, np.full(4, truth.mean())), 0.0)

    def test_wilson_interval_contains_the_fraction(self):
        p, lo, hi = wilson_interval(30, 100)
        self.assertAlmostEqual(p, 0.3)
        self.assertLess(lo, p)
        self.assertGreater(hi, p)
        self.assertTrue(np.isnan(wilson_interval(0, 0)[0]))


if __name__ == "__main__":
    unittest.main()
