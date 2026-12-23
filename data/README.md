# Data

Everything here is either produced by the code in this repository or comes from a public CHIME/FRB release.
Large and third-party files are not stored in the repository.

## Included: `data/results/`

Model outputs that the scripts in `analysis/` read, so that the paper's numbers can be recomputed without a GPU.

| File | What it is | Paper sections |
|---|---|---|
| `catalog2_predictions_fiducial.csv` | fiducial model on the 4,287 Catalog 2 spectra (20 dropout passes) | 3.1 - 3.9, Appendix D |
| `catalog2_predictions_fiducial_run2.csv` | the same model, a second dropout run | 3.10, 3.11 |
| `catalog2_predictions_two_stream.csv` | two-stream model on the same spectra | ablation comparisons |
| `simulation_diagnostics_fiducial.csv` | fiducial model on 4,096 simulated bursts (seed 0, batch size 64, 64 batches, 20 dropout passes) | 3.4, 3.10, 3.11, Appendix D |
| `simulation_diagnostics_fiducial_fixed_alpha{3,4,5}.csv` | the same, with the injected scattering index fixed | 3.10 |
| `simulation_diagnostics_two_stream.csv` | two-stream model on the same simulated bursts | ablation comparisons |
| `ablation_real_predictions/<variant>_s<seed>.csv` | each ablation variant, two seeds, on the 3,868 spectra that form the simulator's noise bank | 3.9 |
| `fitburst_comparison/<set>_{truth,zimdt,fitburst_<start>}.csv` | the 400-burst test sets of Section 3.6 (`alpha4`, `alpha_uniform`, `alpha4_structured`): injected values, ZI-MDT predictions, and `fitburst` fits whose second fit starts at the first-fit width or at 10 ms (`alpha_uniform` also has a run that fits the scattering index) | 3.6 |

The prediction files have the columns written by `python -m zimdt.predict` plus an `event_id` column.
`tau_ms` is the scattering time at the bottom of the band (400.195 MHz), `_lo` and `_hi` bound the 68% interval,
and `p_resolved` is the probability that the scattering is resolved.  When `p_resolved` is low, `tau_ms` should not be
used (`tau_ms_upper_limit` is given instead).

The simulation files have one row per burst: the injected values (`true_*`), the network's estimates (`pred_*`) and
the normalised errors.  Resolved bursts are the ones with `resolved == 1`.

## Included: `data/baseband/`

| File | What it is |
|---|---|
| `baseband_predictions_600MHz_fiducial.csv` | fiducial model on the bursts that also have a baseband measurement, with tau converted to 600 MHz using the predicted alpha |
| `baseband_event_map.csv` | Catalog 2 event ID of each baseband burst, with its TNS name |

## Not included

| Data | How to get it |
|---|---|
| CHIME/FRB Catalog 2 table (version 20251231) | `python scripts/download_catalog2.py --out-dir data/catalog2`.  Use the event-level values, the rows with `sub_num == 0`. |
| Catalog 2 dynamic spectra | 4,287 Stokes I spectra, one file per event, `data_fitburst_CHIMEFRB_StokesI_<event_id>.npy`, each an array of shape `(256, n_time)` with the lowest frequency first.  They give the noise level and RFI masks for the simulator and are the real data the model is applied to.  They are about 1.4 GB. |
| CHIME/FRB baseband catalog | needed by `analysis/baseband_validation.py` as `data/baseband/basecat1_catalog.json` |

The catalog and spectra are the property of the CHIME/FRB Collaboration; follow the terms of their data releases.
No real burst signal is used for training: the simulator only borrows the off-pulse noise level and RFI mask of
the real spectra (see Section 2 of the paper).  Because those spectra come from Catalog 2 events, most of
them are also evaluation events; the paper reports a control for this.
