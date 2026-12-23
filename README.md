# ZI-MDT: scattering timescales of fast radio bursts

Code, trained models and analysis scripts for *A Zero-Inflated Mixture-Density Transformer for Scattering
Timescale Estimation of Fast Radio Bursts* (Kharel et al.).

The network reads a de-dispersed dynamic spectrum and returns, for each burst:

* the probability that the scattering is **resolved** at the instrumental resolution (the zero-inflation head),
* the scattering time **tau** at the bottom of the band (400.195 MHz) with a 68% interval,
* the scattering **index** alpha with its uncertainty,
* the intrinsic **width** with a 68% interval, and
* the probability of 1, 2, 3, 4 or 5+ **components**.

It is trained only on simulated bursts injected into noise taken from real CHIME/FRB spectra.

## Install

```bash
git clone https://github.com/kharelb/Scattering-Timescale-Estimation-With-Transformers
cd Scattering-Timescale-Estimation-With-Transformers
python -m venv .venv && source .venv/bin/activate
pip install -e .                 # numpy, scipy, pandas, torch, chime-frb-constants
pip install -e ".[analysis]"     # only for analysis/ and scripts/download_catalog2.py
```

Python 3.10 or newer.  `requirements.txt` lists the exact versions used for the paper.

## Quick start

Simulate a scattered burst and let the released model estimate its parameters (CPU, a few seconds):

```bash
python examples/predict_simulated_burst.py --snr 30 --tau 20 --alpha 4
python examples/predict_simulated_burst.py --snr 30 --tau 20 --alpha 4 --model full
```

Predict on your own spectra.  Each input is a `.npy` file holding a 2-D array `(256 channels, n_time)`
with the lowest frequency in row 0, already de-dispersed, at the CHIME time resolution (0.98304 ms).
Two trained models are included, chosen with `--model`:

| `--model` | Network | Use it for |
|---|---|---|
| `fiducial` | single stream: one token per time step, each carrying its whole frequency column (22 layers) | the default, and the model behind every result in the paper |
| `full` | two streams (time and frequency tokens) with cross-attention (8 layers each) | comparison with the ablation study |

Both have about 5.18 million parameters, take the same input and return the same columns.  In the paper the two agree
within the seed-to-seed scatter, so `fiducial` is the simpler choice.

```bash
python -m zimdt.predict --model fiducial --inputs "my_bursts/*.npy" --out predictions.csv
python -m zimdt.predict --model full     --inputs "my_bursts/*.npy" --out predictions_full.csv
python -m zimdt.predict --checkpoint runs/my_run/final.pt --inputs "my_bursts/*.npy"   # a model you trained
```

or from Python:

```python
from zimdt.predict import load_pretrained

model, checkpoint = load_pretrained("fiducial")      # or "full"
```

The checkpoints are found in `checkpoints/` of the current directory or of the repository (install with `pip install -e .`),
or in the folder named by the `ZIMDT_CHECKPOINTS` environment variable.

How to read the output:

* If `p_resolved` is below 0.5, the scattering is below the resolution: ignore `tau_ms` and `alpha` and use
  `tau_ms_upper_limit` instead.
* `alpha` is informative only for bright, strongly scattered bursts, and only when `alpha_sigma` is below about 0.5.
  When it is larger the estimate falls back to the middle of the training range (Section 3.10 of the paper).
* `n_components` is best used as a flag of complex morphology rather than as a count on real bursts (Section 3.11).

## Layout

```
src/zimdt/          the package
    config.py       all settings (data, training, model) as dataclasses
    simulator.py    noise model and pulse model: turns parameters into a dynamic spectrum
    dataset.py      on-the-fly batches, per-channel normalisation, metadata
    model.py        the network, its loss, and the ablation variants
    train.py        training:  python -m zimdt.train --help
    predict.py      inference: python -m zimdt.predict --help
    diagnose.py     scores a checkpoint on fresh simulated bursts
    ablations.py    scores several checkpoints on the same simulated test set
analysis/           scripts that reproduce the tables and figures of the paper from data/results
scripts/            training, ablation and prediction wrappers; catalog download; fitburst test set and runner
examples/           a small end-to-end example
checkpoints/        trained models (see checkpoints/README.md)
data/               model outputs used by the analysis, and notes on the input data (data/README.md)
tests/              unit tests
```

## Training

```bash
SPECTRA=/path/to/catalog2_spectra bash scripts/train_fiducial.sh        # the model in the paper
SPECTRA=/path/to/catalog2_spectra bash scripts/run_ablations.sh         # six variants, two seeds each
python -m zimdt.diagnose --checkpoint runs/zimdt_fiducial_s0/final.pt   # check it on simulated bursts
```

The paper's fiducial run used 50,000 steps, batch size 32, mixed precision and 32 data-loading workers.
Training bursts are simulated while training runs, so there is no training set to download.  The simulator needs a folder
of real spectra for the noise level and RFI masks (`--data-dir`, see `data/README.md`); without it the code falls back
to unit Gaussian noise and prints a warning, which is **not** what the published model was trained on.

## Reproducing the paper

`data/results/` holds the model outputs, so these scripts need only the Catalog 2 table
(`python scripts/download_catalog2.py`).  Run them from the repository root as modules (`python -m analysis.<name>`); they print their tables, which
agree with the numbers in the paper, and save figures and CSV files to `analysis_output/`.

| Script | Paper | What it computes |
|---|---|---|
| `analysis/compare_with_catalog.py` | Section 3.1 | tau against the catalog, in bins of S/N, DM and source type; resolved/unresolved classifier |
| `analysis/ablation_real_data.py` | Section 3.9 | ablation variants scored on real bursts (simulated columns: `python -m zimdt.ablations`) |
| `analysis/baseband_validation.py` | Section 3.5 | comparison with baseband scattering times (needs the baseband catalog, see `data/README.md`) |
| `analysis/scattering_index.py` | Section 3.10 | reliability and distribution of alpha on Catalog 2 (the baseband check of that section is not included) |
| `analysis/n_components.py` | Section 3.11 | multi-component detection against the catalog; figure |
| `analysis/width_vs_tau.py` | Appendix D | dependence of the tau error on the burst width; figure |
| `analysis/burst_width.py` | Section 3.12 | width recovery on simulations, agreement with the `fitburst` and baseband widths; figure (needs the baseband catalog for its last panel) |
| `analysis/fitburst_comparison.py` | Section 3.6 | ZI-MDT against `fitburst` on simulated bursts: Table 1, accuracy by S/N, figure panels; reads `data/results/fitburst_comparison/` |

The `fitburst` comparison of Section 3.6 can be rerun from scratch.  This needs `fitburst` (`pip install fitburst`) and the
noise spectra of `data/README.md`; one set of 400 bursts and its two-step fits take a few minutes on a few dozen cores:

```bash
python scripts/make_fitburst_testset.py --n 400 --out-dir fitburst_test/alpha4 --seed 2026 --data-dir $SPECTRA \
    --clean --single-component --guess blind --raw-input --baseline-frac 0.1 --alpha-fixed 4
python scripts/run_fitburst.py --npz-dir fitburst_test/alpha4/npz --out-csv fitburst_test/fb_start_width.csv --workers 28
python scripts/run_fitburst.py --npz-dir fitburst_test/alpha4/npz --out-csv fitburst_test/fb_start_10ms.csv --workers 28 --tau-start 0.01
python -m zimdt.predict --model fiducial --inputs "fitburst_test/alpha4/npy/*.npy" --out fitburst_test/zimdt.csv
```

`scripts/run_fitburst.py` fits each burst in its own folder with `fitburst`'s pipeline: a first fit with no scattering, a second fit
with the scattering time free and the scattering index fixed at -4, and the F-test of the two fits.  The files in
`data/results/fitburst_comparison/` are the outputs behind the paper's Table 1 and Figure 14.

For example:

```bash
python scripts/download_catalog2.py --out-dir data/catalog2
python -m analysis.compare_with_catalog --catalog data/catalog2/CHIME_FRB_Catalog2_20251231.csv
```

## Tests

```bash
python -m unittest discover -s tests -t . -v
```

The tests run on the CPU in a few seconds.

## Citation

See `CITATION.cff`.  Software and data are released under the MIT license (`LICENSE`); the CHIME/FRB data
products are subject to the terms of their own releases.
