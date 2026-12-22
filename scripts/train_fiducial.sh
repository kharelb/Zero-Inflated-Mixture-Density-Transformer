#!/usr/bin/env bash
# Train the model reported in the paper: the single-stream ("time only") ZI-MDT,
# 50,000 steps, batch size 32, mixed precision, seed 0.
#
#   SPECTRA=/path/to/catalog2_spectra bash scripts/train_fiducial.sh
#
# SPECTRA is a folder of real dynamic spectra (*.npy, shape [channels, time]).  The
# simulator takes its noise level and RFI masks from them (see data/README.md).
# Extra arguments are passed on to `python -m zimdt.train`.

set -euo pipefail

: "${SPECTRA:?set SPECTRA to the folder of real spectra used for the noise model}"
SEED=${SEED:-0}
OUT=${OUT:-runs/zimdt_fiducial_s${SEED}}

# --match-params adds layers (22 instead of 8) so that the single-stream network has
# the same size as the two-stream one (about 5.18 million parameters).
python -m zimdt.train \
    --ablation time_only --match-params \
    --data-dir "$SPECTRA" \
    --steps 50000 --batch-size 32 --amp --workers 32 \
    --seed "$SEED" --out-dir "$OUT" "$@"
