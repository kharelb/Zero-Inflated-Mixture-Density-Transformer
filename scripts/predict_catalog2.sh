#!/usr/bin/env bash
# Run a trained model on a folder of Catalog 2 spectra and write one CSV row per burst.
#
#   SPECTRA=/path/to/catalog2_spectra bash scripts/predict_catalog2.sh [fiducial|full|path/to/checkpoint.pt] [output.csv]
#
# 20 Monte Carlo dropout passes are used for the uncertainties, as in the paper.  Predictions
# are not bit-for-bit repeatable between runs because dropout is random, so tau changes in the
# third digit from run to run.

set -euo pipefail

: "${SPECTRA:?set SPECTRA to the folder of .npy spectra}"
MODEL=${1:-fiducial}
OUT=${2:-predictions.csv}
case $MODEL in
    fiducial|full) CHOICE="--model $MODEL" ;;
    *)             CHOICE="--checkpoint $MODEL" ;;
esac

python -m zimdt.predict $CHOICE --inputs "$SPECTRA/*.npy" \
    --mc-samples 20 --batch-size 16 --out "$OUT"
