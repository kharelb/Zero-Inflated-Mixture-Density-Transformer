#!/usr/bin/env bash
# Ablation study: every variant is trained with the same settings and two seeds.
#
#   SPECTRA=/path/to/catalog2_spectra bash scripts/run_ablations.sh
#   VARIANTS="full time_only" SEEDS="0" SPECTRA=... bash scripts/run_ablations.sh   # a subset
#
# Variants (see ABLATIONS in src/zimdt/model.py):
#   full          both streams with cross-attention
#   time_only     time tokens only (the paper's fiducial model)
#   freq_only     frequency tokens only
#   no_cross      both streams, fused only at the end
#   no_profile    full model without the band-summed profile features
#   profile_only  collapsed time series: the frequency-averaged profile and nothing else
#
# time_only, freq_only and no_cross get extra layers so that every variant has about
# the same number of parameters as `full`.  Finished runs are skipped, so the script
# can be restarted.  Score the results with
#   python -m zimdt.ablations $(for d in runs/abl_*; do echo "$(basename $d | sed 's/^abl_//')=$d/final.pt"; done)

set -euo pipefail

: "${SPECTRA:?set SPECTRA to the folder of real spectra used for the noise model}"
VARIANTS=${VARIANTS:-"full time_only freq_only no_cross no_profile profile_only"}
SEEDS=${SEEDS:-"0 1"}
mkdir -p runs

for variant in $VARIANTS; do
    match=""
    case $variant in
        time_only|freq_only|no_cross|profile_only) match="--match-params" ;;
    esac
    for seed in $SEEDS; do
        out="runs/abl_${variant}_s${seed}"
        if [ -f "$out/final.pt" ]; then
            echo "== $out already finished, skipping"
            continue
        fi
        echo "== training $variant, seed $seed -> $out"
        python -m zimdt.train --ablation "$variant" $match --data-dir "$SPECTRA" \
            --steps 50000 --batch-size 32 --amp --workers 32 \
            --seed "$seed" --out-dir "$out" "$@" 2>&1 | tee "$out.log"
    done
done
