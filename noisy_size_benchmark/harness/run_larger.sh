#!/bin/sh
# Noise benchmark on the larger pairs: all methods except the learned flow, then the learned flow one level at a time.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
$PY harness/run_noise.py --split larger \
    --methods "recovery only" "spectral score model" "Brockett flow" "spectral matching" FAQ "FAQ, 10 starts" nauty \
    --out results/noise_larger_rows.csv
for level in clean "1 swap" 5% 2% 10% 20%; do
    slug=$(echo "$level" | sed 's/ /_/; s/%/pct/')
    $PY harness/run_noise.py --split larger --levels "$level" --methods "learned flow + recovery" \
        --out "results/noise_larger_learned_flow_$slug.csv"
done
