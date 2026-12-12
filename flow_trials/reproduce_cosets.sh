#!/bin/bash
# Start at the repository root with its dependencies installed on a CUDA machine.
set -eu
out=$1
mkdir "$out"
cp -R flow_trials/new_models flow_trials/{train.py,cosets.py,fixed_proximal.py,coset_train.sh,coset_queue.sh} "$out/"
for kind in coset proximal; do
    for dataset in reference hard_families; do
        bash "$out/coset_train.sh" "$kind" "$dataset" > "$out/${kind}_$dataset.log" 2>&1
        bash "$out/coset_queue.sh" "$kind" "$dataset" > "$out/bench_${kind}_$dataset.log" 2>&1
    done
done

for dataset in reference hard_families; do
    python "$out/fixed_proximal.py" "$dataset" > "$out/fixed_$dataset.log" 2>&1
done
