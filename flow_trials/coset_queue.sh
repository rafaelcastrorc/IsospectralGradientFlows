#!/bin/bash
set -eu
p=$(cd "$(dirname "$0")" && pwd)
kind=$1
d=$2
run_coset_eval() {
    python -u "$p/cosets.py" "$d" "$1" "$2"
}
if [ "$kind" = proximal ]; then
    run_coset_eval proximal_initial noise
else
    run_coset_eval coset_initial,search_only clean
fi
until grep -q 'Selected update' "$p/${kind}_$d.log"; do
    if grep -q Traceback "$p/${kind}_$d.log"; then exit 1; fi
    sleep 30
done
if [ "$kind" = proximal ]; then
    run_coset_eval proximal clean
    run_coset_eval proximal noise
    run_coset_eval proximal_last noise
    run_coset_eval proximal larger
else
    run_coset_eval coset,individual256 clean
    run_coset_eval individual32,individual_index,coset_last standard
fi
echo FINISHED
