#!/bin/bash
set -eu
p=$(cd "$(dirname "$0")" && pwd)
kind=$1
data=$2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
folder=coset_projected_flow
mode=coset_stage
if [ "$kind" = proximal ]; then folder=proximal_coset_flow; mode=second_stage; fi
python -u "$p/new_models/$folder/train.py" --dataset "$data" --mode "$mode" --repo "$PWD" --work "$p/work/$kind/$data" --output "$p/coset_runs" --updates 2000 --validate-every 500 --device cuda
