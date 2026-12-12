#!/bin/bash
set -eu
p=$(dirname "$0")
d=$1
k=$2
runner=$3
while ! grep -q '^validation 5000 ' "$p/$k$d.log"; do
    if grep -q Traceback "$p/$k$d.log"; then exit 1; fi
    sleep 30
done
sleep 5
"$runner" -u "$p/evaluate.py" "$d" "$k" "$p" full
if [ "$k" = assignment ]; then
    "$runner" -u "$p/evaluate.py" "$d" assignment_prior,assignment_support,assignment_one "$p" diagnostic
fi
echo COMPLETE
