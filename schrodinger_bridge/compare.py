"""Compare bridge results with the other methods on exactly the same pairs.

python compare.py results/noise_test.csv.gz results/multistart_test.csv.gz

Times are left out because the other methods were timed on a different computer.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

BENCHMARK = Path(__file__).resolve().parent.parent / "noisy_size_benchmark"
sys.path.insert(0, str(BENCHMARK / "harness"))

import summarize

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("files", nargs="+", type=Path, help="CSV files written by run.py, all from the same split")
parser.add_argument("--split", choices=("validation", "test"), default="test")
args = parser.parse_args()


def load(paths):
    # The one-start rows of a multistart file repeat the noise file, so keep one copy.
    rows = pd.concat([pd.read_csv(path) for path in paths])
    return rows.drop_duplicates(["method", "noisy_case_id"])


ours = load(args.files)
results = BENCHMARK / "results"
others = load([results / f"noise_{args.split}_rows.csv", results / f"multistart_{args.split}_rows.csv.gz"])

pairs = set(ours.noisy_case_id)
missing = pairs - set(others.noisy_case_id)
if missing:
    sys.exit(f"{len(missing)} pairs are not in the {args.split} benchmark results. Check --split, --draws and --levels.")
incomplete = [name for name, group in ours.groupby("method") if set(group.noisy_case_id) != pairs]
if incomplete:
    sys.exit(f"These methods were run on fewer pairs than the rest: {incomplete}")
others = others[others.noisy_case_id.isin(pairs)]

# summarize.py only shows methods listed in ORDER.
summarize.ORDER += tuple(name for name in ours.method.unique() if name not in summarize.ORDER)
rows = pd.concat([others, ours])
pd.set_option("display.width", 200)
print(f"{args.split}: {len(pairs)} pairs")
for metric, title in (("clean_match", "Recovers a true match (%)"), ("as_good_as_planted", "As good as planted (%)"),
                      ("node_accuracy", "Node accuracy, asymmetric graphs (%)")):
    print(f"\n{title}\n{summarize.level_table(rows, metric, ci=False).to_string()}")
print(f"\nRecovers a true match by family (%)\n{summarize.family_table(rows).to_string()}")
