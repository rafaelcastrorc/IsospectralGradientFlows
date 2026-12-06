"""Run the bridge on the shared noise benchmark without editing it or overwriting its results.

python run.py noise --split validation                   one try per pair (run_noise.py)
python run.py multistart --split test --levels clean     best of 10 tries per pair (run_multistart.py)
python run.py noise --split validation --faq             one try per pair, each followed by one FAQ run

Options not listed below (--levels, --draws, --starts, --budgets) are passed on to the benchmark script.
"""
import argparse
import runpy
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HARNESS = HERE.parent / "noisy_size_benchmark/harness"
sys.path.insert(0, str(HARNESS))

import bridge
import methods

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("script", choices=("noise", "multistart"))
parser.add_argument("--split", choices=("validation", "test", "larger"), required=True)
parser.add_argument("--steps", type=int, nargs="+", default=[1, 50], help="numbers of bridge steps to compare")
parser.add_argument("--placeholder", action="store_true", help="use the untrained stand-in sampler")
parser.add_argument("--faq", action="store_true", help="run one FAQ after each bridge, instead of the bridge alone")
parser.add_argument("--out", type=Path, help="default: results/<script>[_faq]_<split>.csv.gz")
args, passed_on = parser.parse_known_args()

prefix = "placeholder_" if args.placeholder else ""
suffix = "_faq" if args.faq else ""
out = (args.out or HERE / f"results/{prefix}{args.script}{suffix}_{args.split}.csv.gz").resolve()
if out.exists():
    sys.exit(f"{out} already exists. Delete it or choose another --out.")

registry = bridge.build(args.steps, args.placeholder)
names = [f"{name} + FAQ" for name in registry] if args.faq else list(registry)


def build(ns, device="cpu"):
    """The benchmark script now sees only the bridge."""
    return bridge.with_faq(registry, ns) if args.faq else registry


methods.build = build
command = ["--split", args.split, "--methods", *names, "--out", str(out), *passed_on]
parts = HERE / "results/parts" / out.name.split(".")[0]
if args.script == "multistart":
    command += ["--parts", str(parts)]

(HERE.parent / "noisy_size_benchmark/work").mkdir(exist_ok=True)
script = HARNESS / f"run_{args.script}.py"
sys.argv = [str(script), *command]
runpy.run_path(str(script), run_name="__main__")
shutil.rmtree(parts, ignore_errors=True)  # partial tries only help resume an interrupted run
