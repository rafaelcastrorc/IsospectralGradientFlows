# Schrödinger bridge

Evaluates the Schrödinger-bridge model on the pairs and metrics of `../noisy_size_benchmark`. Uses the environment and `upstream/` files of that folder.

`load_sampler()` in `bridge.py` returns the trained sampler, `sample(A, B, T0, steps) -> scores`.

```bash
python check_bridge.py                                  # reproducibility checks
python run.py noise --split validation                  # 1 try per pair, with 1 and 50 bridge steps
python run.py multistart --split validation             # best of 10 tries per pair
python run.py noise --split test --levels clean         # clean test pairs only
python compare.py results/noise_validation.csv.gz results/multistart_validation.csv.gz --split validation
```

- With several tries, the one with the fewest mismatched vertex pairs is kept.
- `--steps 1 10 50` changes the numbers of bridge steps.
- `--placeholder` runs `check_bridge.py` or `run.py` with an untrained sampler.
- `run.py` does not overwrite existing results.
- If a `multistart` run is interrupted, delete `results/parts/` before running with new weights.
