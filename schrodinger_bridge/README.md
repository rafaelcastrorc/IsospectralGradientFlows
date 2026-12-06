# Schrödinger bridge

Evaluates the Schrödinger-bridge model on the pairs and metrics of `../noisy_size_benchmark`. Uses the environment and `upstream/` files of that folder.

`load_sampler()` in `bridge.py` returns the trained sampler, `sample(A, B, T0, steps) -> scores`.

## Model

`model/Schrodinger_Bridge_On.ipynb` trains the bridge on the orthogonal group O(n), and `model/sbgi_On_out/sbgi_On_ckpt.pt` holds its weights after 20000 training steps on graphs with 8 to 16 vertices. The notebook resumes from this checkpoint instead of retraining.

`load_sampler()` runs the notebook cells that define the settings, the network and the sampler, then loads the moving-average weights, which the notebook also evaluates. For each try:

- The bridge runs on the binary graphs `A > 0` and `B > 0`.
- It draws its own Haar start and step noise. Torch's generator is seeded from `T0`, so a new `T0` gives a new try.
- The scores are `Q ∘ Q`, which the notebook also rounds: the bridge ends at a permutation matrix up to the signs of its entries.

## Results

Test pairs, one try per pair, % that recover a true match (`results/noise_test.csv.gz`; other methods from `../noisy_size_benchmark/results/noise_test_rows.csv`):

| method | clean | 1 swap | 2% | 5% | 10% |
|---|---|---|---|---|---|
| Schrodinger bridge 50 steps | 96.1 | 44.4 | 10.6 | 0.8 | 0.0 |
| Schrodinger bridge 1 step | 82.6 | 7.2 | 0.1 | 0.0 | 0.0 |
| spectral score model | 97.6 | 59.7 | 20.4 | 2.9 | 0.2 |
| learned flow + recovery | 67.3 | 37.9 | 13.5 | 1.6 | 0.1 |
| FAQ, 10 starts | 53.5 | 49.4 | 47.0 | 35.7 | 15.9 |

- **Clean pairs, by family:** with 50 steps the bridge solves every regular graph and tree, 96.6% of SBM pairs, 91.9% of random pairs and 36.4% of structured pairs.
- **Clean pairs, by size:** 99.6% at 16 vertices and 87.4% at 64, although training used at most 16.
- **Noise:** accuracy drops faster than for the other learned models. Training used only exact isomorphisms.
- **Time:** 50 steps take about 0.2 s per pair on a laptop CPU.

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
