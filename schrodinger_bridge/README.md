# Schrödinger bridge

Evaluates the Schrödinger-bridge model on the pairs and metrics of `../noisy_size_benchmark`. Uses the environment and `upstream/` files of that folder.

`load_sampler()` in `bridge.py` returns the trained sampler, `sample(A, B, T0, steps) -> scores`.

```bash
python check_bridge.py                                  # reproducibility checks
python run.py noise --split validation                  # 1 try per pair, with 1 and 50 bridge steps
python run.py noise --split validation --faq            # the same, each try followed by one FAQ run
python check_faq_start.py                               # validation: FAQ starts built from the bridge's scores
python run.py multistart --split validation             # best of 10 tries per pair
python run.py noise --split test --levels clean         # clean test pairs only
python compare.py results/noise_validation.csv.gz results/noise_faq_validation.csv.gz --split validation
```

- With several tries, the one with the fewest mismatched vertex pairs is kept.
- `--steps 1 10 50` changes the numbers of bridge steps.
- `--placeholder` runs `check_bridge.py` or `run.py` with an untrained sampler.
- `run.py` does not overwrite existing results.
- If a `multistart` run is interrupted, delete `results/parts/` before running with new weights.
- `compare.py` also accepts `../noisy_size_benchmark/results/noise_refinement_<split>_rows.csv`, the other models + FAQ.

## Model

`model/Schrodinger_Bridge_On.ipynb` trains the bridge on the orthogonal group O(n), and `model/sbgi_On_out/sbgi_On_ckpt.pt` holds its weights after 20000 training steps on graphs with 8 to 16 vertices. The notebook resumes from this checkpoint instead of retraining.

`load_sampler()` runs the notebook cells that define the settings, the network and the sampler, then loads the moving-average weights, which the notebook also evaluates. For each try:

- The bridge runs on the binary graphs `A > 0` and `B > 0`.
- It draws its own Haar start and step noise. Torch's generator is seeded from `T0`, so a new `T0` gives a new try.
- The scores are `Q ∘ Q`, which the notebook also rounds: the bridge ends at a permutation matrix up to the signs of its entries.

`--faq` starts one FAQ run from the scores, with the same start as the benchmark's other models + FAQ (Sinkhorn at temperature 2, averaged with the barycenter). `Q ∘ Q` is already doubly stochastic. `check_faq_start.py` also tries it directly, sharpened or flattened, and other temperatures: on validation none is better by more than 0.2 points on average (`results/faq_start_validation.csv`).

## Results

Test pairs, one try per pair, % that recover a true match. Bridge rows are in `results/noise_test.csv.gz` and `results/noise_faq_test.csv.gz`. Other rows come from `../noisy_size_benchmark/results/noise_test_rows.csv` and `noise_refinement_test_rows.csv`.

| method | clean | 1 swap | 2% | 5% | 10% | 20% |
|---|---|---|---|---|---|---|
| Schrodinger bridge 50 steps | 96.1 | 44.4 | 10.6 | 0.8 | 0.0 | 0.0 |
| Schrodinger bridge 1 step | 82.6 | 7.2 | 0.1 | 0.0 | 0.0 | 0.0 |
| spectral score model | 97.6 | 59.7 | 20.4 | 2.9 | 0.2 | 0.0 |
| learned flow + recovery | 67.3 | 37.9 | 13.5 | 1.6 | 0.1 | 0.0 |
| Schrodinger bridge 50 steps + FAQ | 99.0 | 76.0 | 74.3 | 54.9 | 18.8 | 0.4 |
| Schrodinger bridge 1 step + FAQ | 98.1 | 67.4 | 64.7 | 41.6 | 10.9 | 0.3 |
| spectral score model + FAQ | 99.0 | 76.1 | 68.4 | 31.3 | 6.9 | 0.3 |
| learned flow + recovery + FAQ | 75.7 | 60.3 | 59.9 | 46.4 | 20.3 | 0.7 |
| FAQ, 10 starts | 53.5 | 49.4 | 47.0 | 35.7 | 15.9 | 0.8 |

- **Clean pairs, by family:** with 50 steps the bridge alone solves every regular graph and tree, 96.6% of SBM pairs, 91.9% of random pairs and 36.4% of structured pairs. With FAQ, random and SBM also reach 100%, and structured 40.9%.
- **Clean pairs, by size:** the bridge alone solves 99.6% at 16 vertices and 87.4% at 64, although training used at most 16.
- **Noise:** the bridge alone degrades faster than the other learned models; training used only exact isomorphisms. With FAQ it is the best method at 2% and 5% noise.
- **Paired differences, bridge 50 steps + FAQ, percentage points with 95% bootstrap intervals over test cases:**
  - Minus spectral score model + FAQ: +5.9 [4.2, 7.7] at 2% and +23.6 [21.5, 25.7] at 5%; no difference on clean and 1 swap.
  - Minus learned flow + recovery + FAQ: +8.6 [6.5, 10.6] at 5% and −1.5 [−2.9, −0.2] at 10%.
- **Time:** 50 steps take about 0.2 s per pair on a laptop CPU, and 1 step about 5 ms. FAQ adds a few milliseconds.
