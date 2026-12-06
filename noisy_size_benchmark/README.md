# Noise and larger-graph benchmark

Evaluates the trained models, the Brockett flow, spectral matching, FAQ and nauty on noisy copies of the template evaluation pairs (16–64 vertices) and on larger pairs (96, 128 and 256 vertices). Results and figures are in `Noise_Benchmark.ipynb`.

## Setup

Run everything from this folder.

1. Python 3.12 environment in `.venv` (scripts call `.venv/bin/python`):
   ```bash
   uv venv --python 3.12
   uv pip install torch numpy scipy pandas networkx pynauty matplotlib jupyter
   ```
2. Reference code, weights and data in `upstream/`:
   ```
   upstream/
     P1_Isospectral_Gradient_Flows-main/                    ZIP of branch main
     P1_Isospectral_Gradient_Flows-oscar-spectral-model/    ZIP of branch oscar/spectral-model
     data/gi_experiments/                                   gi_experiments.zip from branch main
   ```
3. Checks:
   ```bash
   .venv/bin/python tests/check_harness.py
   .venv/bin/python harness/reproduce_clean.py
   ```
   `check_harness.py` ends with `all checks passed`. `reproduce_clean.py` writes `results/clean_test_reproduction.csv`.

## Running

| Command | Output |
|---|---|
| `.venv/bin/python harness/run_noise.py --split validation` | `results/noise_validation_rows.csv` |
| `.venv/bin/python harness/run_noise.py --split test` | `results/noise_test_rows.csv` |
| `.venv/bin/python harness/run_multistart.py --split test` | `results/multistart_test_rows.csv.gz` |
| `.venv/bin/python harness/larger.py` | `data/larger_test_cases.pkl` (782 larger pairs) |
| `sh harness/run_larger.sh` | `results/noise_larger_rows.csv`, `results/noise_larger_learned_flow_<level>.csv` |
| `.venv/bin/python harness/run_noise.py --split <split> --methods "learned flow + recovery + FAQ" "recovery only + FAQ" "spectral score model + FAQ" "spectral matching + FAQ" --out results/noise_refinement_<split>_rows.csv` | `results/noise_refinement_<split>_rows.csv` |
| `.venv/bin/python harness/check_faq_start.py` | `results/faq_start_validation.csv` |
| `.venv/bin/python harness/run_noise.py --split <split> --methods GRAMPA "degree profile" --out results/noise_baselines_<split>_rows.csv` | `results/noise_baselines_<split>_rows.csv` |
| `.venv/bin/python harness/check_grampa_eta.py` | `results/grampa_eta_validation.csv` |
| `.venv/bin/python harness/check_scaling.py` | `results/noise_scaling_check_validation.csv` |
| `.venv/bin/python harness/check_spectral_variants.py` | `results/spectral_model_eigensolver_variants*.csv` |

`run_noise.py` options: `--methods`, `--levels`, `--draws`, `--out`. `run_multistart.py` saves each start in `results/multistart_parts/` and resumes from it.

The notebook reads the saved results; set `RUN = True` in its first code cell to regenerate them (about 26 hours on an M1 Pro CPU).

## Files

| File | Contents |
|---|---|
| `harness/template.py` | Loads template Sections 1–6, the spectral score model, reference data and checkpoints |
| `harness/noise.py` | Edge-swap noise on B; noisy copies of evaluation pairs |
| `harness/methods.py` | Method registry `build(ns)`: name → (`"model"` or `"solver"`, callable) |
| `harness/metrics.py` | Per-pair scores for a predicted permutation |
| `harness/larger.py` | Builds and loads the larger pairs |
| `harness/run_noise.py` | All methods on one split, one row per noisy pair and method |
| `harness/run_multistart.py` | Trained models and Brockett flow with 1, 3 and 10 starts |
| `harness/summarize.py`, `harness/figures.py` | Tables and figures used by the notebook |
| `tests/check_harness.py` | Noise, metrics, parity with the template evaluation, larger pairs |
| `tests/check_refinement.py` | FAQ started from model scores |
| `tests/check_baselines.py` | GRAMPA and degree profile matching |

## FAQ started from model scores

`<method> + FAQ` runs a model once, turns its scores into a doubly stochastic matrix (Sinkhorn, temperature 2), averages it with the barycenter and runs FAQ once from there. Temperature and weight were chosen on validation with `check_faq_start.py`. `spectral matching + FAQ` uses no trained weights.

## GRAMPA and degree profile matching

`GRAMPA` follows Fan, Mao, Wu and Xu (2020), with eta = 0.03 chosen on validation with `check_grampa_eta.py`. `degree profile` follows Ding, Ma, Wu and Xu (2021): Hungarian on the Wasserstein-1 distance between neighbor degree distributions, without the paper's clean-up stage.

## Adding a method

Add an entry to `build` in `harness/methods.py`:
- `"model"`: a torch module called as `model(A, B, T0)` on batches of normalized adjacency matrices, as in the template, run by `run_model`.
- `"solver"`: a function `(A_raw, B_raw) -> permutation matrix`, run by `run_solver`.

Then `run_noise.py --methods "<name>"` scores it on every noise level.
