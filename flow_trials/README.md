# Noise and generalization trials • December 12, 2026

Open the [research notebook](../Learned_Isospectral_Flows_Research_Template.ipynb) at sections 3.6, 9.1, 10 and 12. The original reference weights and result records are unchanged. The seven new entries in the result registry include a pure search control. Section 12.7 covers all three coset variants. The notebook reads the results of parallel jobs.

## Main finding

At 5% corruption on the original Hard-families test, Proximal Coset improves macro exact recovery from 38.83% for convex FAQ to 52.36%. The strongest comparison for the effect of **training the second stage** is 49.93% with the same stage at initialization. Training adds 2.43 percentage points (approximate paired 95% interval 0.67–4.21). The version with no networks reaches 48.97%. It also changes the starts, so that contrast cannot isolate training. At 256 vertices, Proximal falls to 4.31% versus 40.00% for convex FAQ at 5% corruption. At 10% on original sizes convex FAQ wins on both datasets.

The bounded force does little by itself on Hard-families. Assignment improves upon its update without the learned correction, but falls well short of Proximal. On clean Hard-families, individualization search alone solves 1,318 of 1,318 cases at 256 states. With model ordering it solves 1,317. The search result provides no evidence of a learning advantage.

The next experiment should isolate the learned bandwidth schedule from the matrix correction and the decoder. Compare learned and tuned fixed schedules with identical starts, proposals and time limits on new graph families and sizes, across several training seeds. To test generalization beyond matching, evaluate conditional solution quality and coverage on a second discrete optimization task with multiple valid solutions. These experiments only measure recovered correspondences.

## Reading the files

- [summary.csv](summary.csv) gives exact counts, family–size macro percentages, asymmetric vertex accuracy and observed edge errors. The group called frozen pairs excludes larger graphs. The main notebook noise tables pool all sizes. The clean-only test and the clean row of the noise benchmark use different pair pools. Some original pairs cannot be corrupted.
- [paired.csv](paired.csv) gives left minus right macro differences in percentage points, discordant pair counts and approximate graph-clustered intervals. Repeated noise draws share a graph cluster. They do not provide independent training replicates. Intervals are descriptive, conditional on one seed, with no adjustment for multiple comparisons.
- The repository's `benchmark_results` stores the trial records alongside the baselines. The `scores` directory adds diagnostic comparisons. The spectral ablation subset is in each dataset's `ablation.csv.gz`.
- `new_models` contains the supplied coset model packages. The prior in the Proximal copy uses the shared tolerance and fallback. CPU numbers in their README files predate the GPU trials. Their archived test scripts use default flags.
- The selected quadratic run is step 0 on Reference. The separately reported quadratic_last run is step 5,000. The other dataset selected step 5,000. Coset Projected selected initialization on both datasets. Its final stage is shown separately. Individualizing uses that same selected model and changes decoding only.
- Neural trials share one-seed checkpoint selection. Assignment's repeat starts are deterministic. Avoid speed comparisons between the concurrent workers and archived baselines.

## Loading the weights

From the checkout root, set `PYTHONPATH=src:flow_trials`. The following uses the archived validation choice. Pass `final=True` for the fully trained endpoint.

```python
from load_trial import load_trial
model, step = load_trial("proximal", "HARD_FAMILIES", device="cpu")
```

Use `REFERENCE` or `HARD_FAMILIES` with any key below. Each run has one training seed. Individualizing uses the corresponding Coset weights with a different decoder.

| Key | Reference selected | Hard selected | Final |
| --- | ---: | ---: | ---: |
| robust | 5000 | 5000 | 5000 |
| assignment | 1000 | 1000 | 5000 |
| quadratic | 0 | 5000 | 5000 |
| coset | 0 | 0 | 2000 |
| individual256 | 0 | 0 | 2000 |
| proximal | 500 | 1000 | 2000 |

The first three use `runs/<dataset>/<key>/{best,last}.pt`. Coset models use `coset_runs/weights/<dataset id>/<architecture>/<stage>/{best,final}.pt`. A selected step of zero preserves the initial stage. Both test sets share the 1,302 Reference pairs. Training settings also share transfer cases.

## Reproduction

The experiments used base commit cdeb78d with these model extensions. The GPU workers ran Python 3.10, PyTorch 2.7, NumPy 1.26.4, SciPy 1.15.3, pandas 2.3.3 and NetworkX 3.4.2 with pynauty, igraph and joblib. The local notebook requires IPython and the supplied 0.4.5 wheel. Its dependency cell can select newer NumPy-compatible packages. Numerical results can vary with the eigensolver and hardware.

From the repository root, enable the optional training switch in section 3.6 or run the following in a CUDA environment with fresh output folders. These commands preserve the archived trials. Serial execution takes longer than the original parallel schedule.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python flow_trials/reproduce.py runs/new_noise_trials
bash flow_trials/reproduce_cosets.sh runs/new_coset_trials
```

To rebuild the archived notebook tables from the stored benchmark records, run the following from the repository root. This regenerates the summaries, tables and notebook sections. The original solver records stay intact.

```bash
export PYTHONPATH=src
python flow_trials/report.py
python flow_trials/icml/render.py
python flow_trials/notebook.py
python -m unittest discover -s tests
```
