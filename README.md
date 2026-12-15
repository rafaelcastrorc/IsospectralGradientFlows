# Shared codebase for Project 1 Isospectral Gradient Flows

## Run a model or add a benchmark

**Section 12.10 contains the combined results.** Its tables are part of the notebook
and can be read without a kernel. They include all 120 configurations, with
per-condition tables for both training settings, external networks and noisy
molecules. Historical diagnostics and stages share a table with standalone
methods. The live list is printed separately. A dash denotes missing coverage.

To run **Adaptive Proximal Coset + Specialist with Structural Repair** on the
published weights, run through Section 8.1 and call `load_flagship()(A, B)`.
The result maps each source vertex to a target index. Each input must be a
symmetric binary adjacency matrix with zero diagonal, equal size and at least
one edge. Linux and macOS need a C++17 compiler for the first adaptive prediction.
Set `CXX` to a compiler executable if necessary. Subsequent predictions reuse
the compiled CPU kernels. The default tables require no compiler.

To score models, change just these Section 7 settings and run the notebook.

```python
MATCH_METHODS = ("adaptive_proximal_coset", "proximal_coset_flow", "faq_convex", "dgmc")
MATCH_PANELS = ("validation", "external")
MATCH_CONDITIONS = ("NGAB zinc",)  # None evaluates all 18 external conditions
```

Use `MATCH_PANELS = "all"` for validation, test, transfer, noise validation,
noise test, external and molecular data. Select `DATA_SOURCE` for the training
setting. The original `RUN_ALL` path also reads the combined comparison.
Use the panel selector for fresh runs of the selected methods.
Set `MATCH_METHODS = "all"` to select every live method. New evaluations
write scores, pair records and settings in separate notebook run folders.
The external inputs in [datasets/external_pairs.npz](datasets/external_pairs.npz)
include the observed graphs and mappings for 859 pairs. See
[external_sources.json](datasets/external_sources.json) for their sources.

For your own benchmark, run the default notebook once and use its functions.

```python
# order[i] is the true target index for source vertex i.
train = [alignment_case(train_A, train_B, train_order)]
held_out = [alignment_case(test_A, test_B, test_order)]
folder = fit_matcher("adaptive_proximal_coset", train, steps=10)
rows = benchmark_models(("adaptive_proximal_coset", "faq_convex"), "custom",
                        pairs=held_out, weights={"adaptive_proximal_coset": folder})
```

Omit the weights argument for the released models with default settings.
Set `MATCH_WEIGHTS` to a mapping of model IDs to saved folders to reopen a fit.
The adaptive fit updates five specialists while keeping the parent trajectories
and structural repair fixed. Its complete checkpoint is shared across settings.
The additional encoders (`tgae`, `dgmc`, `pcagm`, `chfgnn`) support fresh training
with `fresh=True` and continuation using the source graphs of the training split.
`chfgnn_faq` reuses the chained encoder. SIGMA and GADL optimize on each pair.
For the original architectures, use `CONTINUE_FROM` or Section 11 as before.
The new alignment rounds use a checksum manifest in each round folder.
The original training records and their round discovery are unchanged.


## Evaluate the baselines using saved weights

Open the [research notebook](Learned_Isospectral_Flows_Research_Template.ipynb)
from the repository root and run the cells in order. Defaults load existing
weights and saved validation results. The notebook extracts the data automatically and skips training.

| Location | Contents |
| --- | --- |
| [datasets/reference.zip](datasets/reference.zip) | Reference training, validation and test graphs with provenance |
| [datasets/hard_families.zip](datasets/hard_families.zip) | Extended graph families and provenance |
| [datasets/transfer_pairs.zip](datasets/transfer_pairs.zip) | Three transfer evaluation sets |
| [datasets/real_world/](datasets/real_world/) | Verified polymer and NCI negative partners for Section 12.9 |
| [datasets/noise_pairs/](datasets/noise_pairs/) | Frozen larger graphs, spectral radii and starting matrices |
| [trained_weights/](trained_weights/) | Selected model checkpoints, training records and final weights for ablations |
| [benchmark_results/](benchmark_results/) | Benchmark inputs, method records and scores |

The dataset IDs and internal ZIP paths are unchanged. The notebook also accepts
older ZIP names and a top-level `noise_pairs` folder. The [original experiment
bundle](https://github.com/rafaelcastrorc/P1_Isospectral_Gradient_Flows/blob/caf79ae/gi_experiments.zip)
remains in Git history for historical runs.

1. Use the [runtime wheel](dist/notebook_runtime-0.4.12-py3-none-any.whl) from the
   same branch. Section 1 installs it directly from disk.
2. Keep `datasets/`, `trained_weights/` and `benchmark_results/` together.

   | Runtime | Input setup | Saved experiments |
   | --- | --- | --- |
   | Local Jupyter | Open the notebook in a checkout. Leave the folders and wheel in place. | `runs/research_template` |
   | Colab | Upload the wheel to `/content` through the Files pane before Section 1. Put the three folders in **My Drive** or `/content`. | `/content/drive/MyDrive/gi_experiments/research_template` |
   | Kaggle | Attach the wheel and the three folders as inputs. Enable Internet if scientific packages need installing. | `/kaggle/working/research_template` |
   | Runpod | Use a PyTorch image and place the wheel and three folders on the volume at `/workspace`. | `/workspace/gi_experiments/research_template` |

   Section 1 detects the provider. Use `PROVIDER` to choose it explicitly or
   `LIBRARY_WHEEL` to point to a wheel in a different location. Use
   `REFERENCE_INPUT` in Section 7.1 to select a specific ZIP or extracted folder,
   `TRAINED_WEIGHTS_INPUT` for a `trained_weights` folder in a different location,
   `BENCHMARK_RESULTS_INPUT` for a `benchmark_results` folder in a different location,
   and `NOISE_PAIRS_INPUT` for a `noise_pairs` folder in a different location.

3. For the reference comparison, use the defaults in the first cell of
   Section 7.1 for the dataset, seed, and recovery method. Run Sections 1–10 in
   order. Section 8 loads and verifies the latest round of weights of each
   reference model trained on the selected dataset. Section 10.1 shows the stored
   baseline results on the frozen validation pairs. The notebook also records, without
   running, the macro accuracy of the baselines of both datasets on validation (Section
   10.1), held-out test (10.2), the transfer pair sets (10.3), noise validation (12.2) and
   noise test (12.3), and the starting-matrix tables of the reference models and fixed
   flows (12.5).

The original twelve architectures are stored by dataset, with one subfolder per round:

```text
trained_weights/
├── 9624d142d7f6d6f3f1ba5aff/        reference dataset
│   ├── learned_flow_with_recovery/round_1/
│   │   ├── best.pt
│   │   └── round.json
│   ├── recovery_network/round_1/
│   ├── spectral_score_network/round_1/
│   ├── anchor_supervised_score_network/round_1/
│   ├── spectral_two_start_learned_flow/round_1/
│   ├── double_bracket_flow_matching/round_1/
│   ├── schrodinger_bridge/round_1/
│   ├── robust_cayley_flow/round_1/
│   ├── quadratic_cayley_flow/round_1/
│   ├── assignment_flow/round_1/
│   ├── coset_projected_flow/round_1/
│   └── proximal_coset_flow/round_1/
└── 9acf8ebd677608dde3fd9517/        hard-families dataset
    └── the same twelve models
```

The two anchor flows of Section 3.7 are stored the same way, in
`anchor_flow/round_1/` (anchors held during the flow) and
`anchor_flow_released/round_1/` (anchors only in the start), for both datasets.

A round is one complete training run of a model. Its `best.pt` holds the
weights of the update with the highest validation score. Retraining a model in
Section 8 adds the next round, such as `round_2`, and leaves earlier rounds
unchanged. Section 8 and `graph_matching.training.weight_rounds.load_latest_rounds`
always load the latest round of each model. Outside the notebook, name the
dataset with `FrozenDataset` from `graph_matching.data.datasets`:

```python
import torch

from graph_matching.benchmarks.methods import TRAINED_MODELS
from graph_matching.data.datasets import FrozenDataset
from graph_matching.training.weight_rounds import load_latest_rounds

name = "spectral_two_start_learned_flow"
models, checkpoints, missing = load_latest_rounds(
    {name: TRAINED_MODELS[name]}, "trained_weights", FrozenDataset.REFERENCE,
    seed=0, device="cuda" if torch.cuda.is_available() else "cpu")
```

`round.json` records the experiment identifier, the selected update, the
validation score, the SHA-256 hash of `best.pt`, the dataset, the training
settings, and where the run came from. The archive stores the reference dataset
at `gi_experiments/datasets/9624d142d7f6d6f3f1ba5aff/data.pkl`.

On pairs with repeated eigenvalues the spectral score networks' scores depend on
the eigenvector basis the solver returns, so their validation score can differ from
the one in their `round.json`. The spectral two-start learned flow (notebook Section 3.3)
and double-bracket flow matching (Section 3.5) take 45 steps from each of two starts, and
the Schrödinger bridge (Section 3.4) takes 50 steps, so their results can also differ
between devices on some pairs. The
bridge's variants with 1 step and with FAQ refinement load the bridge's round.

### Run the complete notebook

Open the notebook from a checkout with the complete `datasets/` directory.
Choose `DATA_SOURCE` in Section 7.1 and run all cells in order. Leave Section 11
in skip mode unless you want an additional custom model.

| Goal | Set in Section 7.1 |
| --- | --- |
| Run all comparisons on a small sample | `QUICK_CHECK = True` and `RUN_ALL = True` |
| Load matching benchmarks and run extra ablations | `RUN_ALL = True` |
| Recompute every benchmark including held-out data | `RUN_ALL = True` and `FORCE_REEVALUATION = True` |
| Repeat only the supplemental comparisons alongside default validation | `RUN_ABLATIONS = True` |
| Train every architecture and evaluate it | `TRAIN_ALL = True` |
| Fine-tune selected weights | `CONTINUE_FROM = {"assignment_flow": 1, "proximal_coset_flow": "latest"}` |

Full training and fresh evaluation can take substantial GPU time. Run once for
each frozen dataset with the same `TRAINING_RUN` to populate the joint ranking.
The notebook prints output paths under the workspace. Original Markdown tables
preserve the reported results. Live tables show the current computation.

`TRAIN_ALL` starts with empty weights and trains the seven original models first.
Dependent models use the newly selected two-start checkpoint. Reusing the run
name resumes interrupted training and skips completed models. Pick another run
name for a new experiment. `CONTINUE_FROM` copies the weights into a new model,
starts a new optimizer schedule, and records the parent checkpoint. For example,
`ROUND_OVERRIDES = {"assignment_flow": {"updates": 500, "learning_rate": 0.0001}}`
shortens a requested Assignment run. The training switches refresh affected
benchmark rows, including held-out evaluations. Add `RUN_ALL = True` when
fine-tuning to include the additional ablations.

Sections 12.6–12.7 evaluate the additional checkpoint, prior, decoder and
search variants directly. The cell saves pair rows, macro scores and the
paired interval in a separate workspace folder for each invocation. For the
Cayley and coset comparisons, a round retains `final.pt` and its hash if the
last update differs from the selected update. Otherwise both use `best.pt`.

### Retrain the reference models

Retraining is off by default. To retrain, list the models in
`RETRAIN_REFERENCE_MODELS` in Section 7.1, for example
`("learned_flow_with_recovery", "recovery_network")`. Set `DATA_SOURCE` to `FrozenDataset.REFERENCE` or
`FrozenDataset.HARD_FAMILIES`, keep `QUICK_CHECK = False` and `CUSTOM_DATASET = False`, and
run Sections 1–8.

Section 8 uses the schedules in `TRAINED_MODELS`. The original seven reference models
run for 40,000 updates. The two Cayley variants and Assignment Flow use 5,000
noise-aware updates. Coset Projected and Proximal Coset train their refinement stages
for 2,000 updates. The Cayley and coset variants start from spectral two-start round 1.
Individualizing Coset shares the selected Coset Projected weights. Search alone and
the support-only Assignment diagnostic require no training.

Section 8 saves the
validation-selected weights as the next round for the selected dataset. Earlier
rounds stay unchanged, and every later section uses the new round. Each run of
Section 8 trains a new round of every listed model: if training is interrupted,
remove the models that finished from `RETRAIN_REFERENCE_MODELS` and run Section 8
again, which resumes the interrupted one.

Training writes to a workspace under `notebook_runs/<TRAINING_RUN>`.
The input weights can be read-only. For the same dataset and run name,
`CONTINUE_FROM`, `RUN_ALL` and `RUN_ABLATIONS` look for fine-tuned weights first,
then rebuilt weights, then published weights. Explicit input folders take precedence.
The default configuration uses published weights. If a multi-model fine-tune
stops, remove the completed keys before resuming.

## Stored baseline results

The notebook does not evaluate the baselines by default. Sections 10 and 12 load
the results stored in the repository's `benchmark_results/<dataset>/<benchmark>/`.
Each benchmark folder holds the pairs and one folder per method:

- `pairs.csv.gz`: what describes each pair, such as its family, size and noise.
- `pairs.json`: what the pairs depend on (the split, the dataset, the pair
  fingerprints and the noise settings).
- `<method>/results.csv.gz`: the method's results on each pair.
- `<method>/non_isomorphic_results.csv.gz`: an exact method's certificates, for
  the transfer pair sets.
- `<method>/record.json`: what the method's rows depend on besides the pairs (its
  code, its model's code, configuration and trained weights, the evaluation settings
  it reads, and the seed) and the runtime that produced them. Library functions are
  identified by their public names, so other library versions load the same results.

Each method's record covers that method alone. Adding a reference model, or
retraining or editing one method, leaves the stored rows of every other method in
place. A model from Section 11 still runs and is compared with these rows.

When a method's stored rows are missing or no longer match, the notebook stops and
names each such method and what changed. To evaluate and store them:

1. In Section 7.1, set `STORE_BENCHMARK_RESULTS = True`, keep
   `QUICK_CHECK = False` and `CUSTOM_DATASET = False`, and set `DATA_SOURCE` to
   `FrozenDataset.REFERENCE` or `FrozenDataset.HARD_FAMILIES`.
2. Run Sections 1–12. For every baseline benchmark of that dataset (validation,
   held-out test, the three transfer pair sets, noise and larger graphs on
   validation and test, and the starting-matrix benchmark), they evaluate and store
   only the methods whose rows are missing or no longer match, and load the
   others. The `TEST` prompt is not shown.
   For a full rerun even when the stored rows match, also set
   `FORCE_REEVALUATION = True`. This replaces the selected results. Set
   `BENCHMARK_RESULTS_INPUT` to a separate output directory to keep the originals.
   Section 12.8 recomputes the ranking from the two stored datasets when both are available.
3. Write the output of `graph_matching.benchmarks.reports.recorded_results_markdown`
   into the recorded tables of Sections 10.1, 10.2, 10.3, 12.2, 12.3 and 12.5, below each
   heading and note.
   `tests/test_benchmark_results.py` fails while they differ from the stored results.
4. Commit the `benchmark_results` folder and the notebook.

Storing results requires a writable destination.
`BENCHMARK_RESULTS_INPUT` points to a copy elsewhere. A quick check or a custom dataset has no stored results:
its baselines are evaluated once in the workspace, and that saved comparison is
reused.

## Evaluate on the hard-families dataset and the transfer pairs

[`datasets/hard_families.zip`](datasets/hard_families.zip) holds a
second frozen dataset: the reference generator families plus strongly regular,
CFI and Latin square graphs (6,481 training structures, 292 validation pairs,
1,318 test pairs). Its trained weights are in
`trained_weights/9acf8ebd677608dde3fd9517/`.

[`datasets/transfer_pairs.zip`](datasets/transfer_pairs.zip) holds three pair sets that no
model trains on: larger hard graphs and molecules, NCI molecule pairs, and
polymer chain pairs. The last two include non-isomorphic pairs.

1. Put the ZIPs where the notebook finds `datasets/reference.zip` (see the table
   above), or set `REFERENCE_INPUT` and `TRANSFER_INPUT` in Section 7.1 to
   their paths.
2. Set `DATA_SOURCE = FrozenDataset.HARD_FAMILIES` in Section 7.1 and run Sections 1–10.
   Section 10.1 shows the stored results of every baseline on the validation
   pairs, including the nonlearned methods listed in Section 5 and the anchor
   search scored by each spectral score network. `BASELINE_METHODS` selects the
   nonlearned methods shown. `ANCHOR_STATES` is the number of anchor lists each
   anchor search may try per pair (32 by default, the budget the spectral score
   networks were evaluated with).
3. To show the frozen baselines on the held-out test pairs, set
   `SHOW_BASELINE_TEST = True` in Section 10.2 and type `TEST` at the prompt.
   For the transfer pairs, set `SHOW_TRANSFER_BASELINES = True` in Section
   10.3. Accuracy counts isomorphic pairs; a separate table reports which exact
   methods certify the non-isomorphic pairs.

The baseline rows come from the stored results (see Stored baseline results). After extraction the workspace contains the following inputs.

```text
gi_experiments/
├── datasets/9acf8ebd677608dde3fd9517/data.pkl
└── transfer_pairs/
    ├── larger_hard_graphs_and_molecules/pairs.pkl
    ├── nci_molecule_pairs/pairs.pkl
    └── polymer_chain_pairs/pairs.pkl
```

## Train a model of Section 8 again

In Section 11.2, set `CUSTOM_MODE = "train"` and `CUSTOM_ARCHITECTURE` to
`"learned_flow_with_recovery"`, `"recovery_network"`, `"spectral_score_network"`,
`"anchor_supervised_score_network"`, `"spectral_two_start_learned_flow"`,
`"double_bracket_flow_matching"`, `"schrodinger_bridge"`, `"anchor_flow"` or
`"anchor_flow_released"`. Section 11.3 trains that model
with its own loss on the selected dataset, and the spectral score networks are also compared
with their anchor search. The spectral two-start learned flow, double-bracket flow matching
and the Schrödinger bridge select their checkpoints and are compared with their own decoders.
The sweep below varies single-network flows only. To add a round of a reference model's
weights instead, use `RETRAIN_REFERENCE_MODELS`.

## Compare a model on noisy and larger graphs

Section 12 shows the stored results of every baseline, and evaluates the model
selected in Section 11.3, on noisy copies of the frozen pairs and on larger
generated graphs.

- Each noisy copy removes random edges of `B` and adds as many random
  nonedges: one swap, or 2%, 5%, 10%, or 20% of the edges, with three copies
  per level. `A`, `P`, and `T0` stay frozen.
- Larger pairs with 96, 128, and 256 vertices come from the dataset's own
  generators and seeds. For the hard-families dataset these are the reference
  families; its larger hard graphs are in the transfer pair sets.
- Every model runs once per pair from its frozen `T0`.

The repository's `datasets/noise_pairs` folder holds the larger pairs, the extra starting
matrices of Section 12.5 and the spectral radius of every noisy copy of `B`, so the
benchmarks of the two frozen datasets evaluate the same pairs on every computer.
The random starting matrices come from a QR factorization and the spectral radii
from an eigenvalue solver, whose last bits depend on the processor and the number of
BLAS threads. The noisy copies themselves are drawn from seeds, which give the same
edges everywhere. `graph_matching.benchmarks.noise_inputs.write_noise_inputs` wrote
the folder, and `datasets/noise_pairs/noise_pairs.json` records the settings of Section 12.1 it
holds inputs for, which those settings must match. The folder keeps the inputs of each
set of pairs in separate files, and each stored benchmark records the identity of the
files it reads, so changing one file marks out of date only the results that read it.

Section 12 evaluates the Schrödinger bridge on noise, larger graphs and all ten
starting matrices. The four rows share the same trained round for each dataset.
They compare 1 and 50 sampling steps with Hungarian rounding or FAQ refinement.
The sampler computes the rotation logarithm from a real symmetric eigendecomposition.
Existing bridge checkpoints load without retraining.

The stored bridge results reuse the first polar projection for the one-step variants
and the final projection for the 50-step variants. Each decoder sees the same scores
at a given step. The parallel run used CUDA for the network and CPU or CUDA for
the rotations. The reported bridge times are approximate shared-run measurements.
Use a fresh run on one device to compare latency. Regenerating the entire ten-start
benchmark is compute-intensive. The notebook loads stored results by default.

A prediction is correct only if it maps `A` exactly onto the clean `B`. The
report also shows edge and vertex agreement and timing for each noise level,
graph size, and family. The per-pair rows are in the stored results and in
every comparison saved with a selected model.

1. Select or load a model in Section 11.3. To compare only the baselines, leave
   `CUSTOM_MODE = "skip"`.
2. In Section 12.1, set `SHOW_NOISE_VALIDATION = True` and run Section 12.2
   for the validation comparison.
3. For final reporting, set `SHOW_NOISE_TEST = True` in Section 12.4
   and type `TEST` at the prompt.

Section 12.5 is a separate benchmark of how each model depends on its starting
matrix. Set `SHOW_START_SENSITIVITY = True` in Section 12.1 to show it on the
validation split. Each model runs from its frozen `T0` and from seeded Haar
matrices, read from `datasets/noise_pairs`, up to the largest of `START_BUDGETS`. The report
shows the accuracy from each start, and its mean, minimum, and maximum. On clean pairs
it shows restarts that stop at the first start that maps `A` exactly onto `B`. At
every noise level it keeps, for each pair, the start with the fewest mismatched vertex
pairs, and shows that start's accuracy and the total time of all starts. How often
some start is correct needs the planted relabeling, so it appears only as a labeled
diagnostic.

To evaluate a custom dataset, set `CUSTOM_DATASET = True` in Section 7.1. The noisy copies,
larger pairs and extra starting matrices are then computed from its frozen pairs and
generators on the computer that runs the notebook.

## Polymer and NCI transfer diagnostics

Section 12.9 integrates the real-world benchmark from [PR #8](https://github.com/rafaelcastrorc/P1_Isospectral_Gradient_Flows/pull/8)
at `9d3212b`. The original 54-condition ranking and trained rounds stay separate.
The clean tables reuse Section 10.3. For the selected frozen dataset, set
`SHOW_REAL_WORLD = True` in Section 12.9 to load the tables or
`PLOT_REAL_WORLD = True` to draw the curves. The plots require matplotlib.
The full-dataset `RUN_ALL`, storage and forced evaluation settings apply here as well.
The section skips custom and quick-check datasets. When uploading individual
files, include `datasets/real_world/hard_negatives.json.gz` or provide its
location with `HARD_NEGATIVES_INPUT`.

The noise comparison covers 500 polymers and 500 NCI molecules at one swap,
2%, 5%, 10% and 20%. Each level uses draw zero with seed 20261203.
The same planted maps and starting matrices apply to all methods. The two
training settings share test pairs. All percentages here weight pairs equally.
The notebook shows three distinct metrics.

- Exact recovery accepts any correspondence matching the original clean graphs.
- As good as planted requires at least the planted edge agreement on the observed
  graph. A different correspondence can meet this threshold without exact recovery.
- Edge correctness measures the fraction of source edges preserved in the observation.

The two new result folders per training dataset, `noise_real_world_polymer` and
`noise_real_world_nci`, follow the existing per-method storage format. The
[graph diagnostics](benchmark_results/real_world/) are shared by both training
settings. They include symmetry measurements for 1,000 clean source graphs and
invariant tests and certificate timings for 1,000 original and 1,118 additional
negative pairs. Nauty and Bliss certify non-isomorphism independently. Neither
is used to repair a learned prediction.

The stored runs use the repository's batch size of 16 within chunks of 25
pairs. On the x86 Lambda image with PyTorch 2.7, some singular value
decompositions failed to converge. The affected chunks ran successfully with
`OPENBLAS_CORETYPE=Sandybridge` set before starting Python. Their method records
list the affected chunks. No solver or tolerance was changed. Other platforms
can use the default BLAS settings.

The frozen partner file contains edge lists and identifiers. The loader recomputes
graph identities with the local canonicalizer. Of the new pairs, 990 match the degree
sequence but differ under color refinement (1-WL), and 128 match both invariants.
To regenerate candidates, pass the transfer positives in archive order to
`graph_matching.data.real_world.generate_partners(key, positives)` with key
`"polymer"` or `"nci"`. No hard negative is used in training or checkpoint selection.

## Tune a single-network learned flow

1. In Section 11.2, set `CUSTOM_MODE = "sweep"`. Edit `SWEEP_FLOW_STEPS` for
   the number of Cayley steps per forward pass, `SWEEP_CAYLEY_STEP_SIZES` for
   the size of each Cayley step, and `FLOW_LOSS_WEIGHTS` for the objectives.
   The `updates` setting in `SWEEP_TRAINING_OVERRIDES` counts optimizer updates
   per trial.
2. Run Section 11.3. The sweep ranks trials by validation macro accuracy with
   Hungarian recovery and saves a CSV with the scores, settings, and checkpoint
   paths. The notebook loads the top checkpoint and compares it with the
   baselines on the same validation pairs.
3. For final reporting, set `EVALUATE_CUSTOM_TEST = True` in Section 11.4 after
   choosing the checkpoint and evaluation settings. Run the cell and type
   `TEST` at the prompt to confirm. The ZIP contains the test split for
   reproducibility.

During training, Section 11.3 saves `loss_curve.png` and `loss_curve.csv` in
each trial directory when saving a checkpoint. The top panel compares a fixed
training sample with the validation split at each validation check using the
same objective and temperature. The lower panel shows the loss on training
batches under the optimizer's schedule. Run the training cell with internet
access if the runtime needs to install Matplotlib.
If a resumed checkpoint has no loss point at its saved update, the trainer
measures one there before training continues.

Custom training of a single-network flow defaults to
`activation_checkpointing="auto"`. It checks free CUDA memory against an
estimate for the largest configured batch and retries the same batch with
activation checkpointing if CUDA runs out of memory before the optimizer update.
Set `"activation_checkpointing": "on"` or `"activation_checkpointing": "off"` in
`SWEEP_TRAINING_OVERRIDES` for a sweep or `CUSTOM_TRAINING_OVERRIDES` for a
single run. All three policies keep saving `latest.pt` and `best.pt` on schedule.
The Section 8 architectures have no such control: they ignore `"auto"` and
reject `"on"` and `"off"`, and the learned flow always recomputes its flow steps
during training.

## Save and resume across providers

1. Wait for the source run to write `latest.pt`, then stop that training
   session. For a single run, transfer `latest.pt`. For a sweep, transfer the
   `sweep` directory with its trial folders. The trainer saves a checkpoint at
   each configured checkpoint interval and at the end of training. The
   `best.pt` file is the selected model for evaluation.
2. Put the transfer files on Drive for Colab, attach them as a Kaggle input,
   or copy them to Runpod or local storage. In Section 11.2, set `CUSTOM_RESUME_INPUT`
   to the full path to `latest.pt` for `CUSTOM_MODE = "train"`, or to the
   directory of trial folders for `CUSTOM_MODE = "sweep"`.
3. Use the same data, seed, model, loss, and training settings, including the
   total update budget. Run Section 11.3. The trainer prints the saved update,
   restores optimizer and sampling state, and saves subsequent checkpoints in
   the destination's writable experiment folder. A sweep reuses matching trials
   and starts trials that have no matching checkpoint.

On the same Drive folder or Runpod network volume, use the same settings and
leave `CUSTOM_RESUME_INPUT = None` to resume in place. Save or download Kaggle
outputs before ending the session. [Kaggle notebook documentation](https://www.kaggle.com/docs/notebooks)
[Runpod network volumes](https://docs.runpod.io/storage/network-volumes)

Section 13 can export a ZIP with the reference dataset, saved checkpoints, and
reports. Stop writers first, then run the cell with `CREATE_BACKUP = True`.
Set `REFERENCE_INPUT` to that ZIP on the destination notebook. Restore fills in
missing files while preserving existing files. If a restore is interrupted,
rerun Section 7.1 with the ZIP available. Set `REFERENCE_INPUT` to its new path
if you moved it.

For a run with `CUSTOM_DATASET = True`, also transfer the exact `data.pkl`
from `research_template/custom_datasets` and set `CUSTOM_DATA_INPUT` to that
file in Section 7.1. The frozen dataset `DATA_SOURCE` comes from its existing archive.

Hardware, library versions, the CUDA solver preference, and activation
checkpointing settings are recorded with the run. Changing runtimes can affect
floating-point results. A custom `latest.pt` without a `portable_resume`
record resumes only on the runtime that wrote it: resume it there once with the
same training settings, and transfer the `latest.pt` it then writes. The
reference models keep using their rounds of weights in Section 8.

## Use the runtime library from Python

The wheel installs three import packages. `experiment_runtime` provides device
selection, workspaces, backups, and local or Runpod storage for Python scripts.
`notebook_runtime` adds Colab and Kaggle adapters and provider detection.
`graph_matching` holds the research code the notebook imports, in five
subpackages: `data` (graph generators, pairs, frozen datasets, permutation
utilities and the non-isomorphic pairs that train the Schrödinger bridge's gate),
`models` (the score networks, the learned flows and the Schrödinger bridge),
`solvers` (the matching algorithms), `training` (the trainer, the reference
objectives, checkpoints and saved rounds) and `benchmarks` (evaluation, the
compared methods, the noise benchmark and its frozen inputs, stored results and reports); `identity`
fingerprints code and data. It needs PyTorch, NumPy, SciPy, pandas,
NetworkX, pynauty, joblib (to solve pairs in parallel processes), IPython (for
the tables in `benchmarks.reports`) and, for Bliss, python-igraph. The FAQ convex-relaxation start and GRAMPA are ported from code
under their own licenses, included in `graph_matching/solvers/third_party_licenses/`.
The wheel keeps its distribution name so an existing install can upgrade in place.

```bash
python -m pip install --no-index --no-deps dist/notebook_runtime-0.4.12-py3-none-any.whl
```

For a standalone script, use an explicit provider.

```python
from experiment_runtime import LocalProvider

runtime = LocalProvider(root="runs").prepare()
device = runtime.configure_torch().device
workspace = runtime.open_workspace("my_project")
checkpoint_dir = workspace.output_dir("checkpoints")
```

On Runpod, use `RunpodProvider(volume_path="/workspace")` from the same
package to keep the script's outputs on the attached network volume.
In a notebook, use automatic provider detection.

```python
from notebook_runtime import resolve_provider

runtime = resolve_provider()
compute = runtime.configure_torch()
workspace = runtime.prepare().open_workspace("my_project")
checkpoint_dir = workspace.output_dir("checkpoints")
```

When CUDA preflight is enabled, the runtime selects cuSOLVER and checks
forward and backward passes. If that check fails, it retries with the solver
preferred before and keeps that solver if the check passes. The notebook runs the
check on the configured training batch shapes before custom training. On a GPU
with compute capability 7.5, such as Colab's Tesla T4, with PyTorch
`2.14.1+cu130`, the default and MAGMA solvers fail on batched solves: the
runtime replaces the default solver with cuSOLVER even without preflight, and
preflight has no fallback.

Run the test suite from the repository root with
`PYTHONPATH=src python -m unittest discover -s tests -v`.
