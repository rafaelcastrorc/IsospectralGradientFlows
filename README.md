# Shared codebase for Project 1 Isospectral Gradient Flows

## Completed optimized spectral flows

The integration includes both completed 45-step single-network spectral flows,
their original checkpoint bytes and decoder, and explicit optional paired-anchor
flow inference. Start with [the integration guide](SPECTRAL_FLOW_INTEGRATION.md)
or [the shared notebook](Integrated_Spectral_Flow_OPC_Anchors.ipynb).
The methods are `optimized_flow_sr`, `optimized_flow_sre`, and their `_deep32`
variants. The existing `learned_flow` name continues to identify the original
flow-plus-recovery reference model. Saved results are identified by their actual
training cohort and protocol; integration does not retrain the models.

## Integrated graph matching methods

The notebook and Python scripts share the same models, training function,
solver interface and metrics in `src/gi_methods`. Section 11.6 adds the spectral
scorer, anchor-conditioned scorer, paired-anchor search and their combinations.
The original reference definitions in Sections 2–6, archive and saved reference
weights are preserved.

1. Restore the supplied assets with `python scripts/restore_assets.py`.
2. Run `python scripts/setup_environment.py` in an environment with PyTorch.
3. Run `python scripts/check_methods.py` to exercise every backend on fresh sanity
   graphs. These checks do not score the held-out datasets.
4. Use notebook Section 11.6 or the commands below. Its default mode is `skip`.

The expanded assets are present in this checkout. `gi_integrated_assets.zip`
contains the data, common-training weights and native Nauty backend for transfer;
its SHA-256 file accompanies it. Transfer this ZIP alongside the original
`gi_experiments.zip` and the 0.3.5 wheel. Restore into the notebook's working
folder before running it. Section 12 backs up workspace outputs; use
`python scripts/package_assets.py` to package these additional inputs.

### Shared training and validation

The reference archive has 6,428 TRAIN bases, 276 validation pairs and 1,302 test
pairs. The expanded professor dataset has 6,481 TRAIN bases, 292 validation pairs
and 1,318 ID test pairs. It adds hard synthetic families while keeping molecular
and polymer transfer pairs outside training and validation. Do not pool the two
cohorts' result tables.

All four expanded-data networks were trained from seed 0 for 20,000 optimizer
updates using the same `fit`: Adam at 0.0003, cosine decay to 5%, uniform size
sampling with balanced families, batch cap 32 and matrix-element budget 32,768.
Temperature decreases from 0.5 to 0.1; gradient clipping is 1. Validation runs every
1,000 updates; checkpoints save every 250. Selection uses plain Hungarian
family-size macro exact GI, includes step zero, and retains the earliest strict
best. Each model retains its declared loss; the anchor scorer conditions half
of training examples using true TRAIN anchors. Inference proposes anchors without
access to planted labels. The selected common20k checkpoints are at updates
18,000 (learned flow), 14,000 (score only), 16,000 (spectral scorer) and 10,000
(anchor scorer). Their checksums are in `weights/common20k/manifest.json`.

```bash
python scripts/train.py --model anchor_nn --device cuda
python scripts/train.py --model anchor_nn --smoke
python scripts/train.py --model anchor_nn --device cuda --resume PATH_TO_LATEST_PT
python scripts/compare.py --split validation --methods nauty bliss spectral spectral_deep32 spectral_nn anchor_nn spectral_nn_deep32 anchor_nn_deep32 --output runs/validation.jsonl
```

The two-update smoke run uses a separate small subset and output folder; it is
not a formal score. New training exports a `selected` folder containing a
validation-selected model and manifest. Pass that folder with `--weights` to
compare that trained method. Use a separate output root for each training
configuration. The bundled historical `best.pt` files are for inference; they do
not contain optimizer state for resuming those old runs.

After fixing methods, checkpoints and settings on validation:

```bash
python scripts/compare.py --split opc --methods nauty bliss spectral spectral_deep32 spectral_nn anchor_nn spectral_nn_deep32 anchor_nn_deep32 --validation-report runs/validation.json --confirm-test TEST --output runs/opc.jsonl
```

Use `--split test`, `synthetic_ood` or `molecular` for the other cohorts. Test
requires a completed matching validation report and explicit `TEST` confirmation.
In the notebook, rerun integrated validation after changing settings, then enable
`EVALUATE_INTEGRATED_TEST` and type `TEST`. Reports contain pair-level predictions,
checkpoint/data/code identities, statuses and a summary CSV. The original notebook's
recorded results are historical; the new cells do not reproduce them implicitly.

### Data and OPC conversion

| Cohort | Cases | Role |
| --- | ---: | --- |
| Expanded synthetic ID | 1,318 positive | Held-out ID test |
| Existing hard/molecular OOD | 185 positive | Separate transfer test |
| Fresh NCI molecules | 500 positive + 500 negative | Molecular transfer test |
| OPC finite polymer chains | 500 positive + 500 negative | Polymer transfer test |

The OPC release provides repeat-unit **SMILES**, not ready-made GI pairs.
`fetch_opc.py` downloads the released public/private CSV files without credentials.
`prepare_opc.py` joins two terminal single-bond wildcard attachment sites into
chains with 2, 4 or 8 repeats, removes wildcard atoms, hydrogen-caps the ends and
sanitizes the resulting molecules. Only connected chains with 8–256 heavy atoms
are eligible. Unsupported ports, radicals, invalid chemistry, duplicate topology
and overlap with existing data are excluded and recorded. The 3,502 source rows
produce 8,279 eligible distinct candidate topologies; 500 bases are frozen before
any model scoring. They are finite-chain benchmarks, not infinite periodic
polymers or noisy graph matching pairs.

Each positive pair is a random relabeling with a stored planted permutation.
Each negative pair uses distinct graphs with the **same number of nodes**, checked
non-isomorphic by Nauty. Selection is deterministic and stratified by size.
Pairs can share bases and chain lengths can share monomers; pair counts are not
independent sample counts. The OPC CSV names `public` and `private` retain their
source meaning and do not define this project's GI train/test split.

Every method receives the same simple, undirected, unweighted heavy-atom
adjacency matrices and `T0`. Atom/bond types, SMILES, endcaps, repeats and source
rows remain metadata. No molecular property labels are used. Both molecular
cohorts are OOD only; neither changes TRAIN sampling or checkpoint selection.

```bash
python scripts/fetch_opc.py
python scripts/prepare_opc.py
```

The shared pair schema stores `A_raw`, `B_raw`, normalized `A`, `B`, `T0`, `P`,
`label`, `n`, `family`, graph identities and case identity. Negative pairs use
`P=None`. The professor `data.pkl` retains the template's existing format, while
signed OOD files use `cases` plus checksummed JSON manifests. Training reads only
`train_validation.pkl`; OOD files are opened only by evaluation.

### Methods and metrics

| Methods | Interface |
| --- | --- |
| Spectral, spectral + paired anchors | `spectral`, `spectral_deep32` |
| Spectral NN, anchor-conditioned NN | `spectral_nn`, `anchor_nn` |
| NN with paired anchors | `spectral_nn_deep32`, `anchor_nn_deep32` |
| Reference spectral, fixed/nonnegative flow | `spectral_reference`, `fixed_flow`, `nonnegative_flow` |
| Learned flow and score-only NN | `learned_flow`, `score_only` |
| Completed spectral single-network flows | `optimized_flow_sr`, `optimized_flow_sre` |
| Completed flows with additional paired-anchor search | `optimized_flow_sr_deep32`, `optimized_flow_sre_deep32` |
| Exact solvers | `nauty`, `bliss` |
| Spectral/optimization comparisons | `klus_32`, `klus_4096`, `grampa`, `faq_j`, `faq_dcx`, `faq_spectral` |

All use `Solver(method, ...).solve(A_raw, B_raw, T0)` and return a permutation,
status, timing and search statistics. Networks also expose the same
`(A, B, T0) -> scores` contract for `fit`. Thus training and nontrainable search
remain components of one framework. The 32-state anchor cap is configurable
with `--states 16` and frozen on validation. For optimized flows it is a shared
additional budget after their retained legacy decoder; the extra legacy guesses
and actual flow trajectories are reported separately. An attempted
state is one proposed anchor list, including incompatible guesses; it is not
a neural training update. Search is bounded and does not guarantee complete GI.

Exact GI on positives requires a bijective permutation satisfying
`A_raw == B_raw[p, p]`. NodeAcc compares with the planted permutation, and is
reported both on all positives and on rigid positives. A valid alternative
automorphism can give exact GI = 1 with lower planted NodeAcc. Negatives have
NodeAcc=N/A. Only Nauty/Bliss can return `NONISO`; a failed heuristic is
`UNKNOWN`. Negative certification, unknowns, errors and timeouts are separate
from positive exact GI. No threshold fitted on held-out negatives is used.

Comparisons use batch size one and the same per-pair 10-second wall-clock cap.
Timing includes graph normalization, seed construction, search/flow, rounding and
verification; it excludes imports, weight loading and IPC. The first timed call
can include kernel startup. Reported historical notebook timings may use
amortized batches and should not be compared directly. CPU uses one Torch and BLAS/OpenMP thread;
TF32 is disabled in the comparison worker. Choose the same device per comparison.

On Windows, Nauty calls the actual pinned 2.9.3 `densenauty` native library through
`ctypes`, including canonical labels and group sizes. Other platforms use
`pynauty`. Bliss uses igraph's actual C backend. No solver is substituted under
another name. Windows' pinned ABI and files are recorded under `tools/nauty`;
run the backend checks on each new platform. The included native library is
Windows x64 only; Linux/macOS require a working `pynauty` installation.

The original runtime tests and new GI contract tests can be run together:

```bash
python scripts/run_checks.py
python scripts/check_portable.py
```

## Evaluate the baselines using saved weights

The archive contains the reference dataset, both original trained baseline
checkpoints, and their run files and recorded comparisons. The notebook loads
the saved weights, computes validation scores, and shows the recorded test tables.
[Download the experiment archive](gi_experiments.zip).

1. Open the [research template notebook](Learned_Isospectral_Flows_Research_Template.ipynb)
   and get the [runtime library wheel](dist/notebook_runtime-0.3.5-py3-none-any.whl)
   from the same branch. Section 1 installs the wheel directly from disk.
2. Put the wheel and archive where the notebook can find them.

   | Runtime | Input setup | Saved experiments |
   | --- | --- | --- |
   | Colab | Upload the wheel through the Files pane. Put the extracted `gi_experiments` folder or `gi_experiments.zip` in **My Drive**. You can also upload the ZIP through the Files pane. | `/content/drive/MyDrive/gi_experiments/research_template` |
   | Kaggle | Attach the wheel and experiment ZIP as notebook inputs. An extracted reference folder also works. Enable Internet if scientific dependencies need installing. | `/kaggle/working/research_template` |
   | Runpod | Use a CUDA-enabled PyTorch image with a network volume mounted at `/workspace`. Put the wheel and ZIP on that volume. | `/workspace/gi_experiments/research_template` |
   | Local Jupyter | Start the notebook from a checkout of this branch. Section 1 finds the wheel in `dist/`, and Section 7.1 finds the ZIP or extracted reference folder in the repository root. | `runs/research_template` |

   Section 1 detects the provider. Use `PROVIDER` to choose it explicitly or
   `LIBRARY_WHEEL` to point to a wheel in a different location. Use
   `REFERENCE_INPUT` in Section 7.1 to select a specific ZIP or extracted folder.

3. For the reference comparison, use the defaults in the first cell of
   Section 7.1 for the dataset, seed, and recovery method. Run Sections 1–10 in
   order. Section 8 loads and verifies the saved weights. Section 10.1 reports
   scores on the frozen validation pairs. Section 10.2 shows the recorded
   test results for the original baselines.

The archive stores the reference dataset and original learned-flow (update
16,000) and recovery-only (update 13,000) checkpoints at these paths.

```text
gi_experiments/
└── datasets/9624d142d7f6d6f3f1ba5aff/
    ├── data.pkl
    ├── learned_flow/35363363223f0cd31fec248f/best.pt
    └── score_only/19af3c98da663e606c9ad4f7/best.pt
```

## Tune a single-network learned flow

1. In Section 11.2, set `CUSTOM_MODE = "sweep"`. Edit `SWEEP_FLOW_STEPS` for
   the number of Cayley updates per forward pass, `SWEEP_CAYLEY_STEP_SIZES` for
   the size of each Cayley update, and `FLOW_LOSS_WEIGHTS` for the objectives.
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
Resuming an older checkpoint starts the comparison at its saved update.

Custom training defaults to `activation_checkpointing="auto"`. It checks free
CUDA memory against an estimate for the largest configured batch and retries the
same batch with activation checkpointing if CUDA runs out of memory before the
optimizer update. Set `"activation_checkpointing": "on"` or
`"activation_checkpointing": "off"` in `SWEEP_TRAINING_OVERRIDES` for a sweep
or `CUSTOM_TRAINING_OVERRIDES` for a single run. All three policies keep saving
`latest.pt` and `best.pt` on schedule.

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

Section 12 can export a ZIP with the reference dataset, saved checkpoints, and
reports. Stop writers first, then run the cell with `CREATE_BACKUP = True`.
Set `REFERENCE_INPUT` to that ZIP on the destination notebook. Restore fills in
missing files while preserving existing files. If a restore is interrupted,
rerun Section 7.1 with the ZIP available. Set `REFERENCE_INPUT` to its new path
if you moved it.

For a run with `DATA_SOURCE = "custom"`, also transfer the exact `data.pkl`
from `research_template/custom_datasets` and set `CUSTOM_DATA_INPUT` to that
file in Section 7.1. The reference dataset comes from the existing archive.

Hardware, library versions, the CUDA solver preference, and activation
checkpointing settings are recorded with the run. Changing runtimes can affect
floating-point results. To transfer a custom `latest.pt` created before
portable resume was added, first open it with the updated notebook on the
original runtime with the same training settings. Transfer the new
`latest.pt` it writes. The frozen baselines continue to use their original
`best.pt` files in Section 8.

## Use the runtime library from Python

The runtime exposes two import packages; `gi_methods` adds the shared GI framework. `experiment_runtime` provides device
selection, workspaces, backups, and local or Runpod storage for Python scripts.
`notebook_runtime` adds Colab and Kaggle adapters and provider detection.
The wheel keeps its distribution name so an existing install can upgrade in place.

```bash
python -m pip install --no-index --no-deps dist/notebook_runtime-0.3.5-py3-none-any.whl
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

When CUDA preflight is enabled, the runtime tests cuSOLVER first. If cuSOLVER
fails, the runtime verifies the previous solver preference. The notebook checks
forward and backward on the configured training batch shapes before custom
training. On the `sm_75` build of PyTorch `2.14.1+cu130`, preflight uses
cuSOLVER to avoid the batched-solve failure reproduced on Colab's Tesla T4.

Run the adapter suite from the repository root with
`PYTHONPATH=src python -m unittest discover -s tests -v`.
