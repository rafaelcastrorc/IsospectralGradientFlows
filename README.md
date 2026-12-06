# Shared codebase for Project 1 Isospectral Gradient Flows

## Professor Model A: adapt both best spectral models

Open [Model_A_Flow_Matching.ipynb](Model_A_Flow_Matching.ipynb) to add
intermediate rotation supervision to the **same trained correction network**,
then fine-tune with each model's existing terminal loss. This is the professor's
Model A flow-matching proposal, separate from our previous sign-selection A.

| Variant | Exact starting checkpoint | Existing rollout | Terminal fine-tuning loss |
|---|---:|---|---|
| SR | Validation-best update 7,000 | 45 steps, step size 0.25, one training start | Supervision + reconstruction |
| SRE | Validation-best update 29,000 | 45 steps, step size 0.5, sign-supervised two-start B | Supervision + reconstruction + 0.05 entropy |

Both architectures have **16,225 parameters**. The new
[Model_A_Warmstart_Inputs.zip](Model_A_Warmstart_Inputs.zip) contains the exact
two checkpoints, untouched completed notebooks, static source definitions,
original settings/results, and a SHA256 manifest. The loader verifies the
archive and individual artifacts, then loads the trained tensors with
`weights_only=True`. It does not execute notebook setup or training cells.
The old checkpoint files and saved test results remain the original baselines.

### Training and comparison

For each loss, the notebook evaluates the frozen model and trains two arms from
the same best weights:

1. **Flow matching → original terminal loss.**
2. **Original terminal loss → original terminal loss**, as a continuation control.

The default additional budget is 5,000 updates per stage, or 10,000 per arm,
with Adam at `1e-4`, cosine decay to 5%, gradient clipping at 1, and the original
terminal temperature schedule from 0.5 to 0.1. These are configurable defaults
for the adaptation. Both arms use equal stage budgets, sampler seeds, optimizer
resets, and evaluation settings. This matches optimizer updates, not wall time:
an FM update calls the correction network once instead of unrolling 45 steps.

Following Model A equations (3)–(5), the additional loss compares the target
`Omega = log(Q0.T @ P)` with the model's effective **right** angular velocity:

```text
Q_t = Q0 @ exp(t * Omega)
Omega_hat = 45 * step_size * skew(Q_t.T @ (A @ Q_t @ B + same_network_output))
loss = mean_over_pairs(sum_over_matrix_entries((Omega_hat - Omega)**2))
```

The classical field and learned correction are both included in the supervised
generator. The implementation samples `k` uniformly from `0,...,44`, uses path
time `t=k/45`, and passes the original network time feature `(k+1)/45`. This
discrete sampling preserves the unchanged rollout's time convention. The
target-compatible first-column reflection of the original Haar draw resolves
the two determinant components. Float64 geometry uses real torch
decompositions on the input device, handles exact/near 180-degree rotations,
and checks `exp(Omega)` against the intended rotation. Targets and spectral
features are detached; gradients update the existing network only.

FM uses the planted training permutation on every pair, including symmetric
graphs. The later SR/SRE losses keep their original unique-correspondence and
sign rules. Labels never enter inference. Stage two starts from the **last**
stage-one weights in both arms, resets Adam, and selects its best checkpoint by
the source variant's full two-start WL/Hungarian/anchor4 validation decoder.
SR preserves separate-start inference batches and its original nondeterministic
policy; SRE preserves concatenated starts and strict determinism. Both disable
TF32 and select cuSOLVER on CUDA. The frozen model is re-evaluated on the current backend so hardware
changes are visible in the paired comparison.

### Run from the checkout

Use Python 3.11+ with CUDA-enabled PyTorch and the existing scientific
dependencies: NumPy, SciPy, pandas, NetworkX, pynauty, and IPython. The notebook
loads the new package from `src/`; it does not need the old runtime wheel.

```bash
PYTHONPATH=src python -m isospectral_flow_matching.training \
  --repo-root . --output-root runs/model_a \
  --loss both --fm-updates 5000 --terminal-updates 5000 --learning-rate 0.0001
```

On Runpod or another hosted runtime, choose an output directory on persistent
storage. Supply `--dataset-path /path/to/data.pkl` if the original frozen
dataset is already available; otherwise the loader extracts the exact member
from this branch's `gi_experiments.zip`. Its byte hash is verified before
deserialization. Only training pools and frozen validation cases are passed to
the trainer; the test split is neither evaluated nor used for selection.

Re-run the same command to resume. Per-stage `latest.pt` files preserve the
optimizer and sampling/RNG states, while `best.pt` records validation-selected
weights. Each experiment writes its protocol, input/code hashes, backend and
source provenance, histories, validation-pair CSVs, and comparison JSON.
Changing code or settings creates a distinct experiment identity. The final
stage-two checkpoint uses the original model's state-dictionary keys and can
be loaded into that original architecture. `--stop-after N` bounds a stage for
resume checks without changing its schedule or labeling it completed.

Run the focused implementation checks with:

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_flow_matching_*.py' -v
```

The notebook is intentionally unexecuted: **no new training improvement or
test score is claimed**. Source: *ML-HD-DM-LIST-2026.pdf*, §1.2, equations
(3)–(6). The source proposes the geodesic/velocity objective; warm-starting the
two existing models, determinant handling, discrete time sampling, and the
stage schedule are choices made for this adaptation.

## Completed spectral model and trained weights

[Open the executed test notebook](Spectral_Best_Model_Test_Executed.ipynb) to view
the completed results. [Download the model and results archive](Spectral_Best_Model_Test_Results.zip)
for the actual trained `inputs/best.pt`, the completed training notebook, its
loader, per-pair results, the evaluation protocol, and the file integrity manifest.
The notebook and archive are preserved exactly as exported from the completed run.

This is the spectral single-network model with sign-supervised two-start training
(B), no orbit supervision, and supervision + reconstruction + 0.05 entropy loss.
The validation-selected checkpoint is update **29,000**, from training completed
through 40,000 updates. It has 16,225 parameters and uses 45 Cayley steps of size
0.5. Evaluation uses the original two-start WL/Hungarian decoder with up to four
anchor guesses per start. Loading the weights requires no retraining.

| Frozen test result | Exact graph matches | Accuracy |
| --- | --- | --- |
| All test pairs | 1,292 / 1,302 | 99.23195% |
| Random, SBM, regular, and tree, each | 320 / 320 | 100% |
| Structured | 12 / 22 | 54.54545% |
| Unseen graph size 64, across all families | 256 / 261 | 98.08429% |

The mean accuracy across the 25 nonempty family/size groups is **91.4%**.
These are exact whole-graph matches, including the decoder. The saved test used
an NVIDIA A40. Validation was 273/276 on the original Blackwell GPU and 268/276
in two matching A40 replays; the package records that numerical portability
difference. The evaluation notebook retains its strict validation check and stops
if it reproduces neither the original outcomes nor the documented A40 outcomes.

The checkpoint SHA256 is
`57450553f583b0520e0291be4cba87a57d3089a8ec45e2f7b6625393cd006770`.
Its experiment ID is
`fbfd886f17425bdde2075892f28f92d4219141162bd693c5d24ab6dc713ffeb0`.

### Load or replay the saved spectral model

Reading the saved outputs needs no GPU. Replaying the evaluation requires CUDA
and the scientific dependencies recorded in `results/backend.json` inside the
archive. The original run used Python 3.12.3, PyTorch 2.8.0+cu128, cuSOLVER,
deterministic algorithms, and TF32 disabled; the notebook sets and records its
numerical policy. Hardware or dependency changes can affect the replay.

The exact dataset is already in this branch's `gi_experiments.zip`, at
`gi_experiments/datasets/9624d142d7f6d6f3f1ba5aff/data.pkl`. Its SHA256 is
`2eab78aad9cf3266aa61d4237d2cad5cfce59619f22c0ca23b2f21dbcc62dd4f`.

Start a notebook kernel in the repository root and run this setup cell before
the existing cells of the executed test notebook. It extracts the saved model
and only the required dataset, then uses the notebook's existing path overrides.
The archive retains the original results while a replay writes to the extracted
copy under `runs/`.

```python
import os
from pathlib import Path
from zipfile import ZipFile

repo = Path.cwd().resolve()
run_root = repo / "runs" / "spectral_best_model_20261202"
dataset_member = "gi_experiments/datasets/9624d142d7f6d6f3f1ba5aff/data.pkl"
with ZipFile(repo / "Spectral_Best_Model_Test_Results.zip") as archive:
    archive.extractall(run_root)
with ZipFile(repo / "gi_experiments.zip") as archive:
    archive.extract(dataset_member, repo)
os.environ["ISO_TEST_ROOT"] = str(run_root)
os.environ["ISO_TEST_DATASET"] = str(repo / dataset_member)
```

Run the first two existing code cells to verify the input hashes and load the
frozen model. The remaining cells replay validation and evaluate the frozen test
split. The completed training notebook is retained at
`inputs/SRE_Completed_Training.ipynb` inside the archive as the exact source used
by the loader; it is not necessary to run its training cells.

## Evaluate the baselines using saved weights

The archive contains the reference dataset, both original trained baseline
checkpoints, and their run files and recorded comparisons. The notebook loads
the saved weights, computes validation scores, and shows the recorded test tables.
[Download the experiment archive](gi_experiments.zip).

1. Open the [research template notebook](Learned_Isospectral_Flows_Research_Template.ipynb)
   and get the [runtime library wheel](dist/notebook_runtime-0.3.3-py3-none-any.whl)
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

The wheel installs two import packages. `experiment_runtime` provides device
selection, workspaces, backups, and local or Runpod storage for Python scripts.
`notebook_runtime` adds Colab and Kaggle adapters and provider detection.
The wheel keeps its distribution name so an existing install can upgrade in place.

```bash
python -m pip install --no-index --no-deps dist/notebook_runtime-0.3.3-py3-none-any.whl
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
