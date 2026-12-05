# Shared codebase for Project 1 Isospectral Gradient Flows

## Evaluate the baselines using saved weights

The archive contains the reference dataset, both original trained baseline
checkpoints, Oscar's spectral-seed recovery checkpoint, and the run files and
recorded comparisons. The notebook loads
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

The archive stores the reference dataset, the original learned-flow (update
16,000) and recovery-only (update 13,000) checkpoints, and Oscar's
spectral-seed recovery checkpoint (update 6,000) at these paths. An extracted
reference folder from an earlier archive lacks the last file. Section 10 then
lists that model as unavailable. Set `REFERENCE_INPUT` to the new ZIP to add it.

```text
gi_experiments/
└── datasets/9624d142d7f6d6f3f1ba5aff/
    ├── data.pkl
    ├── learned_flow/35363363223f0cd31fec248f/best.pt
    ├── score_only/19af3c98da663e606c9ad4f7/best.pt
    └── spectral_seed_recovery/eb79a0f8b7ec78e4696f7995/best.pt
```

## Compare a model on noisy and larger graphs

Section 12 evaluates every baseline, and the model selected in Section 11.3,
on noisy copies of the frozen pairs and on larger generated graphs.

- Each noisy copy removes random edges of `B` and adds as many random
  nonedges: one swap, or 2%, 5%, 10%, or 20% of the edges, with three copies
  per level. `A`, `P`, and `T0` stay frozen.
- Larger pairs with 96, 128, and 256 vertices come from the dataset's own
  generators and seeds.
- Every model also runs from 3 and 10 starting matrices per pair and keeps
  the attempt with the fewest mismatched vertex pairs.

A prediction is correct only if it maps `A` exactly onto the clean `B`. The
report also shows edge and vertex agreement and timing for each noise level,
graph size, and family. The per-pair rows are saved with every comparison.

1. Select or load a model in Section 11.3. To compare only the baselines, leave
   `CUSTOM_MODE = "skip"`.
2. In Section 12.1, set `RUN_ROBUSTNESS_VALIDATION = True` and run Section 12.2
   for the validation comparison.
3. Section 12.3 shows the recorded test results of the baselines. For final
   reporting, set `EVALUATE_ROBUSTNESS_TEST = True` in Section 12.4 and type
   `TEST` at the prompt.

To evaluate a custom dataset, select it in Section 7.1. The noisy copies and
larger pairs then come from its frozen pairs and generators.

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

Section 13 can export a ZIP with the reference dataset, saved checkpoints, and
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
