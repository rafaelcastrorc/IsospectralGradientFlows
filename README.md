# Shared codebase for Project 1 Isospectral Gradient Flows

## Evaluate the baselines using saved weights

The archive contains the reference dataset, both original trained baseline
checkpoints, and their run files and recorded comparisons. The notebook loads
the saved weights, computes validation scores, and shows the recorded test tables.
[Download the experiment archive](gi_experiments.zip).

1. Open the [research template notebook](Learned_Isospectral_Flows_Research_Template.ipynb).
2. Make the reference data available to the notebook.

   - **Kaggle.** Upload `gi_experiments.zip` as a Kaggle dataset and attach it
     with **Add Input**. An attached dataset with the extracted folder also
     works. Section 7.1 finds the input and saves experiment outputs under
     `/kaggle/working/research_template`. If you attach several copies, set
     `REFERENCE_INPUT` to the ZIP or extracted folder you want to use. Enable
     **Internet** in **Session options** if Section 1 needs to install missing
     packages. [Kaggle notebook documentation](https://www.kaggle.com/docs/notebooks)
   - **Google Colab.** Put the extracted `gi_experiments` folder in the root
     of **My Drive**, or set `REFERENCE_INPUT` to the ZIP path on Drive.
   - **Local Jupyter.** From the repository root, set
     `REFERENCE_INPUT = Path("gi_experiments.zip")` in the first cell of
     Section 7.1. If you already extracted the archive, use
     `Path("gi_experiments")`.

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
   the number of Cayley updates per forward pass. The default grid uses
   30 steps for comparison and tests longer flows at 45 and 60 steps. Edit
   `SWEEP_CAYLEY_STEP_SIZES` for the size of each Cayley update and select
   objectives with `SWEEP_LOSS_NAMES`. The default grid tests four loss
   combinations, including both original learned baseline objectives.
   `FLOW_LOSS_WEIGHTS` also lists the single-loss controls. The `updates`
   setting in `SWEEP_TRAINING_OVERRIDES` counts optimizer updates per trial.
2. Run Section 11.3. The sweep ranks trials by validation macro accuracy with
   Hungarian recovery and saves a CSV with the scores, settings, and checkpoint
   paths. The notebook loads the top checkpoint and compares it with the
   baselines on the same validation pairs.
3. For final reporting, set `EVALUATE_CUSTOM_TEST = True` in Section 11.4 after
   choosing the checkpoint and evaluation settings. Run the cell and type
   `TEST` at the prompt to confirm. The ZIP contains the test split for
   reproducibility.

## Resume training between Kaggle and Colab

1. Wait for the source run to write `latest.pt`, then stop that training
   session. For a single run, transfer `latest.pt`. For a sweep, transfer the
   `sweep` directory with its trial folders. The trainer saves a checkpoint at
   each configured checkpoint interval and at the end of training. The
   `best.pt` file is the selected model for evaluation.
2. Put the transfer files on Drive for Colab, or upload them as a Kaggle dataset
   and attach it with **Add Input**. In Section 11.2, set `CUSTOM_RESUME_INPUT`
   to the full path to `latest.pt` for `CUSTOM_MODE = "train"`, or to the
   directory of trial folders for `CUSTOM_MODE = "sweep"`.
3. Use the same data, seed, model, loss, and training settings, including the
   total update budget. Run Section 11.3. The trainer prints the saved update,
   restores optimizer and sampling state, and saves subsequent checkpoints in
   the destination's writable experiment folder. A sweep reuses matching trials
   and starts trials that have no matching checkpoint.

For a run with `DATA_SOURCE = "custom"`, also transfer the exact `data.pkl`
from `research_template/custom_datasets` and set `CUSTOM_DATA_INPUT` to that
file in Section 7.1. The reference dataset comes from the existing archive.

Hardware and library versions are recorded with the run. Changing runtimes can
affect floating-point results. To transfer a custom `latest.pt` created before
portable resume was added, first open it with the updated notebook on the
original runtime with the same training settings. Transfer the new
`latest.pt` it writes. The frozen baselines continue to use their original
`best.pt` files in Section 8.
