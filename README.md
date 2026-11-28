# Shared codebase for Project 1 Isospectral Gradient Flows

## Evaluate the baselines using saved weights

The current archive contains the reference dataset. You also need the two trained
checkpoints from the original experiment folder to evaluate the learned baselines
without retraining. [Download the experiment archive](gi_experiments.zip).

1. From the repository root, extract the `gi_experiments` folder.

   ```sh
   unzip gi_experiments.zip 'gi_experiments/*'
   ```

2. Copy the original learned-flow checkpoint (update 16,000) and recovery-only
   checkpoint (update 13,000) into the extracted folder at the paths shown below.
   The `best.pt` files bundled in the current ZIP are from other runs at update 0.

   ```text
   gi_experiments/
   └── datasets/9624d142d7f6d6f3f1ba5aff/
       ├── data.pkl
       ├── learned_flow/35363363223f0cd31fec248f/best.pt
       └── score_only/19af3c98da663e606c9ad4f7/best.pt
   ```

3. Open the [research template notebook](Learned_Isospectral_Flows_Research_Template.ipynb)
   and configure `REFERENCE_ROOT` in Section 7.1.

   - **Local Jupyter**. With the repository root as the working directory, set
     `REFERENCE_ROOT = Path("gi_experiments")`.
   - **Google Colab**. Put the `gi_experiments` folder in the root of **My Drive**
     and keep `REFERENCE_ROOT = BASE_ROOT`.

4. Keep `DATA_SOURCE = "reference"` and run Sections 1–9 in order. Section 8
   loads and verifies the saved weights. Use the validation split to choose your
   model, checkpoint, and evaluation settings.
5. Once those choices are final, set `RUN_HELD_OUT_TEST = True` in Section 7.1,
   rerun the settings cell, and run Section 10 to evaluate the baselines on the
   holdout. If you run Section 11, leave `CUSTOM_MODE = "skip"` to skip custom training.

The notebook defaults to `RUN_HELD_OUT_TEST = False`. The ZIP still contains
the test split for reproducibility. Inspecting test cases or scores during
development can bias the final evaluation.
