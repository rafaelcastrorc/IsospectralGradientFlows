# Ronghan additions in the main architecture

This integration starts from `main` at
`adcf123244d2dba8d234d7cfa13d7b25eeb64776` and ports additions from
`ronghan/opc-anchor` at `87e1be1de749a2235b8cda38ea0edb3c4035da2d`.
The existing research notebook and provider/storage library remain authoritative.

## What is retained from main

The original graph construction, reference models, losses, shared trainer,
evaluation, checkpoint identity and resume logic remain in Sections 2–6 of
`Learned_Isospectral_Flows_Research_Template.ipynb`. Their source is preserved
exactly. The original reference archive, saved baseline-loading sections,
single-network experiment sections and export workflow also remain.

The notebook uses the existing `resolve_provider`, runtime device selection and
workspace APIs for local Jupyter, Colab, Kaggle and Runpod. Ronghan's small Windows
path fixes are incorporated into that existing library. Dependency setup adds
the packages required by his graph backends and uses his Nauty platform adapter.

## What is added from Ronghan

- Spectral and anchor-conditioned scoring networks, using main's existing
  `LearnedFlowNetwork` layers and original score loss.
- Paired-anchor search, plus the additional classical matching backends.
- Frozen expanded graph data, separate molecular/OPC transfer pairs, and his
  supplied common20k checkpoints.
- Signed-pair results, bounded per-pair execution and search statistics.
- A new Section 11.6 in the existing notebook and optional command-line entry
  points for the same added methods.

The user's later optimized spectral networks and their checkpoints are excluded.
There are no optimized SR/SRE adapters, new anchor-flow variants, or additional
spectral-flow notebook in this branch.

## One source for the existing definitions

Ronghan's copied `gi_methods/_reference.py` implementation is replaced by a thin
adapter. In the notebook, `bind_reference(globals())` binds the actual functions
and classes already defined in the original sections. New training calls the
notebook's existing `fit` directly. Spectral and anchor models use those same
reference layers and losses.

Command-line processes load only the canonical declaration cells from the same
notebook. They do not execute setup, training or evaluation cells. For a wheel
used outside a checkout, the build script generates a JSON payload from those
same protected source cells; this is a build artifact, not a separately edited
model implementation. No second Python copy of the original models or trainer
is maintained. `GI_REFERENCE_NOTEBOOK` selects an explicit notebook when needed.

The additional result fields use main's exact permutation verification,
`result_row`, `validation_score` and summary calculations. Signed-pair handling
adds the information absent from the original all-positive dataset: a negative
pair has no planted matching, and heuristic failure remains `UNKNOWN`.

## Run from the existing notebook

Keep the research notebook, the original `gi_experiments.zip`, the additional
`gi_integrated_assets.zip` and its SHA-256 file, the scripts and the 0.3.6 wheel
together. From a checkout, restore the additional assets with:

```bash
python scripts/restore_assets.py
```

Run the original notebook setup and definition sections. In Section 11.6,
`INTEGRATED_MODE = "skip"` is the default. Change it to `"load"` to validate the
selected supplied methods, or `"train"` to train the selected Ronghan network
with the existing shared trainer. Input paths and result settings are explicit
in that section. Outputs use the existing provider workspace.

The optional command-line entry points use the same definitions:

```bash
python scripts/train.py --model anchor_nn --device cuda
python scripts/compare.py --split validation --device cuda --methods spectral_nn anchor_nn spectral_nn_deep32 anchor_nn_deep32 --output runs/ronghan_validation.jsonl
```

After choosing settings on validation, the existing explicit held-out workflow
can evaluate `test`, `synthetic_ood`, `molecular` or `opc`. No training or held-out
evaluation is launched by the integration or by the notebook's default setting.

## Data and comparison scope

The original reference archive contains 6,428 training bases, 276 validation
pairs and 1,302 test pairs. Ronghan's expanded cohort contains 6,481 training
bases, 292 validation pairs and 1,318 test pairs. His four common20k models were
trained for 20,000 updates on that expanded cohort. Those checkpoints stay
separate from the original Section 8 baseline checkpoints. Reports from the two
cohorts should not be pooled.

The molecular and OPC cohorts each contain 500 positive and 500 negative pairs.
OPC represents finite, hydrogen-capped polymer chains with 2, 4 or 8 repeats.
Only heavy-atom graph connectivity is used by the matching methods; atom and
bond attributes remain metadata. This is exact topology matching, not chemical
property prediction, partial matching or infinite periodic-chain matching.

The added bounded solver interface evaluates one pair at a time, with a default
10-second limit. Its timing is distinct from the original amortized batched
evaluation. The neural model runs on the selected Torch device; Ronghan's
spectral preprocessing and assignment/search operations use CPU code.

## Verification

`integration_checks/reference_identity.json` records the pinned source commits,
hashes of the original notebook cells and the original archive. The test suite
checks preservation, direct reuse of main's definitions, new method behavior,
signed-pair reporting, the excluded-model scope, and portable wheel execution.
Direct parity tests can be run with `RONGHAN_PARITY_SOURCE` pointing to the pinned
original Ronghan checkout. The independent review and completed check records
are stored alongside the identity record.

These are implementation checks. They do not report new validation or test-set
accuracy, or claim that the additional search improves any trained flow model.
