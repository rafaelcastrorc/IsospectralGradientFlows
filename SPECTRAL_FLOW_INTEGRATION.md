# Optimized spectral flows with Ronghan's graph-matching framework

This branch starts at Ronghan's `87e1be1de749a2235b8cda38ea0edb3c4035da2d`,
which already includes main `adcf123244d2dba8d234d7cfa13d7b25eeb64776`.
It adds the two completed spectral single-network models to the same solver,
dataset and evaluation interface. It does not retrain them.

## Which model is which?

| Method | Learned computation | Training | Saved update |
| --- | --- | --- | ---: |
| `learned_flow` | Original reference flow and recovery networks | Expanded data, 20,000 updates | 18,000 |
| `spectral_nn` | Spectral matrix plus learned score correction | Expanded data, 20,000 updates | 16,000 |
| `anchor_nn` | Same scoring architecture, with supplied correct anchors on half the training examples | Expanded data, 20,000 updates | 10,000 |
| `optimized_flow_sr` | One spectral-input network, 45 Cayley flow steps of size 0.25 | Original data, 40,000 updates, supervision + reconstruction | 7,000 |
| `optimized_flow_sre` | One spectral-input network, 45 Cayley flow steps of size 0.50 | Original data, 40,000 updates, supervision + reconstruction + 0.05 entropy; sign-supervised B | 29,000 |

Both optimized networks have 16,225 trainable parameters. Neither uses orbit
supervision. SR trained with one start and evaluates both signs in **separate
forward calls**. SRE trained with both starts and evaluates them in **one
concatenated batch**, sharing one network. Its loss uses target-sign eligibility
only during training. No target permutation or sign label enters inference.

The exact completed checkpoint bytes, original settings, protocols, completion
records and archived validation results are in `checkpoints/optimized40k`.
The manifest records all hashes and training identities. The original records
are historical evidence, not measurements from this integration.

## Decoders and the new anchor option

`optimized_flow_sr` and `optimized_flow_sre` retain the completed decoder:
run both determinant starts, apply the original WL-restricted Hungarian
assignment, then try up to four single-anchor guesses per start. The decoder
reuses the finished flow scores. It accepts the first exact graph certificate.

`optimized_flow_sr_deep32` and `optimized_flow_sre_deep32` first perform that same
decoding. If it fails, they call Ronghan's paired-anchor search through an explicit
scoring callback. For every compatible proposed ordered anchor list:

1. Add paired diagonal markers of strength `0.25 * depth` to normalized graph copies.
2. Recompute the optimized model's original spectral hint from those copies.
3. Rerun both 45-step trajectories with the frozen weights and original initial
   matrix/opposite-column flip, preserving each model's batching policy.
4. Apply the anchor-constrained assignment and verify it on the original graphs.

**Only the hint uses marked graphs.** The learned flow and final certificate use
the unmodified adjacency matrices. The original float64 Torch spectral algorithm,
eigenvalue tolerance and zero hint for unmatched spectra are preserved. Ronghan's
NumPy spectral routine remains unchanged for his own models.

The default **32 attempted states are additional to the legacy decoder** and are
shared across the two starts. The first start gets at most 16; the second gets
the remainder. Incompatible guesses count. An attempt means a `(start, ordered
anchor list)`; repeated ordered lists reuse their paired-flow outputs across
starts. The statistics report legacy guesses, additional states, cache hits,
actual forward calls, flow trajectories and per-trajectory network steps
separately. This is bounded search and has no completeness guarantee.

These are **new inference variants using frozen weights**. The optimized models
were not trained with paired anchor hints, and no improvement is claimed until
they are evaluated. A successful legacy certificate returns immediately.

## Use the shared notebook or CLI

Open `Integrated_Spectral_Flow_OPC_Anchors.ipynb`. Preparation, validation and
transfer evaluation are disabled by default. It calls the shared implementation
and does not contain a second model implementation. Use the 0.3.5 wheel if working
outside the checkout; keep the scripts, checkpoints and input archives alongside it.

For a checkout with the graph dependencies installed:

```bash
python scripts/restore_assets.py
python scripts/prepare_reference_cohort.py
python scripts/run_checks.py
python scripts/check_methods.py

python scripts/compare.py --split validation --dataset data/reference --device cuda --methods optimized_flow_sr optimized_flow_sre optimized_flow_sr_deep32 optimized_flow_sre_deep32 --output runs/optimized_validation.jsonl
```

Add `spectral_nn anchor_nn spectral_nn_deep32 anchor_nn_deep32` to compare
Ronghan's frozen models on those same pairs. The CLI resolves their weights from
`weights/common20k` and optimized weights from `checkpoints/optimized40k`.
`--weights` and `--optimized-weights` can select other explicit manifests.
Missing or checksum-mismatched learned checkpoints fail before evaluation.

After choosing and freezing the configuration on validation:

```bash
python scripts/compare.py --split opc --dataset data/reference --device cuda --methods optimized_flow_sr optimized_flow_sre optimized_flow_sr_deep32 optimized_flow_sre_deep32 --validation-report runs/optimized_validation.json --confirm-test TEST --output runs/optimized_opc.jsonl
```

`molecular`, `synthetic_ood` and `test` are separate split choices. The settings
lock checks methods, weights, implementation, device, timeout, search budget and
validation cohort. It also requires checksummed completed validation pair and
summary files. Merely creating an empty CSV is insufficient.

`scripts/train.py` continues to train Ronghan's declared 20,000-update models.
It does not silently apply that protocol to the optimized models. Their exact
architecture and terminal losses are exposed for future explicitly configured
training; this integration provides checkpoint inference.

## Data and interpretation

| Data source | Training bases | Validation pairs | ID test pairs |
| --- | ---: | ---: | ---: |
| Original, `data/reference` | 6,428 | 276 | 1,302 |
| Expanded, `data/professor` | 6,481 | 292 | 1,318 |

The original cohort is extracted from the checksum-pinned existing archive,
without resampling. Both cohort IDs and each model's training provenance appear
in reports. Comparing the completed networks measures their full trained systems;
their different data and training budgets do not establish an architecture-only
effect. Do not pool the original and expanded result tables.

OPC means Open Polymer Competition. Its 500 positive and 500 negative pairs are
finite polymer-chain topology matches. Molecular data is another separate
500-positive/500-negative cohort. Atom/bond attributes remain metadata. These
benchmarks concern exact graph isomorphism, not polymer-property prediction,
partial matching, noisy matching or infinite periodic chains.

The common solver handles one graph pair at a time with the chosen wall-clock
timeout (default 10 seconds). This is a new evaluation protocol, not a replay of
the old batch-16 GPU measurements. CPU checks establish implementation parity,
not reproduction of historical GPU accuracy. Floating-point differences across
devices, libraries and batch shapes can change discrete outcomes.

The optimized spectral construction and flow run on the selected Torch device.
WL, assignment and search control run on CPU. Ronghan's own spectral preprocessing
uses NumPy on CPU. The integration is not entirely GPU-resident.

Every `ISO` result requires a bijection satisfying `A_raw == B_raw[p, p]`.
Alternative automorphisms count as valid exact matches. Failed heuristic searches
are `UNKNOWN`; only the exact solvers can certify `NONISO`.

## Verification

`integration_checks/optimized_reference_parity.json` records bitwise output
equality against separately extracted original definitions, using both final
checkpoints on three fresh small pairs, for unconditioned and marked-hint inputs.
The portable tests check original definition hashes, checkpoint identities,
state-dict compatibility, batching, orthogonality, determinant signs, decoding
orientation, marker isolation, shared search budgets, caching and worker cleanup.
`integration_checks/reference_identity.json` restores the missing preservation
manifest for the original notebook Sections 2–6 and original experiment archive.
