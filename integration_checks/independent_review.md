# Corrective integration review: approved

Review date: 2026-12-05. Independent reviewer: `ronghan_independent_review`.

I independently reviewed the corrective integration against the separate pinned main and Ronghan source snapshots. **I found no blocking correctness, architecture or scope issue.** This report concerns the main-based integration for `feature/main-opc-anchor`, not the earlier integration that included the later optimized models.

## Main remains the source of truth

Direct comparison with main commit `adcf123244d2dba8d234d7cfa13d7b25eeb64776` confirms:

- All **54 original notebook cells** remain.
- **52 cells are wholly unchanged.** Only setup/dependency cells 2 and 3 differ.
- The original model, loss, training, evaluation, checkpoint and resume definitions are unchanged.
- Three cells add Section 11.6 to the existing notebook.
- The existing provider/storage architecture and original experiment sections remain in place.

The new `_reference.py` is an adapter, not Ronghan's copied implementation. Within the notebook, added models use the actual objects already defined by main. Command-line workers load the same protected declaration cells. The wheel's generated source payload contains **13 cells that match main exactly**; it is not a separately maintained Python model/trainer.

## Only the requested contributions are integrated

The registry contains Ronghan's original **19 methods**. The integration retains his spectral scoring network, anchor-conditioned scoring network, paired-anchor search, comparison backends, expanded data, molecular/OPC data and common20k checkpoints.

I confirmed that the previously added optimized SR/SRE model modules, associated checkpoints, new anchor-flow variants and additional spectral-flow notebook are absent. Both original asset archives are byte-identical to their source snapshots.

## Independent checks passed

I independently ran **16 tests** covering main-reference binding, canonical-source protection, installed-wheel fallback, source parity and integration scope. All passed. The command was:

```bash
PYTHONPATH=/workspace/scratch/4766ab5c5ac3/qa_deps:src:tests \
RONGHAN_PARITY_SOURCE=/workspace/scratch/4766ab5c5ac3/main_ronghan_correction/ronghan \
python3 -m unittest test_main_reference test_ronghan_parity test_integration_scope -v
```

The source-parity tests verify identical seeded outputs, conditioned scores, training losses and gradients, supplied checkpoint behavior, search witnesses/budgets/traces and existing reported quantities against pinned Ronghan commit `87e1be1de749a2235b8cda38ea0edb3c4035da2d`.

I also exercised the **enabled** new notebook section, beyond its default skip path. I supplied two fresh graph pairs through a mocked dataset loader, used the real supplied checkpoints, and ran all eight default selected methods through their actual workers. All **16 results** completed without errors or timeouts. Main's live `fit` and model objects remained bound, and the recorded worker source identity matched main. No held-out dataset was scored.

The active **0.3.6 wheel matches every current Python source file**. I inspected the broader check records: 67 tests passed; the 19-method backend smoke completed without errors/timeouts; portable notebook loading passed; and the two-update trainer smoke plus completed-run resume used the shared trainer successfully.

The reviewer made no implementation edits and performed no Runpod operations or held-out scoring. This report is the only file the reviewer wrote in the integration checkout.

## Packaging cleanup completed

The reviewer identified the newly copied **0.3.4 wheel** as unnecessary. The integrator removed it from the integration checkout, and I independently verified that it is absent. Main's historical **0.3.3 wheel** and the corrected active **0.3.6 wheel** remain. The superseded copied framework is therefore not an additional installation choice in this publication.

## Signoff

**The corrective main-based integration is suitable to publish.** This approval concerns integration correctness and preservation; it makes no claim of new benchmark accuracy or GPU performance.
