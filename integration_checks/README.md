# Integration verification

These records verify the main-based integration of Ronghan's original methods.
They do not contain a new benchmark or held-out evaluation.

- `reference_identity.json`: pinned source commits, unchanged canonical cells, and original archives.
- `unit_checks.log`: 67 tests passed.
- `ronghan_source_parity.json` and `.log`: exact output, gradient, checkpoint and search parity against the original Ronghan source.
- `backend_sanity.json`: all 19 methods on four fresh pairs, with no errors or timeouts.
- `portable_notebook.log`: installed-wheel notebook execution and worker fallback.
- `trainer_smoke.log` and `trainer_resume.log`: two updates through main's trainer, then resume of that completed smoke run.
- `independent_review.md`: independent architecture, scope and execution review, including the enabled notebook path.

The obsolete 0.3.4 wheel from Ronghan's branch is omitted. Main's existing 0.3.3 artifact is retained and the corrected active package is 0.3.6.
