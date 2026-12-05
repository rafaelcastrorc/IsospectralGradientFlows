"""Exercise main's ordinary comparison cells on temporary, untrained fixtures.

This is a workflow check, not an accuracy benchmark. All checkpoints and graph
pairs are created locally; neither training nor the research dataset is used.
"""
import ast
import hashlib
import json
import linecache
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Learned_Isospectral_Flows_Research_Template.ipynb"


def _execute_cell(notebook, index, namespace, *, declarations_only=False):
    source = "".join(notebook["cells"][index]["source"])
    filename = f"{NOTEBOOK}::workflow-cell-{index}"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    tree = ast.parse(source, filename)
    if declarations_only:
        tree.body = [node for node in tree.body
                     if isinstance(node, (ast.FunctionDef, ast.ClassDef,
                                          ast.Import, ast.ImportFrom))]
    exec(compile(tree, filename, "exec"), namespace)


def _exercise_workflow():
    import networkx as nx
    import numpy as np
    import pandas as pd
    import torch
    from experiment_runtime import LocalProvider
    from gi_methods import _reference as ref

    torch.set_num_threads(1)
    check = unittest.TestCase()
    notebook_bytes = NOTEBOOK.read_bytes()
    notebook = json.loads(notebook_bytes)
    module = types.ModuleType("_baseline_workflow_notebook")
    module.__file__ = str(NOTEBOOK)
    sys.modules[module.__name__] = module
    scope = module.__dict__
    scope.update(ref._safe_imports())
    for index in ref.CANONICAL_CELLS:
        _execute_cell(notebook, index, scope)
    # Bind the actual executed main objects before importing the new models.
    ref.bind_reference(scope, NOTEBOOK)
    from gi_methods.baselines import DEFAULT_METHODS, PLAIN_NETWORKS
    from gi_methods.evaluation import IsolatedSolver
    from gi_methods.solvers import Result, make_model

    _execute_cell(notebook, 30, scope, declarations_only=True)
    _execute_cell(notebook, 32, scope, declarations_only=True)
    scope.update(DEVICE=torch.device("cpu"), REFERENCE_SEED=0, TRAIN_SEED=0,
                 QUICK_CHECK=False, LIBRARY_WHEEL=None)

    with tempfile.TemporaryDirectory(prefix="baseline-workflow-") as folder:
        folder = Path(folder)
        workspace = LocalProvider(root=folder).prepare().open_workspace("workflow_fixture")
        scope.update(workspace=workspace, REFERENCE_ROOT=workspace.reference_root,
                     WORK_ROOT=workspace.output_root)
        weights = folder / "fixture-weights"
        weights.mkdir()
        scope["RONGHAN_BASELINE_INPUT"] = weights
        manifest = dict(seed=0, updates=0, selection="untrained workflow fixture", models={})
        parameter_counts = {}
        for name in sorted(PLAIN_NETWORKS):
            model, _ = make_model(name, seed=0)
            checkpoint = weights / f"{name}.pt"
            torch.save(dict(model=model.state_dict(), step=0, score=0.,
                            experiment_id="fixture-" + name), checkpoint)
            manifest["models"][name] = dict(file=checkpoint.name, best_step=0,
                sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            parameter_counts["ronghan_" + name] = sum(p.numel() for p in model.parameters())
        (weights / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        scope["REFERENCE_CHECKPOINTS"] = {
            name: dict(path=weights / f"{name}.pt", id="fixture-" + name, step=0)
            for name in ("learned_flow", "score_only")}

        rng = np.random.default_rng(4107)

        def cases(split, graphs):
            return [scope["make_case"](
                scope["_graph_record"](scope["validate_adjacency"](graph),
                    "workflow_fixture", f"{split}-{index}", split), rng,
                case_id=f"fixture-{split}-{index}") for index, graph in enumerate(graphs)]

        validation_cases = cases("validation", [nx.path_graph(4), nx.cycle_graph(5)])
        final_cases = cases("test", [nx.star_graph(3), nx.path_graph(5)])
        data = dict(pools={"train": {}}, validation_cases=validation_cases,
                    test_cases=final_cases, dataset_id="temporary-workflow-fixture")
        data["fingerprint"] = scope["_data_fingerprint"]({}, validation_cases + final_cases)
        dataset_path = folder / "fixture-data.pkl"
        with dataset_path.open("wb") as handle:
            pickle.dump(data, handle)
        scope.update(validation_cases=validation_cases, dataset_path=dataset_path,
                     dataset_id=data["dataset_id"], train_pools={},
                     evaluation_settings=dict(recovery_method="hungarian", batch_size=2,
                         sinkhorn_temperature=.1, sinkhorn_iterations=10))

        # Every solver still runs on n=4. Inject an error and a timeout on n=5
        # to prove the ordinary summaries retain failed attempts in denominators.
        original_solve = IsolatedSolver.solve

        def solve_with_fixture_failures(self, a, b, t0=None):
            if len(a) == 5 and self.method == "grampa":
                raise RuntimeError("deliberate workflow fixture failure")
            if len(a) == 5 and self.method == "faq_j":
                return Result(None, "TIMEOUT", .01, {"fixture": True})
            return original_solve(self, a, b, t0)

        with patch.object(IsolatedSolver, "solve", solve_with_fixture_failures):
            # Run the same complete loading, recovery, reporting and evaluation
            # cells that a user reaches in Sections 8, 9 and 10.
            for index in (34, 36, 37):
                _execute_cell(notebook, index, scope)
            scope["display"] = lambda *args, **kwargs: None
            _execute_cell(notebook, 39, scope)

            expected_baselines = {"learned_flow", "score_only", "fixed_brockett",
                                  "fixed_nonnegative", "spectral", "nauty"}
            expected_baselines.update("ronghan_" + method for method in DEFAULT_METHODS)
            check.assertEqual(len(expected_baselines), 22)
            for name, model in scope["baseline_models"].items():
                parameter_counts[name] = sum(p.numel() for p in model.parameters())
                check.assertFalse(model.training)
                check.assertFalse(any(p.requires_grad for p in model.parameters()))
            for method in DEFAULT_METHODS:
                name = "ronghan_" + method
                parameter_counts.setdefault(name, parameter_counts.get(name.removesuffix("_deep32"), 0))
            parameter_counts.update(spectral=0, nauty=0)

            def verify_report(rows, tables, output_folder, expected_cases, methods):
                check.assertEqual(set(rows["method"]), methods)
                check.assertEqual(len(rows), len(expected_cases) * len(methods))
                check.assertFalse(rows.duplicated(["method", "seed", "case_id"]).any())
                case_ids = {case["case_id"] for case in expected_cases}
                for method, group in rows.groupby("method"):
                    check.assertEqual(set(group["case_id"]), case_ids)
                    check.assertEqual(set(group["parameters"]), {parameter_counts[method]})
                check.assertEqual(set(tables["overall"]["pairs"]), {len(expected_cases)})
                errors = rows.loc[rows["status"].eq("ERROR")]
                timeouts = rows.loc[rows["status"].eq("TIMEOUT")]
                check.assertEqual(list(errors["method"]), ["ronghan_grampa"])
                check.assertEqual(list(timeouts["method"]), ["ronghan_faq_j"])
                check.assertFalse(bool(errors.iloc[0]["correct"]))
                check.assertFalse(bool(timeouts.iloc[0]["correct"]))
                execution = tables["execution"].set_index("method")
                check.assertEqual(execution.loc["ronghan_grampa", "errors"], 1)
                check.assertEqual(execution.loc["ronghan_faq_j", "timeouts"], 1)
                saved = pd.read_csv(output_folder / "pair_results.csv")
                check.assertEqual(len(saved), len(rows))
                check.assertEqual(set(saved["method"]), methods)
                check.assertTrue((output_folder / "execution.csv").is_file())

            validation_context, identity, baseline_rows = scope["baseline_comparison"]
            check.assertEqual(validation_context["baselines"], identity)
            verify_report(baseline_rows, scope["comparison_tables"](baseline_rows),
                          scope["BASELINE_COMPARISON_DIR"], validation_cases, expected_baselines)

            legacy_folder = folder / "legacy-fixture-report"
            legacy_folder.mkdir()
            baseline_rows.drop(columns=["timing", "recovery"]).to_csv(
                legacy_folder / "pair_results.csv", index=False)
            (legacy_folder / "comparison.json").write_text(json.dumps(dict(
                evaluation=dict(split="validation"), methods=identity)), encoding="utf-8")

            def inference_forbidden(*args, **kwargs):
                raise AssertionError("Loading a saved report must not run inference or load data.")

            with patch.dict(scope, dict(evaluate_baselines=inference_forbidden,
                    evaluate_model_with_recovery=inference_forbidden,
                    _read_saved_dataset=inference_forbidden)):
                legacy_tables, legacy_split = scope["load_comparison"](legacy_folder)
            check.assertEqual(legacy_split, "validation")
            check.assertEqual(set(legacy_tables["overall"]["method"]), expected_baselines)
            check.assertEqual(set(legacy_tables["execution"]["timing"]), {"not recorded"})
            check.assertEqual(set(legacy_tables["execution"]["recovery"]), {"not recorded"})

            # Section 11 loads a temporary untrained custom checkpoint through
            # the real load-mode path; no optimizer or training loop is invoked.
            _execute_cell(notebook, 42, scope)
            _execute_cell(notebook, 44, scope)
            custom = scope["make_custom_model"](19, steps=2, step_size=.125)
            custom_path = folder / "custom-fixture.pt"
            torch.save(dict(model=custom.state_dict(), step=0, score=0.,
                            experiment_id="custom-fixture"), custom_path)
            scope.update(CUSTOM_MODE="load", CUSTOM_NAME="workflow_fixture_model", CUSTOM_SEED=19,
                         CUSTOM_FLOW_STEPS=2, CUSTOM_CAYLEY_STEP_SIZE=.125,
                         CUSTOM_BEST_CHECKPOINT=custom_path,
                         show_loss_curve=lambda *args, **kwargs: None)
            parameter_counts[scope["CUSTOM_NAME"]] = sum(p.numel() for p in custom.parameters())
            _execute_cell(notebook, 47, scope)
            all_methods = expected_baselines | {scope["CUSTOM_NAME"]}
            verify_report(scope["results"], scope["tables"], scope["COMPARISON_DIR"],
                          validation_cases, all_methods)
            comparison = json.loads((scope["COMPARISON_DIR"] / "comparison.json").read_text())
            check.assertEqual(comparison["methods"]["baselines"], identity)

            _execute_cell(notebook, 49, scope)
            metadata = scope["custom_checkpoint"]
            with patch("builtins.input", return_value="TEST") as consent:
                final_rows, final_tables, final_folder = scope["evaluate_custom_test"](
                    metadata, scope["custom_validation_context"])
            consent.assert_called_once()
            verify_report(final_rows, final_tables, final_folder, final_cases, all_methods)
            check.assertEqual(json.loads((final_folder / "comparison.json").read_text())
                              ["evaluation"]["split"], "test")

            # Existing rows cannot be reused after baseline configuration or
            # model changes, nor after validation inputs/settings change.
            def compare_cached(rows=baseline_rows):
                return scope["compare_custom_model"](custom, metadata, validation_cases,
                                                       validation_context, identity, rows)

            with check.assertRaisesRegex(ValueError, "coverage"):
                compare_cached(baseline_rows.iloc[:-1])
            old_budget = scope["RONGHAN_MAX_STATES"]
            scope["RONGHAN_MAX_STATES"] = old_budget + 1
            with check.assertRaisesRegex(RuntimeError, "Baseline settings changed"):
                compare_cached()
            scope["RONGHAN_MAX_STATES"] = old_budget
            parameter = next(scope["baseline_models"]["learned_flow"].parameters())
            saved_parameter = parameter.detach().clone()
            with torch.no_grad():
                parameter.add_(.125)
            with check.assertRaisesRegex(RuntimeError, "Frozen baseline models changed"):
                compare_cached()
            with torch.no_grad():
                parameter.copy_(saved_parameter)
            checkpoint = weights / "spectral_nn.pt"
            checkpoint_bytes = checkpoint.read_bytes()
            checkpoint.write_bytes(checkpoint_bytes + b"fixture-change")
            with check.assertRaisesRegex(RuntimeError, "checkpoint changed"):
                compare_cached()
            checkpoint.write_bytes(checkpoint_bytes)
            frozen_context = scope["custom_validation_context"]
            saved_t0 = validation_cases[0]["T0"].copy()
            validation_cases[0]["T0"] *= -1
            with patch("builtins.input", side_effect=AssertionError("must reject before confirmation")):
                with check.assertRaisesRegex(RuntimeError, "Validation setup changed"):
                    scope["evaluate_custom_test"](metadata, frozen_context)
            validation_cases[0]["T0"] = saved_t0
            scope["evaluation_settings"]["recovery_method"] = "sinkhorn"
            with check.assertRaisesRegex(RuntimeError, "Validation setup changed"):
                scope["evaluate_custom_test"](metadata, frozen_context)
            scope["evaluation_settings"]["recovery_method"] = "hungarian"
            check.assertEqual(scope["frozen_baseline_identity"](), identity)

        check.assertEqual(NOTEBOOK.read_bytes(), notebook_bytes,
                          "Notebook changed during the workflow check; rerun against one source version.")
        return dict(baselines=22, custom_models=1, validation_pairs=2, final_fixture_pairs=2,
                    validation_rows=46, final_rows=46, errors_preserved=True,
                    timeouts_preserved=True, cache_changes_rejected=6)


class NotebookBaselineWorkflow(unittest.TestCase):
    def test_existing_sections_include_all_baselines_and_reject_stale_comparisons(self):
        # Canonical reference binding is process-local; never share it with
        # tests that imported the reference loader through a different namespace.
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), env.get("PYTHONPATH", "")))
        env["GI_REFERENCE_NOTEBOOK"] = str(NOTEBOOK)
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[name] = "1"
        completed = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--exercise"],
                                   cwd=ROOT, env=env, text=True, capture_output=True, timeout=240)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("BASELINE_WORKFLOW_OK", completed.stdout)


if __name__ == "__main__":
    if sys.argv[1:] == ["--exercise"]:
        print("BASELINE_WORKFLOW_OK", json.dumps(_exercise_workflow(), sort_keys=True))
    else:
        unittest.main()
