"""Behavioral contracts that matter when a notebook moves between hosts."""
from contextlib import AbstractContextManager, ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import types
from typing import BinaryIO, Mapping
import unittest
from unittest.mock import MagicMock, patch
from zipfile import ZipFile, ZipInfo

from experiment_runtime import (
    ComputeProvider, LocalProvider, RunpodProvider, StorageProvider, Workspace, configure_torch,
)
from experiment_runtime.archives import pending_restore, restore_archive
from experiment_runtime.dependencies import ensure_dependencies
from notebook_runtime import ColabProvider, KaggleProvider, resolve_provider


def interrupt_zip_member(suffix: str) -> AbstractContextManager[object]:
    """Patch ZipFile.open to fail on every member whose name ends with `suffix`."""
    original_open = ZipFile.open

    def interrupted_open(
        archive: ZipFile, member: str | ZipInfo, *args: str | bytes, **options: object
    ) -> BinaryIO:
        if getattr(member, 'filename', '').endswith(suffix):
            raise OSError('simulated interruption')
        return original_open(archive, member, *args, **options)

    return patch.object(ZipFile, 'open', interrupted_open)


class RuntimeContracts(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.required = Path('datasets/frozen/data.pkl')

    def archive(
        self, root: Path | None = None, name: str = 'experiment.zip',
        extra: Mapping[str, bytes] | None = None,
    ) -> Path:
        root = root or self.root
        root.mkdir(parents=True, exist_ok=True)
        path = root / name
        with ZipFile(path, 'w') as out:
            out.writestr('experiment/' + self.required.as_posix(), b'frozen-data')
            out.writestr('experiment/datasets/frozen/best.pt', b'frozen-weights')
            for member, value in (extra or {}).items():
                out.writestr('experiment/' + member, value)
        return path

    def open(
        self, provider: ComputeProvider, *, reference: Path | None = None,
        archive_dirs: tuple[str, ...] = (),
    ) -> Workspace:
        provider.prepare()
        return provider.open_workspace(
            'experiment', output_name='research_template', reference=reference,
            required_reference=self.required, protected_reference_dirs=('datasets',),
            archive_dirs=archive_dirs,
        )

    def test_both_contracts_are_abstract(self) -> None:
        with self.assertRaises(TypeError):
            ComputeProvider(None)
        with self.assertRaises(TypeError):
            StorageProvider(self.root)

    def test_resolution_has_no_mount_or_write_side_effects(self) -> None:
        target = self.root / 'not-created'
        with patch('notebook_runtime.storage.importlib.import_module') as imports:
            provider = resolve_provider('colab', mount_path=target)
            imports.assert_not_called()
        self.assertFalse(target.exists())
        self.assertEqual(provider.name, 'colab')

    def test_import_does_not_load_optional_libraries(self) -> None:
        code = '''
import notebook_runtime
import sys
assert "torch" not in sys.modules
assert "google.colab.drive" not in sys.modules
'''
        subprocess.run([sys.executable, '-c', code], check=True)

    def test_plain_python_entry_point_uses_shared_workspace_without_notebook_adapters(self) -> None:
        script = """
import sys
from experiment_runtime import LocalProvider

workspace = LocalProvider(root=sys.argv[1]).prepare().open_workspace("training")
assert "notebook_runtime" not in sys.modules
assert "IPython" not in sys.modules
assert "torch" not in sys.modules
(workspace.output_dir("checkpoints") / "saved.txt").write_text("checkpoint")
"""
        entry_point = self.root / 'train.py'
        entry_point.write_text(script)
        subprocess.run([sys.executable, str(entry_point), str(self.root)], check=True)
        saved = self.root / 'training/experiments/checkpoints/saved.txt'
        self.assertEqual(saved.read_text(), 'checkpoint')

    def test_earlier_import_paths_use_the_shared_implementation(self) -> None:
        from notebook_runtime import LocalProvider as OldLocalProvider
        from notebook_runtime import RunpodProvider as OldRunpodProvider
        from notebook_runtime.archives import restore_archive as old_restore_archive

        self.assertIs(OldLocalProvider, LocalProvider)
        self.assertIs(OldRunpodProvider, RunpodProvider)
        self.assertIs(old_restore_archive, restore_archive)

    def test_explicit_provider_overrides_runtime_evidence(self) -> None:
        with patch.dict(os.environ, {'RUNPOD_POD_ID': 'pod'}, clear=True):
            self.assertEqual(resolve_provider('local', root=self.root).name, 'local')

    def test_host_signals_and_priority(self) -> None:
        for env, expected in [({'RUNPOD_POD_ID': 'pod', 'COLAB_RELEASE_TAG': 'tag'}, 'runpod'),
                              ({'KAGGLE_KERNEL_RUN_TYPE': 'Interactive'}, 'kaggle'),
                              ({'COLAB_RELEASE_TAG': 'tag'}, 'colab'), ({}, 'local')]:
            with self.subTest(expected=expected), patch.dict(os.environ, env, clear=True), \
                    patch('pathlib.Path.is_dir', return_value=False), \
                    patch('pathlib.Path.is_file', return_value=False):
                self.assertEqual(resolve_provider().name, expected)

    def test_custom_provider_instance_is_preserved(self) -> None:
        provider = LocalProvider(root=self.root)
        self.assertIs(resolve_provider(provider), provider)
        with self.assertRaises(ValueError):
            resolve_provider(provider, root=self.root)

    def test_open_requires_explicit_preparation(self) -> None:
        with self.assertRaisesRegex(RuntimeError, 'prepare'):
            LocalProvider(root=self.root).open_workspace('experiment')

    def test_local_archive_restore_and_existing_output_preservation(self) -> None:
        self.archive(extra={'research_template/runs/latest.pt': b'old'})
        provider = LocalProvider(root=self.root)
        workspace = self.open(provider)
        latest = workspace.output_dir('runs') / 'latest.pt'
        latest.write_bytes(b'new')
        repeated = self.open(provider, reference=self.root / 'experiment.zip')
        self.assertEqual(latest.read_bytes(), b'new')
        self.assertEqual(repeated.restoration.restored, 0)

    def test_default_open_resumes_an_interrupted_restore_after_data_exists(self) -> None:
        self.archive(extra={'research_template/runs/latest.pt': b'checkpoint'})
        with interrupt_zip_member('/best.pt'):
            with self.assertRaisesRegex(OSError, 'simulated interruption'):
                self.open(LocalProvider(root=self.root))
        self.assertTrue((self.root / 'experiment' / self.required).is_file())

        resumed = self.open(LocalProvider(root=self.root))
        self.assertEqual(resumed.restoration.existing, 1)
        self.assertEqual(resumed.restoration.restored, 2)
        weights = resumed.reference_root / 'datasets/frozen/best.pt'
        self.assertEqual(weights.read_bytes(), b'frozen-weights')
        self.assertEqual((resumed.output_dir('runs') / 'latest.pt').read_bytes(), b'checkpoint')
        self.assertIsNone(self.open(LocalProvider(root=self.root)).restoration)

    def test_missing_interrupted_backup_requires_the_source(self) -> None:
        source = self.archive(name='transferred.zip')
        provider = LocalProvider(root=self.root)
        with interrupt_zip_member('/best.pt'):
            with self.assertRaisesRegex(OSError, 'simulated interruption'):
                self.open(provider, reference=source)
        moved = source.rename(self.root / 'moved.zip')
        with self.assertRaisesRegex(FileNotFoundError, 'interrupted restore needs'):
            self.open(provider)
        self.assertEqual(self.open(provider, reference=moved).restoration.restored, 1)
        self.assertIsNone(self.open(provider).restoration)

    def test_open_without_a_required_reference_restores_a_discovered_archive(self) -> None:
        self.archive()
        provider = LocalProvider(root=self.root).prepare()
        workspace = provider.open_workspace('experiment')
        weights = workspace.reference_root / 'datasets/frozen/best.pt'
        self.assertEqual(weights.read_bytes(), b'frozen-weights')

    def test_custom_dataset_discovers_extracted_baselines_under_any_kaggle_input_name(self) -> None:
        inputs = self.root / 'inputs'
        extracted = inputs / 'attachment'
        dataset = extracted / self.required
        dataset.parent.mkdir(parents=True)
        dataset.write_bytes(b'frozen-data')
        provider = KaggleProvider(input_root=inputs, output_root=self.root / 'output').prepare()
        workspace = provider.open_workspace('experiment', optional_reference=self.required)
        self.assertEqual(workspace.reference_root, extracted)

    def test_local_project_directory_keeps_existing_checkpoint_locations(self) -> None:
        self.archive(extra={'research_template/runs/latest.pt': b'old'})
        latest = self.root / 'runs/research_template/runs/latest.pt'
        latest.parent.mkdir(parents=True)
        latest.write_bytes(b'current checkpoint')
        workspace = self.open(LocalProvider(root=self.root, project_directory='runs'))
        self.assertEqual(workspace.output_dir('runs') / 'latest.pt', latest)
        self.assertEqual(latest.read_bytes(), b'current checkpoint')

    def test_named_archive_restores_beside_the_project_archive(self) -> None:
        self.archive()
        extra = Path('transfer_pairs/polymer/pairs.pkl')
        with ZipFile(self.root / 'experiment_transfer.zip', 'w') as out:
            out.writestr('experiment/' + extra.as_posix(), b'pairs')
        provider = LocalProvider(root=self.root).prepare()
        first = self.open(provider)
        second = provider.open_workspace('experiment', archive_name='experiment_transfer',
                                         required_reference=extra, archive_dirs=('transfer_pairs',))
        self.assertEqual(second.reference_root, first.reference_root)
        self.assertEqual((second.reference_root / extra).read_bytes(), b'pairs')
        self.assertEqual((first.reference_root / self.required).read_bytes(), b'frozen-data')
        with self.assertRaisesRegex(FileNotFoundError, 'missing_transfer.zip'):
            provider.open_workspace('experiment', archive_name='missing_transfer',
                                    required_reference='transfer_pairs/missing/pairs.pkl')

    def test_interrupted_restore_of_one_archive_resumes_without_blocking_the_other(self) -> None:
        self.archive()
        with ZipFile(self.root / 'experiment_transfer.zip', 'w') as out:
            for name in ('first', 'second'):
                out.writestr(f'experiment/transfer_pairs/{name}/pairs.pkl', name.encode())
        provider = LocalProvider(root=self.root).prepare()
        self.open(provider)

        def open_transfer(name: str) -> Workspace:
            return provider.open_workspace(
                'experiment', archive_name='experiment_transfer', archive_dirs=('transfer_pairs',),
                required_reference=f'transfer_pairs/{name}/pairs.pkl')

        with interrupt_zip_member('second/pairs.pkl'):
            with self.assertRaisesRegex(OSError, 'simulated interruption'):
                open_transfer('first')
        transfer = self.root / 'experiment' / 'transfer_pairs'
        self.assertTrue((transfer / 'first/pairs.pkl').is_file())
        self.assertFalse((transfer / 'second/pairs.pkl').exists())

        # The project archive's workspace opens as before; the transfer restore resumes
        # on its next use instead of being accepted with one pair set missing.
        self.assertIsNone(self.open(provider).restoration)
        resumed = open_transfer('first')
        self.assertEqual(resumed.restoration.restored, 1)
        self.assertEqual((transfer / 'second/pairs.pkl').read_bytes(), b'second')
        self.assertIsNone(pending_restore(self.root / 'experiment', 'experiment_transfer'))

    def test_marker_from_an_earlier_runtime_resumes_the_project_archive(self) -> None:
        source = self.archive()
        project = self.root / 'experiment'
        (project / self.required).parent.mkdir(parents=True)
        (project / self.required).write_bytes(b'frozen-data')
        (project / '.notebook_restore_pending').write_bytes(bytes(source))
        resumed = self.open(LocalProvider(root=self.root))
        self.assertEqual(resumed.restoration.restored, 1)
        self.assertEqual((project / 'datasets/frozen/best.pt').read_bytes(), b'frozen-weights')
        self.assertFalse((project / '.notebook_restore_pending').exists())

    def test_custom_project_without_reference_input_can_start(self) -> None:
        workspace = LocalProvider(root=self.root).prepare().open_workspace('experiment')
        self.assertTrue(workspace.output_root.is_dir())

    def test_colab_mounts_only_on_prepare_and_restores_runtime_upload(self) -> None:
        uploads, mount = self.root / 'uploads', self.root / 'drive'
        self.archive(uploads)
        calls = []
        def mount_drive(path: str) -> None:
            calls.append(path)
            (Path(path) / 'MyDrive').mkdir(parents=True)
        drive = types.SimpleNamespace(mount=mount_drive)
        provider = ColabProvider(mount_path=mount, upload_root=uploads)
        with patch('notebook_runtime.storage.importlib.import_module', return_value=drive):
            workspace = self.open(provider)
        self.assertEqual(calls, [str(mount)])
        self.assertEqual(workspace.output_root, mount / 'MyDrive/experiment/research_template')
        self.assertEqual(workspace.storage.kind, 'google_drive')

    def test_kaggle_reads_inputs_and_preserves_existing_output_layout(self) -> None:
        inputs, outputs = self.root / 'inputs', self.root / 'working'
        archive = self.archive(inputs / 'attached')
        before = hashlib.sha256(archive.read_bytes()).hexdigest()
        workspace = self.open(KaggleProvider(input_root=inputs, output_root=outputs))
        self.assertEqual(workspace.output_root, outputs / 'research_template')
        self.assertEqual(workspace.storage.kind, 'notebook_output')
        self.assertIn('fresh session', workspace.storage.retention)
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), before)
        self.assertEqual(list(inputs.rglob('*')), [inputs / 'attached', archive])

    def test_kaggle_writable_root_cannot_be_in_inputs(self) -> None:
        with self.assertRaises(ValueError):
            KaggleProvider(input_root=self.root, output_root=self.root / 'bad')

    def test_runpod_requires_volume_identity_and_real_mount(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, 'network volume'):
                RunpodProvider(volume_path=self.root).prepare()
        mount = {'mount': str(self.root), 'filesystem': 'overlay'}
        with patch.dict(os.environ, {'RUNPOD_VOLUME_ID': 'volume'}, clear=True), \
                patch('experiment_runtime.storage.mounted_filesystem', return_value=mount):
            with self.assertRaisesRegex(RuntimeError, 'verified mounted'):
                RunpodProvider(volume_path=self.root).prepare()

    def test_runpod_success_checks_write_read_and_persists_volume_identity(self) -> None:
        mount = {'mount': str(self.root), 'filesystem': 'nfs4'}
        with patch.dict(os.environ, {'RUNPOD_VOLUME_ID': 'volume'}, clear=True), \
                patch('experiment_runtime.storage.mounted_filesystem', return_value=mount):
            provider = resolve_provider(volume_path=self.root).prepare()
            self.assertIsInstance(provider, RunpodProvider)
            self.assertEqual(provider.storage.info.details['volume_id'], 'volume')
            self.assertEqual(os.environ['PIP_CACHE_DIR'], str(self.root / '.cache/pip'))
            self.assertEqual(list(self.root.iterdir()), [])
            workspace = provider.open_workspace('gi_experiments', output_name='research_template')
            self.assertEqual(workspace.output_root, self.root / 'gi_experiments/research_template')

    def test_paths_cannot_escape_output_or_overlap_protected_reference(self) -> None:
        self.archive()
        provider = LocalProvider(root=self.root)
        workspace = self.open(provider)
        with self.assertRaises(ValueError):
            workspace.output_dir('..', '..', 'elsewhere')
        with self.assertRaises(ValueError):
            provider.open_workspace('experiment', output_name='datasets',
                required_reference=self.required, protected_reference_dirs=('datasets',))

    def test_archive_does_not_write_when_output_redirects_to_protected_reference(self) -> None:
        project = self.root / 'experiment'
        protected = project / 'datasets'
        protected.mkdir(parents=True)
        (project / 'research_template').symlink_to(protected, target_is_directory=True)
        archive = self.archive(extra={'research_template/runs/latest.pt': b'progress'})

        with self.assertRaisesRegex(ValueError, 'overlaps protected'):
            self.open(LocalProvider(root=self.root), reference=archive)
        self.assertEqual(list(protected.iterdir()), [])

    def test_ambiguous_kaggle_reference_requires_explicit_choice(self) -> None:
        inputs = self.root / 'input'
        self.archive(inputs / 'one')
        self.archive(inputs / 'two')
        with self.assertRaisesRegex(ValueError, 'Multiple reference'):
            self.open(KaggleProvider(input_root=inputs, output_root=self.root / 'output'))

    def test_archive_traversal_and_symlinks_are_rejected(self) -> None:
        for member in ('experiment/../../escape', '/absolute', 'other/file', 'experiment\\escape',
                       'experiment/.notebook_restore_pending'):
            with self.subTest(member=member):
                archive = self.root / 'bad.zip'
                with ZipFile(archive, 'w') as out:
                    out.writestr(member, b'bad')
                with self.assertRaises(ValueError):
                    restore_archive(
                        archive, self.root / 'project',
                        project='experiment', writable_root=self.root,
                    )
        with ZipFile(self.root / 'link.zip', 'w') as out:
            info = ZipInfo('experiment/link')
            info.external_attr = 0o120777 << 16
            out.writestr(info, '../outside')
        with self.assertRaisesRegex(ValueError, 'symlinks'):
            restore_archive(
                self.root / 'link.zip', self.root / 'project',
                project='experiment', writable_root=self.root,
            )

    def test_archive_file_directory_conflict_leaves_existing_progress_intact(self) -> None:
        project = self.root / 'experiment'
        project.mkdir()
        checkpoint = project / 'checkpoint.pt'
        checkpoint.write_bytes(b'current')
        archive = self.archive(extra={
            'research_template': b'file',
            'research_template/runs/latest.pt': b'conflicting descendant',
        })

        with self.assertRaisesRegex(ValueError, 'both a file and directory'):
            self.open(LocalProvider(root=self.root), reference=archive)
        self.assertIsNone(pending_restore(project, 'experiment'))
        self.assertEqual(list(project.iterdir()), [checkpoint])
        self.assertEqual(checkpoint.read_bytes(), b'current')

    def test_existing_symlink_cannot_redirect_extraction_outside_project(self) -> None:
        outside = self.root / 'outside'
        outside.mkdir()
        project = self.root / 'experiment'
        project.mkdir()
        (project / 'datasets').symlink_to(outside, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.open(LocalProvider(root=self.root), reference=self.archive())
        self.assertFalse((outside / 'frozen').exists())

    def test_existing_symlink_cannot_redirect_a_nested_archive_member_inside_project(self) -> None:
        project = self.root / 'experiment'
        protected = project / 'datasets'
        protected.mkdir(parents=True)
        output = project / 'research_template'
        output.mkdir()
        (output / 'runs').symlink_to(protected, target_is_directory=True)
        archive = self.archive(extra={'research_template/runs/latest.pt': b'progress'})

        with self.assertRaisesRegex(ValueError, 'symlinks cannot redirect'):
            self.open(LocalProvider(root=self.root), reference=archive)
        self.assertEqual(list(protected.iterdir()), [])

    def test_backup_includes_separate_reference_and_current_output(self) -> None:
        external = self.root / 'external'
        (external / self.required).parent.mkdir(parents=True)
        (external / self.required).write_bytes(b'reference')
        provider = LocalProvider(root=self.root / 'working')
        workspace = self.open(provider, reference=external)
        (workspace.output_dir('runs') / 'latest.pt').write_bytes(b'checkpoint')
        backup = workspace.export_backup()
        with ZipFile(backup) as archive:
            self.assertEqual(archive.read('experiment/' + self.required.as_posix()), b'reference')
            checkpoint = archive.read('experiment/research_template/runs/latest.pt')
            self.assertEqual(checkpoint, b'checkpoint')
        self.assertEqual((external / self.required).read_bytes(), b'reference')

    def test_backup_uses_selected_reference_and_current_local_checkpoints(self) -> None:
        root = self.root / 'working'
        provider = LocalProvider(root=root)
        local = self.open(provider, reference=self.archive(extra={
            'datasets/frozen/old_only.pt': b'stale weights',
            'research_template/runs/latest.pt': b'current training',
        }))
        external = self.root / 'external'
        for relative, data in {
            self.required: b'selected data',
            Path('datasets/frozen/best.pt'): b'selected weights',
            Path('research_template/runs/latest.pt'): b'older training',
        }.items():
            path = external / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

        workspace = self.open(
            provider, reference=external, archive_dirs=('datasets', 'research_template')
        )
        with ZipFile(workspace.export_backup()) as backup:
            dataset = backup.read('experiment/' + self.required.as_posix())
            self.assertEqual(dataset, b'selected data')
            self.assertEqual(backup.read('experiment/datasets/frozen/best.pt'), b'selected weights')
            checkpoint = backup.read('experiment/research_template/runs/latest.pt')
            self.assertEqual(checkpoint, b'current training')
            self.assertNotIn('experiment/datasets/frozen/old_only.pt', backup.namelist())
        self.assertEqual((local.reference_root / self.required).read_bytes(), b'frozen-data')

    def test_kaggle_backups_do_not_include_prior_backups(self) -> None:
        inputs, outputs = self.root / 'inputs', self.root / 'outputs'
        self.archive(inputs / 'data')
        workspace = self.open(KaggleProvider(input_root=inputs, output_root=outputs))
        first, second = workspace.export_backup(), workspace.export_backup()
        self.assertEqual(first.parent, outputs / 'experiment_backups')
        with ZipFile(second) as archive:
            self.assertFalse(any('experiment_backups' in name for name in archive.namelist()))

    def test_scoped_backup_round_trip_preserves_progress_and_excludes_unrelated_files(self) -> None:
        inputs, outputs = self.root / 'inputs', self.root / 'working'
        source = self.archive(inputs / 'attached', extra={'old_experiments/result.csv': b'old'})
        directories = ('datasets', 'research_template')
        workspace = self.open(KaggleProvider(input_root=inputs, output_root=outputs),
                              reference=source, archive_dirs=directories)
        self.assertFalse((outputs / 'old_experiments').exists())
        (outputs / 'notes.txt').write_bytes(b'unrelated')
        (workspace.output_dir('runs') / 'latest.pt').write_bytes(b'checkpoint')
        backup = workspace.export_backup()
        with ZipFile(backup) as archive:
            self.assertEqual(set(archive.namelist()), {
                'experiment/datasets/frozen/data.pkl',
                'experiment/datasets/frozen/best.pt',
                'experiment/research_template/runs/latest.pt',
            })
        local = self.open(LocalProvider(root=self.root / 'local', project_directory='runs'),
                          reference=backup, archive_dirs=directories)
        self.assertEqual((local.output_dir('runs') / 'latest.pt').read_bytes(), b'checkpoint')

    def fake_cuda_torch(self, *, name: str = 'Tesla T4', capability: tuple[int, int] = (7, 5),
                        version: str = '2.14.1+cu130', backend: str = 'Default'
                        ) -> types.SimpleNamespace:
        """A stand-in for torch with one CUDA device; `self.backend` is its solver preference."""
        self.backend = backend

        def preferred_linalg(choice: str | None = None) -> types.SimpleNamespace:
            if choice is not None:
                self.backend = choice.capitalize()
            return types.SimpleNamespace(name=self.backend)

        cuda = types.SimpleNamespace(
            is_available=lambda: True, current_device=lambda: 0,
            get_device_properties=lambda index: types.SimpleNamespace(
                name=name, total_memory=16 * 1024**3),
            get_device_capability=lambda index: capability,
        )
        return types.SimpleNamespace(
            cuda=cuda, device=lambda device: types.SimpleNamespace(type=device),
            backends=types.SimpleNamespace(
                cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(),
                                           preferred_linalg_library=preferred_linalg),
                cudnn=types.SimpleNamespace(),
            ),
            version=types.SimpleNamespace(cuda='13.0'), __version__=version,
        )

    def cuda_check(self, torch: types.SimpleNamespace, **options: object) -> MagicMock:
        """Patch in `torch` and the CUDA operation check; return the check's mock."""
        stack = ExitStack()
        stack.enter_context(patch.dict(sys.modules, {'torch': torch}))
        check = stack.enter_context(
            patch('experiment_runtime.torch_support._cuda_operation_check', **options))
        self.addCleanup(stack.close)
        return check

    def test_cuda_preflight_checks_cusolver_with_the_training_shapes(self) -> None:
        shapes = [(14, 48), (32, 32)]
        check = self.cuda_check(self.fake_cuda_torch(), side_effect=lambda *args: self.assertEqual(
            self.backend, 'Cusolver'))
        gpu = configure_torch(check_cuda=True, cuda_solve_shapes=shapes).gpu
        self.assertEqual((gpu['cuda_operation_check'], gpu['linalg_backend']),
                         ('passed', 'cusolver'))
        self.assertEqual(check.call_args.args[2], tuple(shapes))

    def test_cuda_preflight_failure_on_the_affected_build_has_no_fallback(self) -> None:
        check = self.cuda_check(self.fake_cuda_torch(), side_effect=RuntimeError(
            'CUDA solve failed for batch size 14, matrix size 48.'))
        message = r'Tesla T4.*2\.14\.1.*batch size 14, matrix size 48'
        with self.assertRaisesRegex(RuntimeError, message):
            configure_torch(check_cuda=True, cuda_solve_shapes=[(14, 48)])
        self.assertEqual(check.call_count, 1)

    def test_affected_build_without_preflight_switches_only_the_default_solver(self) -> None:
        self.cuda_check(self.fake_cuda_torch(backend='Magma'))
        self.assertEqual(configure_torch().gpu['linalg_backend'], 'magma')
        self.cuda_check(self.fake_cuda_torch(backend='Default'))
        self.assertEqual(configure_torch().gpu['linalg_backend'], 'cusolver')
        self.cuda_check(self.fake_cuda_torch(version='2.14.1+cu126'))
        self.assertEqual(configure_torch().gpu['linalg_backend'], 'default')

    def test_cuda_preflight_falls_back_to_the_earlier_solver_when_cusolver_fails(self) -> None:
        shapes = [(14, 48), (32, 32)]
        check = self.cuda_check(self.fake_cuda_torch(name='NVIDIA H200', capability=(9, 0)))
        context = configure_torch(check_cuda=True, cuda_solve_shapes=shapes)
        self.assertEqual(context.gpu['linalg_backend'], 'cusolver')
        self.assertEqual(context.linalg_fallback, 'default')
        # A later check with the real batch shapes keeps the fallback of the first one.
        check.side_effect = [RuntimeError('cuSOLVER backward failed'), None]
        check.reset_mock()
        context = configure_torch(check_cuda=True, cuda_solve_shapes=iter(shapes),
                                  previous_context=context)
        self.assertEqual((context.gpu['linalg_backend'], self.backend), ('default', 'Default'))
        self.assertEqual([call.args[2] for call in check.call_args_list], [tuple(shapes)] * 2)

    def test_cuda_preflight_keeps_the_current_solver_when_cusolver_is_unavailable(self) -> None:
        torch = self.fake_cuda_torch(name='NVIDIA H200', capability=(9, 0), backend='Magma')
        available = torch.backends.cuda.preferred_linalg_library

        def unavailable(choice: str | None = None) -> types.SimpleNamespace:
            if choice == 'cusolver':
                raise RuntimeError('cuSOLVER is unavailable')
            return available(choice)

        torch.backends.cuda.preferred_linalg_library = unavailable
        check = self.cuda_check(torch)
        context = configure_torch(check_cuda=True, cuda_solve_shapes=[(14, 48)])
        self.assertEqual((context.gpu['linalg_backend'], context.gpu['cuda_operation_check']),
                         ('magma', 'passed'))
        self.assertEqual(check.call_count, 1)

    def test_session_record_does_not_include_environment_secrets(self) -> None:
        provider = LocalProvider(root=self.root).prepare()
        workspace = provider.open_workspace('experiment')
        with patch.dict(os.environ, {'RUNPOD_API_KEY': 'do-not-record'}):
            path = provider.record_session(workspace)
        self.assertNotIn('do-not-record', path.read_text())
        self.assertEqual(json.loads(path.read_text())['provider'], 'local')

    def test_runpod_dependency_setup_never_installs_missing_torch(self) -> None:
        with patch('experiment_runtime.dependencies.importlib.util.find_spec', return_value=None), \
                patch('experiment_runtime.dependencies.subprocess.check_call') as install:
            with self.assertRaisesRegex(RuntimeError, 'provider image'):
                RunpodProvider().ensure_dependencies({'torch': 'torch'})
            install.assert_not_called()

    def test_numpy_abi_upgrade_groups_dependencies_and_requires_restart(self) -> None:
        with (
            patch('experiment_runtime.dependencies.importlib.util.find_spec',
                  return_value=object()),
            patch('experiment_runtime.dependencies.importlib.metadata.version',
                  side_effect=['1.26.4', '2.2.6']),
            patch('experiment_runtime.dependencies.subprocess.check_call') as install,
            patch.dict(sys.modules, {'numpy': types.ModuleType('numpy')}),
        ):
            with self.assertRaisesRegex(RuntimeError, 'Restart the kernel'):
                ensure_dependencies({'numpy': 'numpy>=2'}, minimum_major_versions={'numpy': 2},
                    upgrade_companions={
                        'numpy': {'pandas': 'pandas>=2.2.2', 'scipy': 'scipy>=1.13'}
                    })
            args = install.call_args.args[0]
            self.assertIn('--upgrade', args)
            self.assertIn('numpy>=2', args)
            self.assertIn('pandas>=2.2.2', args)
            self.assertIn('scipy>=1.13', args)

    def test_dependency_install_must_satisfy_declared_version_floor(self) -> None:
        with (
            patch('experiment_runtime.dependencies.importlib.util.find_spec',
                  return_value=object()) as find,
            patch('experiment_runtime.dependencies.importlib.metadata.version',
                  return_value='1.26.4'),
            patch('experiment_runtime.dependencies.subprocess.check_call') as install,
        ):
            message = 'numpy is below the required major version 2'
            with self.assertRaisesRegex(RuntimeError, message):
                ensure_dependencies({'numpy': 'numpy==1.26.4'}, minimum_major_versions={'numpy': 2})
        find.assert_called_once_with('numpy')
        self.assertIn('--upgrade', install.call_args.args[0])


if __name__ == '__main__':
    unittest.main()
