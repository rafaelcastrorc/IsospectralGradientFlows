"""Run selected methods on the same frozen pairs."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import pickle
from _bootstrap import ROOT, extended
from gi_methods.datasets import load_pairs, signed_case, load_training, pair_fingerprint
from gi_methods.evaluation import IsolatedSolver, evaluate, implementation_identity
from gi_methods.solvers import METHODS
from gi_methods.checkpoints import resolve_checkpoints


def artifact_identity(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def completed_validation(report, expected):
    """Bind the settings lock to completed, checksum-verified result files."""
    report = extended(report)
    frozen = json.loads(report.read_text())
    if frozen.get('split') != 'validation' or any(frozen.get(k) != v for k, v in expected.items()):
        raise ValueError('Methods, checkpoints, validation cohort or settings changed after validation.')
    completion = frozen.get('completion', {})
    if completion.get('status') != 'completed':
        raise ValueError('Validation comparison did not complete; rerun with this version.')
    for suffix, key in (('.jsonl', 'pairs_sha256'), ('.csv', 'summary_sha256')):
        path = report.with_suffix(suffix)
        if not path.is_file() or artifact_identity(path) != completion.get(key):
            raise ValueError('Completed validation artifacts are missing or changed.')
    if completion.get('rows') != frozen['cases'] * len(frozen['methods']):
        raise ValueError('Validation pair coverage is incomplete.')
    return frozen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=('validation', 'test', 'synthetic_ood', 'molecular', 'opc'), default='validation')
    parser.add_argument('--dataset', default=ROOT / 'data/professor')
    parser.add_argument('--ood', default=ROOT / 'data/ood')
    parser.add_argument('--weights', default=ROOT / 'weights/common20k')
    parser.add_argument('--optimized-weights', default=ROOT / 'checkpoints/optimized40k')
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=['nauty', 'bliss', 'spectral', 'spectral_deep32'])
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seconds', type=float, default=10.)
    parser.add_argument('--states', type=int, default=32)
    parser.add_argument('--confirm-test', choices=('TEST',))
    parser.add_argument('--validation-report')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = extended(args.output)
    if output.suffix != '.jsonl':
        parser.error('--output must end in .jsonl (settings use .json and summary uses .csv).')
    if output.exists() or output.with_suffix('.json').exists():
        raise FileExistsError('Choose a new result path.')
    if args.split != 'validation' and args.confirm_test != 'TEST':
        parser.error('Freeze settings on validation first, then pass --confirm-test TEST.')
    if args.split != 'validation' and not args.validation_report:
        parser.error('Pass --validation-report with the frozen validation settings JSON.')
    folder = extended(args.dataset)
    validation_manifest_path = folder / 'manifest.json'
    validation_manifest = json.loads(validation_manifest_path.read_text())
    validation_cohort = dict(dataset_id=validation_manifest['dataset_id'],
        manifest_sha256=artifact_identity(validation_manifest_path),
        cohort=validation_manifest.get('cohort', 'expanded_professor'),
        counts=validation_manifest.get('counts'))
    if args.split == 'validation':
        _, cases, manifest = load_training(folder)
    elif args.split == 'test':
        manifest = json.loads((folder / 'manifest.json').read_text())
        path = folder / 'heldout.pkl'
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['artifacts']['heldout.pkl']:
            raise ValueError('Held-out checksum mismatch.')
        cases = pickle.loads(path.read_bytes())['test_cases']
    else:
        filename = {'synthetic_ood':'synthetic_ood.pkl', 'molecular':'molecular_pairs.pkl', 'opc':'opc_pairs.pkl'}[args.split]
        cases, manifest = load_pairs(extended(args.ood) / filename)
    cases = [signed_case(c) for c in cases]
    checkpoints = resolve_checkpoints(args.methods, extended(args.weights), extended(args.optimized_weights))
    weight_manifest = {method: dict(record=entry['record'], metadata=entry['metadata'])
                       for method, entry in checkpoints.items() if entry['record'] is not None}
    implementation = implementation_identity()
    implementation['scripts/compare.py'] = artifact_identity(extended(__file__))
    if args.split != 'validation':
        expected = dict(methods=args.methods, device=args.device, seconds=args.seconds, states=args.states,
            weights=weight_manifest, implementation=implementation, validation_cohort=validation_cohort)
        completed_validation(args.validation_report, expected)
    settings = dict(split=args.split, methods=args.methods, device=args.device, seconds=args.seconds, states=args.states,
        pair_fingerprint=pair_fingerprint(cases), cases=len(cases), weights=weight_manifest,
        implementation=implementation, threads=1, validation_cohort=validation_cohort,
        evaluation_cohort=dict(split=args.split, dataset_id=manifest.get('dataset_id'),
            manifest_sha256=hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()),
        completion={'status': 'running'},
        timing='batch1; preprocessing, solver, rounding and verification; imports/model load/IPC excluded; no graph caches',
        test_confirmed=args.confirm_test == 'TEST')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix('.json').write_text(json.dumps(settings, indent=2))
    with ExitStack() as stack:
        solvers = {}
        for method in args.methods:
            checkpoint = checkpoints[method]['checkpoint']
            solvers[method] = stack.enter_context(IsolatedSolver(method, checkpoint=checkpoint, device=args.device,
                timeout=args.seconds, max_states=args.states))
        rows, table = evaluate(solvers, cases, output=output)
    table.to_csv(output.with_suffix('.csv'), index=False)
    settings['completion'] = dict(status='completed', rows=len(rows),
        pairs_sha256=artifact_identity(output), summary_sha256=artifact_identity(output.with_suffix('.csv')))
    temporary = output.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(settings, indent=2))
    temporary.replace(output.with_suffix('.json'))
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
