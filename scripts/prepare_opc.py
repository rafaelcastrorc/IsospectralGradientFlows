"""Freeze polymer OOD pairs independently of model predictions."""
import argparse
import json
import pickle
from _bootstrap import ROOT, extended
from gi_methods.opc import prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default=ROOT / 'data/raw/opc')
    parser.add_argument('--output', default=ROOT / 'data/ood')
    parser.add_argument('--dataset', default=ROOT / 'data/professor')
    parser.add_argument('--target', type=int, default=500)
    args = parser.parse_args()
    root = extended(args.dataset)
    with (root / 'data.pkl').open('rb') as handle:
        data = pickle.load(handle)
    raw = [r['raw'] for split in ('train', 'val', 'test') for records in data['pools'][split].values() for r in records]
    for name in ('synthetic_ood.pkl', 'molecular_pairs.pkl'):
        path = extended(ROOT / 'data/ood' / name)
        if path.exists():
            with path.open('rb') as handle:
                pairs = pickle.load(handle)['cases']
            raw.extend(c[k] for c in pairs for k in ('A_raw', 'B_raw'))
    print(json.dumps(prepare(extended(args.source), extended(args.output), excluded_raw=raw, target=args.target), indent=2))


if __name__ == '__main__':
    main()
