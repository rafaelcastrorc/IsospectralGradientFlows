"""Reproduce the two-dataset comparison from a checkout and its supplied archives."""
from pathlib import Path
import sys
import zipfile
from train import FrozenDataset, train
from evaluate import run

def reproduce(out):
    out=Path(out).resolve()
    if out.exists():
        raise FileExistsError('Choose a new run directory to keep older checkpoints intact.')
    out.mkdir(parents=True)
    with zipfile.ZipFile('gi_transfer_pairs.zip') as z:
        for item in z.namelist():
            if item.startswith('gi_experiments/transfer_pairs/') and item.endswith('/pairs.pkl'):
                if not Path(item).exists():
                    z.extract(item)
    for d in FrozenDataset:
        for kind in ('robust','assignment','quadratic'):
            train(d,kind,out/'runs',5000)
            for mode in ('full','starts'):
                run(d,out,kind,mode)
        if d==FrozenDataset.REFERENCE:run(d,out,'quadratic_last','full')
        run(d,out,'assignment_support','full')
        for control in ('assignment_prior','assignment_support','assignment_one'):
            run(d,out,control,'diagnostic')

if __name__=='__main__':
    reproduce(sys.argv[1])
