"""Load an archived validation-selected or final flow from a source checkout."""
from pathlib import Path
import sys

import torch
from graph_matching.data.datasets import FrozenDataset
from graph_matching.models.assignment_flow import AssignmentFlow
from graph_matching.models.robust_cayley import RobustCayleyFlow

ROOT = Path(__file__).resolve().parent
for package in ('coset_projected_flow', 'proximal_coset_flow', 'individualizing_coset_flow'):
    sys.path.append(str(ROOT / 'new_models' / package))

from coset_projected_flow import CosetProjectedFlow
from proximal_coset_flow import ProximalCosetFlow
from individualizing_coset_flow import IndividualizingCosetFlow


def load_trial(name, dataset, *, final=False, device='cpu'):
    """Return an inference model and its update number for a frozen dataset."""
    d = FrozenDataset[dataset] if dataset in FrozenDataset.__members__ else FrozenDataset(dataset)
    if name in ('assignment', 'robust', 'quadratic'):
        model = AssignmentFlow() if name == 'assignment' else RobustCayleyFlow(
            cutoff=1.0 if name == 'robust' else None)
        path = ROOT / 'runs' / d.name / name / ('last.pt' if final else 'best.pt')
    else:
        cls = {'coset': CosetProjectedFlow, 'individual256': IndividualizingCosetFlow,
               'proximal': ProximalCosetFlow}[name]
        model = cls(train_flow=False)
        folder, mode = (('proximal_coset_flow', 'second_stage') if name == 'proximal'
                        else ('coset_projected_flow', 'coset_stage'))
        path = ROOT / 'coset_runs' / 'weights' / d / folder / mode / ('final.pt' if final else 'best.pt')
    state = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(state['model'], strict=True)
    return model.to(device).eval().requires_grad_(False), state['step']
