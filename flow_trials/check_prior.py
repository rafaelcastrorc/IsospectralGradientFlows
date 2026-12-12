"""Verify the actual forward calls retain spectral evidence after an edge swap."""
from train import *
from unittest.mock import patch
from graph_matching.solvers.spectral import isospectral_scores
from graph_matching.models.flow_prior import flow_prior

with torch.no_grad():
    for d in FrozenDataset:
        noise=FrozenNoiseInputs('noise_pairs',d)
        cases=make_noisy_cases(dataset(d)['validation_cases'],'1 swap',0,noise.settings.seed,
                               noise._radius_reader('validation',None))
        for case in cases:
            a,b,t=[torch.as_tensor(case[k],device=DEVICE)[None] for k in ('A','B','T0')]
            if isospectral_scores(a,b).count_nonzero()==0:break
        gap=(torch.linalg.eigvalsh(a.cpu().double())-torch.linalg.eigvalsh(b.cpu().double())).abs().max()
        assert gap>1e-6
        print(d.name, case['case_id'], 'max gap', float(gap),'strict norm',float(isospectral_scores(a,b).norm()))
        for kind in ('robust','assignment','quadratic'):
            model=build(d,kind).eval()
            module='assignment_flow' if kind=='assignment' else 'robust_cayley'
            observed=[]
            def record(x,y):
                scores=flow_prior(x,y)
                observed.append(float(scores.norm()))
                return scores
            with patch('graph_matching.models.'+module+'.flow_prior',side_effect=record):
                model(a,b,t)
            assert len(observed)==1 and observed[0]>0
            print(kind,observed[0])
