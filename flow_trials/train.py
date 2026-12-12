"""Noise-aware training on cdeb78d. Launch from checkout with PYTHONPATH=src."""
from pathlib import Path
import sys, os, time, math, json, pickle, zipfile
import numpy as np
if np.__version__.startswith("1."):
    sys.modules["numpy._core.numeric"] = np.core.numeric
import pandas as pd
import torch
from graph_matching.data.datasets import FrozenDataset
from graph_matching.data.graphs import normalize_adjacency
from graph_matching.data.pairs import sample_training_batch
from graph_matching.models.robust_cayley import RobustCayleyFlow
from graph_matching.models.assignment_flow import AssignmentFlow
from graph_matching.training.losses import two_start_loss, reference_score_loss
from graph_matching.training.weight_rounds import load_round
from graph_matching.benchmarks.noise_inputs import FrozenNoiseInputs
from graph_matching.benchmarks.noise_benchmark import make_noisy_cases, edge_swap_count
from graph_matching.benchmarks.evaluation import evaluate_model

LEVELS = ('clean','1 swap','2%','5%')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False


def dataset(d):
    with zipfile.ZipFile(d.archive+'.zip') as z:
        data=pickle.loads(z.read('gi_experiments/datasets/'+d+'/data.pkl'))
    assert data['dataset_id'].startswith(d)
    return data


def build(d,kind):
    if kind=='assignment':
        return AssignmentFlow().to(DEVICE)
    assert kind in ('robust','quadratic','strict')
    m=RobustCayleyFlow(cutoff=1.0 if kind=='robust' else None,strict_spectrum=kind=='strict')
    folder=Path('trained_weights')/d/'spectral_two_start_learned_flow'/'round_1'
    m,meta=load_round(m,folder,dataset_id=d,device=DEVICE)
    return m.requires_grad_(True)


def corrupt(B,rng,level):
    if level=='clean':return B.copy()
    x=(B!=0).astype(np.float32)
    i,j=np.triu_indices(len(B),1)
    edges=np.flatnonzero(x[i,j])
    other=np.flatnonzero(x[i,j]==0)
    count=min(len(other),len(edges),edge_swap_count(level,len(edges)))
    if not count:return B.copy()
    for inds,value in [(edges,0),(other,1)]:
        s=rng.choice(inds,count,replace=False)
        x[i[s],j[s]]=x[j[s],i[s]]=value
    return normalize_adjacency(x)


def draw(pools,rng,n):
    clean=sample_training_batch(pools[n],min(16,16384//(n*n)),rng)
    observed=np.stack([corrupt(b,rng,rng.choice(LEVELS,p=[.4,.2,.2,.2])) for b in clean['B']])
    targets={k:torch.as_tensor(x,device=DEVICE) for k,x in clean.items()}
    return targets,torch.as_tensor(observed,device=DEVICE)


def objective(model,targets,observed,temperature):
    output=model(targets['A'],observed,targets['T0'])
    loss_fn=two_start_loss if 'opposite_scores' in output else reference_score_loss
    return loss_fn(output,targets,temperature)[0]


def metrics(model,cases,kind):
    rows=evaluate_model(model,cases,DEVICE,name=kind,batch_size=16)
    assert rows.finite_scores.all()
    return float(rows.groupby(['family','n']).correct.mean().mean())


def save(path,state):
    tmp=path.with_suffix('.part')
    torch.save(state,tmp)
    tmp.replace(path)


def train(d,kind,root,updates):
    root=root/d.name/kind
    root.mkdir(exist_ok=True,parents=True)
    data=dataset(d)
    pools=data['pools']['train']
    noise=FrozenNoiseInputs('noise_pairs',d)
    val=[make_noisy_cases(data['validation_cases'],l,0,noise.settings.seed,
                          noise._radius_reader('validation',None)) for l in LEVELS]
    model=build(d,kind)
    base_lr=1e-3 if kind=='assignment' else 1e-4
    opt=torch.optim.Adam(model.parameters(),lr=base_lr)
    rng=np.random.default_rng(20261212)
    best=-1.
    start=time.monotonic()
    first=0
    if (root/'last.pt').exists():
        state=torch.load(root/'last.pt',map_location='cpu',weights_only=True)
        assert state['updates']==updates
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        rng.bit_generator.state=state['rng']
        first=state['step']+1
        best=state['best']
    for step in range(first,updates+1):
        if step:
            model.train()
            progress=(step-1)/max(1,updates-1)
            opt.param_groups[0]['lr']=base_lr*(.05+.475*(1+math.cos(math.pi*progress)))
            clean,observed=draw(pools,rng,int(rng.choice(sorted(pools))))
            opt.zero_grad(set_to_none=True)
            loss=objective(model,clean,observed,.5-.4*progress)
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step%100==0 or step==1:
                print('update',step,float(loss),float(norm),round(time.monotonic()-start,2),flush=True)
        if step%1000==0 or step==updates:
            model.eval()
            rates=[metrics(model,cases,kind) for cases in val]
            score=sum(rates)/len(rates)
            print('validation',step,rates,score,round(time.monotonic()-start,1),flush=True)
            if score>best:
                best=score
                save(root/'best.pt',dict(model=model.state_dict(),step=step,score=score,kind=kind,dataset=d.name))
        if step%250==0 or step==updates:
            save(root/'last.pt',dict(model=model.state_dict(),step=step,best=best,opt=opt.state_dict(),
                                     updates=updates,rng=rng.bit_generator.state))


if __name__=='__main__':
    train(list(FrozenDataset)[int(sys.argv[1])],sys.argv[2],Path(sys.argv[3]),int(sys.argv[4]))
