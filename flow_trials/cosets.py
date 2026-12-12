"""Compare coset models on clean transfer and noisy pairs with frozen controls."""
from train import *
from graph_matching.data.datasets import read_pair_set
from graph_matching.benchmarks.evaluation import evaluate_solver
from graph_matching.data.permutations import permutation_matrix
from graph_matching.benchmarks.noise_benchmark import label_noisy_rows
from graph_matching.identity import _data_fingerprint
from graph_matching.models.spectral_two_start_flow import SpectralTwoStartFlow

root=Path(__file__).resolve().parent
for sub in ('coset_projected_flow','individualizing_coset_flow','proximal_coset_flow'):
    sys.path.append(str(root/'new_models'/sub))
from coset_projected_flow import CosetProjectedFlow
from individualizing_coset_flow import IndividualizingCosetFlow, individualization_search
from proximal_coset_flow import ProximalCosetFlow

def alone(a,b):
    indices,_=individualization_search(a,b,max_states=256)
    return None if indices is None else permutation_matrix(indices)

def get_model(d,name):
    if name=='search_only':return None,0
    prox=name.startswith('proximal')
    folder,mode=('proximal_coset_flow','second_stage') if prox else ('coset_projected_flow','coset_stage')
    if prox:model=ProximalCosetFlow(train_flow=False)
    elif name.startswith('individual'):
        model=IndividualizingCosetFlow(train_flow=False,search_states=32 if name=='individual32' else 256,
                                       score_candidates=name!='individual_index')
    else:model=CosetProjectedFlow(train_flow=False)
    if name.endswith('_initial'):
        base,_=load_round(SpectralTwoStartFlow(),Path('trained_weights')/d/'spectral_two_start_learned_flow'/'round_1',dataset_id=d,device='cpu')
        model.load_flow_weights(base.state_dict())
        return model.eval().to(DEVICE),0
    dest=root/'coset_runs'/'weights'/d/folder/mode
    info=json.loads((dest/'result.json').read_text())
    state=torch.load(dest/'best.pt',map_location='cpu',weights_only=True)
    assert state['step']==info['step'] and info['dataset_id'].startswith(d)
    if name.endswith('_last'):
        state=torch.load(root/'coset_runs'/d/mode/info['experiment_id'][:24]/'latest.pt',map_location='cpu',weights_only=False)
        assert state['step']==2000
    model.load_state_dict(state['model'])
    return model.eval().to(DEVICE),state['step']

def main(d,methods,mode):
    shard=os.getenv('PROX_SHARD')
    if mode=='larger' and shard is None and (root/'distributed_large').exists():
        # The dedicated workers own larger pairs. The standard queue still owns frozen pairs.
        print('Larger pairs assigned to the dedicated workers.')
        return
    data=dataset(d)
    noise=FrozenNoiseInputs('noise_pairs',d)
    s=noise.settings
    start=time.monotonic()
    for name in methods:
        model,step=get_model(d,name)
        print(d.name,name,step)
        out=root/'scores'/d.name/name
        out.mkdir(parents=True,exist_ok=True)
        def score(cases):
            if model is None:
                frame=evaluate_solver(alone,cases,name=name,seed=0,processes=1)
            else:
                frame=evaluate_model(model,cases,DEVICE,name=name,batch_size=16)
                assert frame.finite_scores.all()
            return frame.assign(step=step)
        keys=['validation','test']
        if mode=='clean':
            keys+=['transfer_'+v for v in ('larger_hard_graphs_and_molecules','nci_molecule_pairs','polymer_chain_pairs')]
        if mode in ('noise','larger'):
            keys=['noise_validation','noise_test']
        for key in keys:
            folder=Path('benchmark_results')/d/key
            meta=json.loads((folder/'pairs.json').read_text())['identity']
            assert meta['dataset_id']==data['dataset_id']
            split=meta['split']
            if split=='transfer':
                v=meta['pair_set']
                ps=read_pair_set(Path('gi_experiments/transfer_pairs')/v/'pairs.pkl',v)
                assert ps.fingerprint==meta['cases_fingerprint']
                cases=[c for c in ps.cases if c['P'] is not None]
            else:
                cases=data[split+'_cases']
                assert _data_fingerprint({},cases)==meta['cases_fingerprint']
            expected=pd.read_csv(folder/'pairs.csv.gz')
            if 'noise benchmark' in meta:
                assert noise.identity(split,1)==meta['noise benchmark']['inputs']
                for group in noise.case_sets(split,cases,s.larger_sizes,1):
                    if (group.label=='frozen pairs')!=(mode=='noise'):continue
                    if shard is not None and (split!='test' or group.label!='256 vertices'):continue
                    index=0
                    for level in s.noise_levels:
                        for draw in range(1 if level=='clean' else s.draws):
                            index+=1
                            if shard is not None and (index-1)%2!=int(shard):continue
                            dest=out/f'{key}_{group.label}_{level}_{draw}.csv.gz'
                            if dest.exists():continue
                            noisy=make_noisy_cases(group.cases,level,draw,s.seed,group.spectral_radius)
                            frame=label_noisy_rows(score(noisy),noisy,group.label,level,draw)
                            ids=expected[(expected.case_set==group.label)&(expected.level==level)&(expected.draw==draw)]
                            write(frame,ids,dest,start)
            else:
                dest=out/(key+'.csv.gz')
                if not dest.exists():write(score(cases),expected,dest,start)
    print('COMPLETE')

def write(frame,expected,dest,start):
    assert len(frame)==len(expected) and set(frame.case_id)==set(expected.case_id)
    temp=dest.with_suffix(f'.{os.getpid()}.tmp')
    frame.to_csv(temp,index=False,compression='gzip')
    temp.replace(dest)
    print(dest.parent.name,dest.name,len(frame),int(frame.correct.sum()),round(time.monotonic()-start,1))

if __name__=='__main__':
    main(FrozenDataset[sys.argv[1].upper()],sys.argv[2].split(','),sys.argv[3])
