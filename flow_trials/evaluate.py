"""Paired, out-of-tree evaluations. Run from the checkout after training."""
from train import *
from graph_matching.data.datasets import read_pair_set
from graph_matching.benchmarks.noise_benchmark import label_noisy_rows, start_matrix
from graph_matching.identity import _data_fingerprint

def variant(d, root, name):
    kind=name.split('_')[0]
    model=build(d,kind)
    step=0
    if name.endswith('_anchor'):
        model.original_decoder=True
        model.recovery_label='original_decoder'
    if name=='assignment_support':
        model.learned=False
    elif name=='assignment_prior':
        model.steps=0
    elif name in ('assignment','assignment_one','robust','quadratic') or name.endswith('_last'):
        folder=root/'runs'/d.name/kind
        final=torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
        assert final['step']==final['updates']
        state=final if name.endswith('_last') else torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
        step=state['step']
        model.load_state_dict(state['model'])
        if name=='assignment_one':
            model.steps=1
    else:
        assert name.endswith(('_initial','_anchor'))
    return model.eval(),step

def run(d,root,name,mode):
    data=dataset(d)
    noise=FrozenNoiseInputs('noise_pairs',d)
    s=noise.settings
    model,step=variant(d,root,name)
    print(d.name,name,step,DEVICE)
    out=root/'scores'/d.name/name
    out.mkdir(exist_ok=True,parents=True)
    t=time.monotonic()
    def score(cases,start=0):
        if start:
            cases=[dict(c,T0=start_matrix(c,start)) for c in cases]
        rows=evaluate_model(model,cases,DEVICE,name=name,batch_size=16)
        assert rows.finite_scores.all() and len(rows)==len(cases)
        return rows.assign(step=step,start=start)
    keys=['test','validation','transfer_larger_hard_graphs_and_molecules',
          'transfer_nci_molecule_pairs','transfer_polymer_chain_pairs','noise_test','noise_validation']
    if mode=='diagnostic':keys=['noise_validation']
    if mode=='starts':keys=['start_sensitivity']
    for key in keys:
        dest=out/(('diagnostic' if mode=='diagnostic' else key)+'.csv.gz')
        if dest.exists():continue
        folder=Path('benchmark_results')/d/key
        pairs=json.loads((folder/'pairs.json').read_text())['identity']
        assert pairs['dataset_id']==data['dataset_id']
        split=pairs['split']
        if split=='transfer':
            p=pairs['pair_set']
            ps=read_pair_set(Path('gi_experiments/transfer_pairs')/p/'pairs.pkl',p)
            assert ps.fingerprint==pairs['cases_fingerprint']
            cases=[c for c in ps.cases if c['P'] is not None]
        else:
            cases=data[split+'_cases']
            assert _data_fingerprint({},cases)==pairs['cases_fingerprint']
        starts=10 if mode=='starts' else 1
        if 'noise benchmark' in pairs:
            assert noise.identity(split,starts)==pairs['noise benchmark']['inputs']
            chunks=[]
            for group in noise.case_sets(split,cases,s.larger_sizes,starts):
                for level in (LEVELS if mode=='diagnostic' else s.noise_levels):
                    for draw in range(1 if level=='clean' or mode=='diagnostic' else s.draws):
                        noisy=make_noisy_cases(group.cases,level,draw,s.seed,group.spectral_radius)
                        for i in range(starts):
                            cache=out/(dest.stem+f'.{len(chunks)}.pkl')
                            if not cache.exists():
                                chunk=label_noisy_rows(score(noisy,i),noisy,group.label,level,draw)
                                chunk.to_pickle(cache.with_suffix('.tmp'))
                                cache.with_suffix('.tmp').replace(cache)
                            chunks.append(pd.read_pickle(cache))
                        print(key,len(chunks),group.label,level,draw,round(time.monotonic()-t,1))
                if mode=='diagnostic':break
            rows=pd.concat(chunks,ignore_index=True)
        else:rows=score(cases)
        if mode!='diagnostic':
            expected=pd.read_csv(folder/'pairs.csv.gz')
            assert len(rows)==len(expected)*starts
            assert set(rows.case_id)==set(expected.case_id)
        assert rows.step.eq(step).all() and not rows.duplicated(['case_id','start']).any()
        rows.to_csv(dest.with_suffix('.tmp'),index=False,compression='gzip')
        dest.with_suffix('.tmp').replace(dest)
        for f in out.glob(dest.stem+'.*.pkl'):f.unlink()
        print('DONE',dest.name,len(rows),int(rows.correct.sum()),round(time.monotonic()-t,1))

if __name__=='__main__':
    for name in sys.argv[2].split(','):
        run(list(FrozenDataset)[int(sys.argv[1])],Path(sys.argv[3]),name,sys.argv[4])
