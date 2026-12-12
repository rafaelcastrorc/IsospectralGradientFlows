"""Summarize exact graph recovery and paired differences, with draws clustered by graph."""
from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
sets={'REFERENCE':'9624d142d7f6d6f3f1ba5aff','HARD_FAMILIES':'9acf8ebd677608dde3fd9517'}
trial_names={'robust_cayley_flow':'robust','assignment_flow':'assignment',
    'quadratic_cayley_flow':'quadratic','individualization_only':'search_only',
    'coset_projected_flow':'coset','individualizing_coset_flow':'individual256','proximal_coset_flow':'proximal'}
summary=[]
diffs=[]
rng=np.random.default_rng(20261212)

def delta(frame,left,right):
    # Graph cluster multiplier bootstrap on centered within-cell residuals.
    x=frame[left].astype(float)-frame[right].astype(float)
    cells=[frame.family,frame.n]
    mean=x.groupby(cells).transform('mean')
    size=x.groupby(cells).transform('size')
    count=x.groupby(cells).ngroups
    influence=((x-mean)/size/count).groupby(frame.graph_id).sum().values
    value=(x/size).sum()/count
    errors=np.concatenate([rng.standard_normal((100,len(influence)))@influence for _ in range(20)])
    lo,hi=np.quantile(errors,[.025,.975])+value
    return dict(left=left,right=right,delta_pp=100*value,low=100*lo,high=100*hi,
                wins=int((x>0).sum()),losses=int((x<0).sum()),graphs=len(influence))

def record(data,bench,name,rows):
    for (group,level),g in rows.groupby(['case_set','level']):
        summary.append(dict(dataset=data,benchmark=bench,method=name,group=group,level=level,
            pairs=len(g),exact=int(g.correct.sum()),macro=100*g.groupby(['family','n']).correct.mean().mean(),
            vertex=100*g.vertex_accuracy.mean(),errors=g.mismatched_edges.mean(),returned=g.mismatched_edges.count()))

for data,folder in sets.items():
    results=root/'scores'/data
    for bench in ['validation','test','transfer_larger_hard_graphs_and_molecules','transfer_nci_molecule_pairs',
                  'transfer_polymer_chain_pairs','noise_validation','noise_test']:
        source=root.parent/'benchmark_results'/folder/bench
        pairs=pd.read_csv(source/'pairs.csv.gz')
        if 'level' not in pairs:
            pairs=pairs.assign(level='clean',case_set='frozen pairs')
        table=pairs.set_index('case_id')
        for f in sorted(source.glob('*/results.csv.gz')):
            r=pd.read_csv(f).sort_values('pair')
            assert np.array_equal(r.pair.values,np.arange(len(pairs)))
            name=trial_names.get(f.parent.name,f.parent.name)
            record(data,bench,name,pairs.join(r.set_index('pair')))
            table[name]=r.correct.values
            if name=='assignment' and bench=='noise_validation':
                u=pairs.join(r.set_index('pair'))
                record(data,'diagnostic','assignment',u[(u.case_set=='frozen pairs')&(u.draw==0)&u.level.isin(['clean','1 swap','2%','5%'])])
        for path in sorted(results.glob('*/'+bench+'.csv.gz')):
            if path.parent.name in trial_names.values():continue
            r=pd.read_csv(path)
            expected=pairs
            if path.parent.name in ('proximal_last','proximal_fixed','proximal_initial') and bench.startswith('noise'):
                expected=pairs[pairs.case_set=='frozen pairs']
            assert set(r.case_id)==set(expected.case_id) and len(r)==len(expected),path
            name=path.parent.name
            if 'level' not in r:r=r.assign(level='clean',case_set='frozen pairs')
            record(data,bench,name,r)
            table[name]=r.set_index('case_id').correct
        if bench=='noise_test':
            old=pd.read_csv(results/'ablation.csv.gz')
            for label,method,decoder in [('prior_only','spectral_only','plain'),
                    ('enhanced_frozen','spectral_two_start_learned_flow','best_observed')]:
                g=old[(old.method==method)&(old.decoder==decoder)&(old.gate=='off')]
                assert set(g.case_id)==set(table.index[table.case_set=='frozen pairs'])
                record(data,bench,label,g.assign(case_set='frozen pairs'))
                table[label]=g.set_index('case_id').correct
        if bench not in ('test','noise_test'):continue
        for (group,level),g in table.groupby(['case_set','level']):
            for left in ['robust','assignment','proximal','individual256']:
                for right in {'robust':['quadratic','quadratic_last','enhanced_frozen','prior_only','faq_spectral','faq_convex'],
                              'assignment':['quadratic','enhanced_frozen','prior_only','faq_spectral','faq_convex','assignment_support','robust'],
                              'proximal':['proximal_initial','proximal_fixed','assignment','robust','faq_spectral','faq_convex','faq_10_starts'],
                              'individual256':['coset','search_only','individual_index']}[left]:
                    if left==right or left not in g or right not in g or g[right].isna().any():continue
                    diffs.append(dict(dataset=data,benchmark=bench,group=group,level=level,**delta(g,left,right)))
    for f in sorted(results.glob('*/diagnostic.csv.gz')):
        record(data,'diagnostic',f.parent.name,pd.read_csv(f))

pd.DataFrame(summary).to_csv(root/'summary.csv',index=False,float_format='%.6f')
if diffs:pd.DataFrame(diffs).to_csv(root/'paired.csv',index=False,float_format='%.6f')
