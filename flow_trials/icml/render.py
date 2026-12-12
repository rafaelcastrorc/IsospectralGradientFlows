"""Render the paper tables from the trial summaries and per-pair registry."""
from pathlib import Path
import pandas as pd

out = Path(__file__).resolve().parent
base = out.parent
s = pd.read_csv(base / 'summary.csv')
paired = pd.read_csv(base / 'paired.csv')
levels = ['clean','1 swap','2%','5%','10%','20%']
clean = ['validation','test','transfer_larger_hard_graphs_and_molecules',
         'transfer_nci_molecule_pairs','transfer_polymer_chain_pairs']
names = dict(assignment='Assignment Flow',robust='Robust Cayley',quadratic='Quadratic control',
    proximal='Proximal Coset',coset='Coset Projected',individual256='Individualizing (256)',
    individual32='Individualizing (32)',individual_index='Index order (256)',search_only='Search only (256)',
    proximal_fixed='Proximal, no networks',proximal_initial='Proximal, initial stage',
    proximal_last='Proximal, final',coset_initial='Coset, initial stage',coset_last='Coset, final',
    assignment_support='Assignment, support only',assignment_prior='Assignment, prior only',
    assignment_one='Assignment, one step',enhanced_frozen='Ungated two-start, frozen',
    prior_only='Ungated spectral scores',quadratic_last='Quadratic, final',
    spectral_two_start_learned_flow='Spectral two-start flow',
    anchor_supervised_score_network_anchor_search='Anchor network + search',
    anchor_supervised_score_network='Anchor network',spectral_score_network_anchor_search='Spectral network + search',
    spectral_score_network='Spectral network',double_bracket_flow_matching='Double-bracket flow matching',
    schrodinger_bridge_1_step_faq='Schrödinger bridge (1) + FAQ',
    schrodinger_bridge_faq='Schrödinger bridge + FAQ',
    schrodinger_bridge='Schrödinger bridge',schrodinger_bridge_1_step='Schrödinger bridge (1)',
    learned_flow_with_recovery='Learned flow + recovery',grampa='GRAMPA',nauty='nauty',bliss='bliss')
for k in ['assignment_flow','robust_cayley_flow','quadratic_cayley_flow','proximal_coset_flow']:
    names[k]=names[k.split('_')[0]]
def title(m):
    return names.get(m,m.replace('_',' ').capitalize().replace('Faq','FAQ').replace('Klus sahai','Klus--Sahai'))
def fmt(v):
    return '--' if pd.isna(v) else f'{v:.2f}'
def table(df,caption,key,header=None,bold=True):
    cols=header or df.columns
    head=' & '.join(['Method']+[str(v).replace('%',r'\%') for v in cols])
    lines=[r'\begin{table*}[t]',r'\caption{'+caption+'}',r'\label{tab:p1-'+key+'}',
           r'\centering\small\setlength{\tabcolsep}{4pt}',
           r'\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%',r'\begin{tabular}{@{}l'+'r'*len(cols)+'@{}}',
           r'\toprule',head+r' \\',r'\midrule']
    for m,row in df.iterrows():
        cells=[r'\textbf{'+fmt(x)+'}' if bold and x==df[c].max() else fmt(x) for c,x in row.items()]
        lines.append(' & '.join([title(m)]+cells)+r' \\')
    return '\n'.join(lines+[r'\bottomrule',r'\end{tabular}}',r'\end{table*}',''])
def grid(rows,cols):
    return rows.pivot(index='method',columns='level',values='macro').reindex(columns=cols).sort_values(cols[1],ascending=False)
keep=(s.benchmark.isin(clean[1:]) | ((s.benchmark=='noise_test') &
      ((s.level!='clean') | (s.group!='frozen pairs'))))
scores=s[keep].pivot(index='method',columns=['dataset','benchmark','group','level'],values='macro').dropna()
assert scores.shape==(29,54)
mask=scores.columns.get_level_values('level')=='clean'
rank=pd.DataFrame({'Clean':scores.loc[:,mask].mean(axis=1),'Noisy':scores.loc[:,~mask].mean(axis=1),
                   'Equal conditions':scores.mean(axis=1)})
rank['Balanced']=(rank.Clean+rank.Noisy)/2
rank=rank.sort_values('Equal conditions',ascending=False)
rank.to_csv(out/'ranking.csv',float_format='%.6f')
appendix=[table(rank,r'Complete coverage across 54 held-out conditions. Clean averages 14 conditions and Noisy averages 40. The equal-condition score averages all 54 conditions. Balanced gives each of the two groups half the weight. These exploratory summaries reuse some graphs across conditions.', 'rank')]
main=[]
for ds,label,did in [('REFERENCE','Reference','9624d142d7f6d6f3f1ba5aff'),('HARD_FAMILIES','Hard families','9acf8ebd677608dde3fd9517')]:
    t=s[s.dataset==ds]
    root=base.parent/'benchmark_results'/did
    key=did[:4]
    z=t[t.benchmark.isin(clean)].pivot(index='method',columns='benchmark',values='macro')[clean].sort_values('test',ascending=False)
    appendix.append(table(z,label+r'. Clean validation, test and transfer exact recovery (\%). Larger includes hard graphs and molecules. Dashes indicate unavailable comparisons.',key+'-clean',['Val.','Test','Larger','NCI','Polymer']))
    for bench,split in [('noise_test','test'),('noise_validation','validation')]:
        folder=root/bench
        pairs=pd.read_csv(folder/'pairs.csv.gz')
        vals={}
        for path in sorted(folder.glob('*/results.csv.gz')):
            r=pd.read_csv(path).join(pairs,on='pair')
            assert len(r)==len(pairs) and r.pair.is_unique
            vals[path.parent.name]=100*r.groupby(['level','family','n']).correct.mean().groupby(level=0).mean()
        wide=pd.DataFrame(vals).T[levels].sort_values('1 swap',ascending=False)
        appendix.append(table(wide,label+', '+split+r'. Registered methods, all sizes pooled by family and size before averaging (\%).',key+'-'+split+'-pool'))
        for group in ['frozen pairs','96 vertices','128 vertices','256 vertices']:
            u=t[(t.benchmark==bench)&(t.group==group)]
            frame=grid(u,levels)
            desc='original sizes' if group=='frozen pairs' else group
            appendix.append(table(frame,label+', '+split+', '+desc+r'. Macro exact recovery (\%).',key+'-'+split+'-'+group.split()[0]))
            if split=='test' and group=='frozen pairs':
                main.append(frame.loc[['faq_spectral','faq_convex','faq_10_starts','robust','assignment','proximal_fixed','proximal_initial','proximal']].rename(index=title))
    diag=grid(t[t.benchmark=='diagnostic'],levels[:4])
    appendix.append(table(diag,label+r'. Assignment ablation on validation draw zero at original sizes (\%).',key+'-diagnostic'))
    folder=root/'start_sensitivity'
    pairs=pd.read_csv(folder/'pairs.csv.gz')
    starts={}
    for path in sorted(folder.glob('*/results.csv.gz')):
        r=pd.read_csv(path).join(pairs,on='pair')
        assert not r.duplicated(['pair','start']).any() and len(r)==10*len(pairs)
        starts[path.parent.name]=100*r.groupby(['level','start']).correct.mean()
    for l,level in enumerate(levels):
        a=pd.DataFrame(starts).loc[level].T.sort_values(0,ascending=False)
        appendix.append(table(a,label+', '+level.replace('%',r'\%')+r'. Validation accuracy by start (\%), averaged over pairs. Column 0 uses the frozen start.',key+'-start-'+str(l)))
(out/'appendix.tex').write_text('\n'.join(appendix))
both=pd.concat([v.rename(index=lambda x:p+x) for p,v in zip(['R / ','H / '],main)])
for i in both.index:names[i]=i
(out/'main_tables.tex').write_text(table(both,r'Exact recovery (\%) on original-size test graphs. R denotes Reference and H denotes Hard families. Scores average family--size cells equally. Initial stage retains the pretrained first stage. The no-network control also changes the starting matrices.', 'original',bold=False))
