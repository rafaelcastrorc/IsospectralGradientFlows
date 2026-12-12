"""Regenerate the original notebook from the per-pair registry and validation logs."""
import json
import pprint
from pathlib import Path
import pandas as pd
from graph_matching.benchmarks.reports import recorded_results_markdown, TRIAL_NAMES
from graph_matching.data.datasets import FrozenDataset

root=Path(__file__).resolve().parent
repo=root.parent
file=repo/'Learned_Isospectral_Flows_Research_Template.ipynb'
nb=json.loads(file.read_text())
cells=[c for c in nb['cells'] if not c['id'].startswith('flow-trials-')]
def source(c):return ''.join(c['source'])
def put(c,text):c['source']=text.splitlines(keepends=True)
def cell(name,text,code=False):
    obj=dict(id='flow-trials-'+name,cell_type='code' if code else 'markdown',metadata={})
    if code:obj.update(outputs=[],execution_count=None)
    put(obj,text)
    return obj

def table(columns,rows):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [columns,['---']*len(columns),*rows])

datasets=[('Reference dataset',FrozenDataset.REFERENCE),('Hard-families dataset',FrozenDataset.HARD_FAMILIES)]
benches=['larger_hard_graphs_and_molecules','nci_molecule_pairs','polymer_chain_pairs']
render=recorded_results_markdown(repo/'benchmark_results',datasets,benches)
for i,key in [(39,'validation'),(40,'test'),(45,'transfer'),(63,'noise_validation'),(64,'noise_test'),(69,'start_sensitivity')]:
    head=source(cells[i]).split('#### Reference dataset')[0].rstrip()
    head=head.replace('with Hungarian recovery','with each method’s documented decoder')
    put(cells[i],head+'\n\n'+render[key])
if 'Proximal Coset was strongest' not in source(cells[0]):
    put(cells[0],source(cells[0]).replace('Every reference model', '''**December 12 results.** Proximal Coset was strongest at one swap, 2% and 5% on the original test sizes in both datasets. On Hard-families at 5%, it recovered 52.36% versus 38.83% for convex FAQ. The same architecture with its new stage untrained reached 49.93%. At 256 vertices and 5%, recovery fell to 4.31% versus 40.00% for convex FAQ. Sections 12.6 and 12.7 separate what the update rule, training and search contributed.

Every reference model''',1))
put(cells[0],source(cells[0]).replace('was strongest at one swap','was strongest among the selected models and archived baselines at one swap'))
put(cells[2],source(cells[2]).replace('0.4.4','0.4.5'))
# The frozen trial identities are generated from the archive, separately from live reference models.
identities={}
selection=[]
names={'assignment':'assignment_flow','robust':'robust_cayley_flow','quadratic':'quadratic_cayley_flow'}
for title,d in datasets:
    identities[d.value]={}
    for kind,name in names.items():
        folder=repo/'benchmark_results'/d
        info=json.loads((folder/'test'/name/'record.json').read_text())
        identity=info['identity']
        identities[d.value][name]=identity
        for f in folder.glob('*/'+name+'/record.json'):
            assert json.loads(f.read_text())['identity']==dict(identity,starts=10 if f.parent.parent.name=='start_sensitivity' else 1)
        history=[line.split() for line in (root/(kind+str(list(FrozenDataset).index(d))+'.log')).read_text().splitlines() if line.startswith('validation ')]
        assert len(history)==6 and int(max(history,key=lambda v:float(v[-2]))[1])==identity['step']
        selection.append([title,TRIAL_NAMES[name],identity['step'],*[f'{100*float(line[-2]):.2f}' for line in history]])
    for name in sorted(set(TRIAL_NAMES)-set(names.values())):
        identities[d.value][name]=json.loads((repo/'benchmark_results'/d/'test'/name/'record.json').read_text())['identity']
intro=cell('intro','''## 3.6. Matching after edge changes

How much of the recovery comes from spectral information, the update rule and the learned correction? All three trials compute spectral scores even when the two spectra differ. The original spectral two-start row keeps its historical check. All trial models see only the observed graph at inference.

**Robust Cayley Flow** evolves two orthogonal starts for 45 steps. A pseudo-Huber penalty limits the effect of large entries of the residual `AT − TB`. **Cayley Flow, quadratic control** uses the original quadratic force. Both start from round 1, use the same spectral prior and paired training batches, and keep the rounded candidate with fewer observed edge disagreements.

**Assignment Flow** updates soft assignment logits for eight steps. A small network adds a correction to neighborhood agreement using the spectral prior, assignment uncertainty and current mismatch. It ignores the initial orthogonal matrix. Repeating its evaluation across starts checks invariance. The outputs are deterministic correspondences and do not measure sampling diversity.

See [the equations and design notes](docs/learned_flows.md). Sections 10 and 12 include both datasets. The additional controls in Section 12.6 use the original test sizes separately from the size extrapolation benchmark.''')
config=cell('run','''from graph_matching.models.assignment_flow import AssignmentFlow
from graph_matching.models.robust_cayley import RobustCayleyFlow

# Run from a checkout with the frozen archives, noise_pairs and trained_weights.
# Leave this off to read the verified archived results throughout this notebook.
RETRAIN_NOISE_TRIALS = False
if RETRAIN_NOISE_TRIALS:
    subprocess.run([sys.executable, "flow_trials/reproduce.py", "runs/new_noise_trials"], check=True)
    subprocess.run(["bash", "flow_trials/reproduce_cosets.sh", "runs/new_coset_trials"], check=True)''',True)
training=cell('selection','''### 9.1. Selection on noisy validation pairs

Robust Cayley, Assignment and the quadratic control each received 5,000 Adam updates per dataset. The training mixture uses 40% clean inputs and 20% each with one swap, 2% or 5% corruption. The models see the corrupted input and use clean labels for supervised loss, including determinant supervision. The two Cayley trials start at a learning rate of 0.0001 and Assignment starts at 0.001. All use cosine decay, gradient clipping at 1 and paired batch sampling seed 20261212.

We selected the earliest maximum mean of the four validation macro accuracies, using draw 0 at the original sizes. The table shows percentages at each checkpoint. Step zero means the initial model. The full noise tables also include additional draws, larger sizes and heavier corruption. Training and evaluation ran in parallel on a shared A100 and the notebook loads the combined records. Timings include contention and cannot establish a speed advantage.

'''+table(['Dataset','Model','Selected update','0','1,000','2,000','3,000','4,000','5,000'],selection))
registry=cell('registry','''# Expected checkpoint and source digests for the recorded trials.
NOISE_TRIAL_IDENTITIES = '''+pprint.pformat(identities,width=115),True)
s=source(cells[38])
if 'trial_ids =' not in s:
    s=s.replace('    devices = sorted({record["backend"]', '''    trial_ids = NOISE_TRIAL_IDENTITIES.get(str(context["dataset_id"])[:24], {})
    if trial_ids and not STORE_BENCHMARK_RESULTS and not QUICK_CHECK:
        count = max(context["start_sensitivity"]["start_budgets"]) if "start_sensitivity" in context else 1
        expected_trials = {}
        for name, identity in trial_ids.items():
            if name in {"individualization_only","individualizing_coset_flow","coset_projected_flow"} and "noise_benchmark" in context:
                continue
            if name == "proximal_coset_flow" and "start_sensitivity" in context:
                continue
            expected_trials[name] = dict(identity, starts=count)
        trial_rows, _, _, trial_records = load_method_results(
            folder, stored_pairs_identity(context), expected_trials)
        rows = pd.concat([rows, trial_rows], ignore_index=True)
        records.update(trial_records)
    devices = sorted({record["backend"]''')
put(cells[38],s)
summary=pd.read_csv(root/'summary.csv')
def compare(bench,methods,levels):
    rows=[]
    for title,d in datasets:
        sub=summary[(summary.dataset==d.name)&(summary.benchmark==bench)&(summary.group=='frozen pairs')]
        for method,label in methods.items():
            series=sub[sub.method==method].set_index('level').macro
            rows.append([title,label,*[f'{series[x]:.2f}' for x in levels]])
    return table(['Dataset','Method',*levels],rows)
levels=['clean','1 swap','2%','5%']
controls=cell('diagnostics','''### 12.6. What does learning add?

**Validation at the original sizes.** The same bounded spectral logits initialize all four variants. The support-only version uses eight steps of neighborhood agreement without a learned correction. The one-step variant uses the selected eight-step weights for a single full update. All columns give family–size macro exact recovery in percent on draw 0.

'''+compare('diagnostic',{'assignment_prior':'Initial logits','assignment_support':'Support only','assignment_one':'One learned step','assignment':'Eight learned steps'},levels)+'''

**Held-out test at the original sizes.** Each noisy level pools three draws. The first two rows per dataset reuse the earlier spectral experiment. The frozen two-start model and retrained quadratic model both keep the spectral input and pick the better observed match. The quadratic control selected the initial weights on Reference and update 5,000 on Hard-families. Both Robust runs selected update 5,000. Compare the final-update controls in the detailed summaries to hold training duration fixed. The nonlearned support row isolates the value of adding the learned correction.

'''+compare('noise_test',{'prior_only':'Spectral scores alone','enhanced_frozen':'Enhanced two-start, frozen','quadratic':'Quadratic, selected','robust':'Robust Cayley','assignment_support':'Support only','assignment':'Assignment','faq_spectral':'Spectral FAQ','faq_convex':'Convex FAQ','nauty':'nauty'},levels+['10%','20%'])+'''

[Paired differences](flow_trials/paired.csv) include approximate 95% intervals from 2,000 Gaussian multiplier draws clustered by graph. These intervals condition on one training run. [Detailed summaries](flow_trials/summary.csv) separate original sizes, 96, 128 and 256 vertices. The archived comparisons use different hardware, so small numerical differences can arise even for identical inputs.''')
extra=cell('cosets','''### 12.7. Coset refinement and search

All three models start from the saved two-start flow. We froze that flow and trained each new refinement stage for 2,000 updates, checking validation at initialization and every 500 updates. The projection model uses clean training pairs. The proximal model corrupts half of the training inputs in expectation, choosing one swap, 2%, 5% or 10%. Its spectral input uses the same ungated alignment at tolerance 1e-7 when the spectra differ. The supervised targets stay clean.

**Clean matching.** Coset Projected refines the orthogonal matrix within the exact alignment constraint. Validation retained its initial stage for both datasets. The final-update row checks whether training changed test performance. Individualizing reuses the selected weights and adds a bounded search. The index-order row keeps the decoder but turns off learned search ordering. Search alone removes the model entirely. The numbers below are held-out macro exact recovery percentages.

'''+table(['Dataset','Method','Macro %','Exact','Pairs'],[
    [title,label,f'{g.macro:.2f}',int(g.exact),int(g.pairs)]
    for title,d in datasets
    for method,label in [('coset','Coset Projected, selected'),('coset_last','Coset Projected, update 2,000'),
                         ('individual32','Individualizing, 32 states'),('individual256','Individualizing, 256 states'),
                         ('individual_index','Index order, 256 states'),('search_only','Search alone, 256 states'),
                         ('proximal','Proximal Coset'),('nauty','nauty')]
    for g in summary[(summary.dataset==d.name)&(summary.benchmark=='test')&(summary.method==method)].itertuples()
])+'''

**Transfer.** Each row uses the clean pairs with known matches. Entries give macro exact recovery percentages.

'''+table(['Dataset','Method','Larger hard graphs and molecules','NCI','Polymer'],[
    [title,label,*[f'{vals["transfer_"+v]:.2f}' for v in benches]]
    for title,d in datasets
    for method,label in [('coset','Coset Projected'),('individual256','Individualizing, 256 states'),
                         ('search_only','Search alone, 256 states'),('proximal','Proximal Coset')]
    for vals in [summary[(summary.dataset==d.name)&(summary.method==method)&summary.benchmark.str.startswith('transfer_')].set_index('benchmark').macro]
])+'''

**Noise at the original test sizes.** Proximal Coset softens the alignment constraint and adds a doubly stochastic track. Its decoder compares candidates by observed disagreements. The fixed row removes all networks, initializes the orthogonal track from spectral scores and the frozen random matrix, and keeps the default projection settings and decoder. The initial row already has both tracks, the same decoder and the frozen first stage. The difference between initial and selected rows estimates what training the new stage adds. We selected update 500 for Reference and 1,000 for Hard-families. Results are macro exact recovery percentages over the three noisy draws and one clean copy.

'''+compare('noise_test',{'proximal_fixed':'Proximal, no networks','proximal_initial':'Proximal, initial','proximal':'Proximal, selected','proximal_last':'Proximal, update 2,000','assignment':'Assignment','robust':'Robust Cayley','faq_spectral':'Spectral FAQ','faq_convex':'Convex FAQ','faq_10_starts':'FAQ, 10 starts'},levels+['10%','20%'])+'''

**Size extrapolation.** The following table isolates Proximal Coset on larger held-out graphs, with identical corruption levels. The [summary file](flow_trials/summary.csv) also contains separate validation results and baselines at each size.

'''+table(['Dataset','Vertices','clean','1 swap','2%','5%','10%','20%'],[
    [title,size,*[f'{vals[v]:.2f}' for v in levels+['10%','20%']]]
    for title,d in datasets for size in [96,128,256]
    for vals in [summary[(summary.dataset==d.name)&(summary.method=='proximal')&(summary.benchmark=='noise_test')&(summary.group==f'{size} vertices')].set_index('level').macro]
])+'''

**Interpretation.** On the original Hard-families test at 5%, training the new stage contributes 2.43 percentage points over initialization. The paired 95% interval is approximately 0.67 to 4.21 points. Most of the gain over convex FAQ is already present before that training. Search alone solves all 1,318 clean hard pairs at the 256-state budget. The learned ordering misses one. These results support testing whether learned updates help on new graph distributions and at matched compute budgets. They do not demonstrate learning a distribution over discrete solutions.

The two exact-constraint variants were evaluated on clean matching and transfer. Proximal was also evaluated on noisy and larger pairs with the frozen start. The ten-start study above covers the first three trials only. [Runnable sources and design notes](flow_trials/new_models/README.md) describe the supplied CPU prototypes. The tables here use the Lambda runs.''')

ranking=pd.read_csv(root/'icml'/'ranking.csv')
overview=cell('overview',"""### 12.8. Overall comparison across held-out conditions

Each training setting contributes seven clean conditions (original test, three transfers and three additional sizes) and twenty noisy conditions (five corruption levels at four size groups). The ranking includes all methods with complete coverage. The equal-condition score averages all 54 macro accuracies. Balanced gives half the weight to each of the clean and noisy groups. All entries are percentages.

The 1,302 Reference test pairs also appear among the 1,318 Hard-families test pairs. Transfer inputs are shared. These are related comparisons. The table does not measure inference speed or variation across training seeds.

"""+table(['Method','Clean','Noisy','Equal conditions','Balanced'],[
    [name.replace('_',' '),*[f'{v:.2f}' for v in values]]
    for name,*values in ranking.itertuples(index=False,name=None)]))
for i,added in [(70,[controls,extra,overview]),(37,[training,registry]),(19,[intro,config])]:
    cells[i:i]=added
nb['cells']=cells
for c in cells:
    if c['cell_type']=='code':compile(source(c),c['id'],'exec')
file.write_text(json.dumps(nb,indent=2,ensure_ascii=False)+'\n')
