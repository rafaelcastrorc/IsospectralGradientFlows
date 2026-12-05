"""Verify the wheel and notebook in a fresh restored workspace."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile
from _bootstrap import ROOT, extended


def main():
    with tempfile.TemporaryDirectory(prefix='gi_portable_') as tmp:
        work = Path(tmp)
        install = work / 'installed'
        install.mkdir()
        with zipfile.ZipFile(extended(ROOT / 'dist/notebook_runtime-0.3.5-py3-none-any.whl')) as archive:
            archive.extractall(install)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(install), str(extended(ROOT / '.deps')),
                                                        os.environ.get('PYTHONPATH', ''))))
        subprocess.run([sys.executable, str(ROOT / 'scripts/restore_assets.py'), '--destination', str(work)],
            check=True, env=env, capture_output=True, text=True)
        shutil.copyfile(ROOT / 'gi_experiments.zip', work / 'gi_experiments.zip')
        shutil.copytree(ROOT / 'checkpoints/optimized40k', work / 'checkpoints/optimized40k')
        notebook = json.loads((ROOT / 'Learned_Isospectral_Flows_Research_Template.ipynb').read_text(encoding='utf-8'))
        (work / 'notebook.json').write_text(json.dumps(dict(cells=notebook['cells'], install=str(install))), encoding='utf-8')
        code = '''import pathlib,json
p=json.loads(pathlib.Path('notebook.json').read_text(encoding='utf-8'));nb=p['cells'];space={'__name__':'__main__'}
for i in (2,3,5,7,9,10,12,14,16,18,19,21,23,25,26,28,30,32,34):
 print('CELL',i,flush=True);exec(compile(''.join(nb[i]['source']),f'notebook-cell-{i}','exec'),space)
import gi_methods,notebook_runtime
assert pathlib.Path(gi_methods.__file__).is_relative_to(pathlib.Path(p['install']))
assert notebook_runtime.__version__=='0.3.5'
assert sum(map(len,space['train_pools'].values()))==6428
assert len(space['validation_cases'])==276
for c in nb:
 if c['cell_type']=='code' and 'def integrated_compare' in ''.join(c['source']):exec(''.join(c['source']),space)
from gi_methods.datasets import load_training,load_pairs
train,val,manifest=load_training('data/professor')
assert sum(map(len,train.values()))==6481 and len(val)==292
cases,manifest=load_pairs('data/ood/opc_pairs.pkl');assert len(cases)==1000
from gi_methods.solvers import load_model,Solver
from gi_methods.checkpoints import resolve_checkpoints
names=['optimized_flow_sr','optimized_flow_sre']
weights=resolve_checkpoints(names,None,'checkpoints/optimized40k')
for name in names:
 model=load_model(name,weights[name]['checkpoint'])
 assert sum(v.numel() for v in model.parameters())==16225
print('PORTABLE NOTEBOOK AND ALL ASSET LOADS PASSED',flush=True)
'''
        result = subprocess.run([sys.executable, '-c', code], cwd=work, env=env, text=True, capture_output=True, timeout=90)
        log = ROOT / 'integration_checks/portable_notebook.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(result.stdout + '\nSTDERR\n' + result.stderr, encoding='utf-8')
        print(result.stdout[-3000:])
        if result.returncode:
            print(result.stderr[-3000:])
            raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
