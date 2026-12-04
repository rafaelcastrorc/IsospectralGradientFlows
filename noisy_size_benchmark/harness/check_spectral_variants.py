"""Evaluate the spectral score model on the clean test pairs with alternative eigensolvers and tolerances."""
import inspect
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(Path(__file__).resolve().parents[1] / "work")

import scipy.linalg
import template

ns = template.load()
np, pd, torch = ns["np"], ns["pd"], ns["torch"]
DEVICE = torch.device("cpu")
test_cases = template.load_data()["test_cases"]
model = template.load_models(ns, DEVICE)["spectral score model"]
SOURCE = inspect.getsource(ns["spectral_seed"])


def torch_eigh(M):
    w, v = torch.linalg.eigh(torch.as_tensor(M, dtype=torch.float64))
    return w.numpy(), v.numpy()


def jittered_eigh(M, scale=1e-12, rng=np.random.default_rng(0)):
    E = rng.standard_normal(M.shape) * scale
    return np.linalg.eigh(M + (E + E.T) / 2)


VARIANTS = {
    "numpy eigh, tol 1e-5": (np.linalg.eigh, 1e-5),
    "scipy eigh evr": (lambda M: scipy.linalg.eigh(M, driver="evr"), 1e-5),
    "scipy eigh evd": (lambda M: scipy.linalg.eigh(M, driver="evd"), 1e-5),
    "scipy eigh ev": (lambda M: scipy.linalg.eigh(M, driver="ev"), 1e-5),
    "torch eigh": (torch_eigh, 1e-5),
    "numpy eigh, jitter 1e-12": (jittered_eigh, 1e-5),
    "numpy eigh, tol 1e-4": (np.linalg.eigh, 1e-4),
    "numpy eigh, tol 1e-6": (np.linalg.eigh, 1e-6),
}


def make_seed(eigh, tolerance):
    scope = dict(ns, EIGH=eigh)
    exec(SOURCE.replace("np.linalg.eigh", "EIGH").replace("tolerance=1e-5", f"tolerance={tolerance}"), scope)
    return scope["spectral_seed"]


original = ns["spectral_seed"]
rows = {}
for name, (eigh, tolerance) in VARIANTS.items():
    ns["spectral_seed"] = make_seed(eigh, tolerance)
    rows[name] = ns["evaluate_model"](model, test_cases, DEVICE).set_index("case_id")
    print(f"{name}: {int(rows[name].correct.sum())}/{len(rows[name])}", flush=True)
ns["spectral_seed"] = original

correct = pd.DataFrame({name: r.correct for name, r in rows.items()})
family = rows["numpy eigh, tol 1e-5"].family
summary = pd.DataFrame({name: correct[name].groupby(family).sum() for name in correct})
summary.loc["total"] = correct.sum()
pd.set_option("display.width", 250)
print(summary.to_string())

unstable = correct[correct.nunique(axis=1) > 1]
print(f"\npairs whose result changes across variants: {len(unstable)}")
print(unstable.assign(family=family[unstable.index]).groupby("family").size().to_string())
print(f"pairs failed by every variant: {int((~correct.any(axis=1)).sum())}")
summary.to_csv("../results/spectral_model_eigensolver_variants.csv")
correct.assign(family=family).to_csv("../results/spectral_model_eigensolver_variants_rows.csv")
