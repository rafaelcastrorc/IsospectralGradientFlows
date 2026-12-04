"""Evaluate the trained models, spectral matching and nauty on the clean test pairs with the template evaluation."""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(Path(__file__).resolve().parents[1] / "work")

import template

ns = template.load()
pd, torch = ns["pd"], ns["torch"]
DEVICE = torch.device("cpu")
data = template.load_data()
test_cases = data["test_cases"]
print(f"validation pairs: {len(data['validation_cases'])}, test pairs: {len(test_cases)}", flush=True)

models = template.load_models(ns, DEVICE)
rows, times = {}, {}
for name, model in models.items():
    t = time.time()
    rows[name] = ns["evaluate_model"](model, test_cases, DEVICE)
    times[name] = time.time() - t
    print(f"{name}: {rows[name].correct.mean():.4f} ({time.time() - t:.0f}s)", flush=True)
for name, solver in (("spectral matching", ns["spectral_match"]), ("nauty", ns["nauty_match"])):
    t = time.time()
    rows[name] = ns["evaluate_solver"](solver, test_cases, name=name)
    times[name] = time.time() - t
    print(f"{name}: {rows[name].correct.mean():.4f} ({time.time() - t:.0f}s)", flush=True)

table = pd.DataFrame({n: r.groupby("family").correct.mean() for n, r in rows.items()})
table.loc["overall"] = [r.correct.mean() for r in rows.values()]
table.loc["macro (family x size)"] = [ns["validation_score"](r) for r in rows.values()]
table = (100 * table).round(1)
table.loc["correct pairs"] = [r.correct.sum() for r in rows.values()]
pd.set_option("display.width", 200)
print(table.to_string())
out = Path("../results"); out.mkdir(exist_ok=True)
table.to_csv(out / "clean_test_reproduction.csv")
pd.concat([r.assign(method=n) for n, r in rows.items()]).to_csv(out / "clean_test_rows.csv", index=False)
