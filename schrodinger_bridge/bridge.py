"""Run a Schrodinger-bridge sampler through the shared benchmark interface, model(A, B, T0) -> scores."""
import hashlib
import json
import linecache
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

MODEL_DIR = Path(__file__).resolve().parent / "model"
NOTEBOOK = MODEL_DIR / "Schrodinger_Bridge_On.ipynb"
CHECKPOINT = MODEL_DIR / "sbgi_On_out/sbgi_On_ckpt.pt"  # where the notebook saves and resumes training
# Text that identifies the notebook cells with the settings, the O(n) tools, the network and the sampler.
CELLS = ("D_MODEL = ", "def so_log(", "class GroupBridgeNet(", "def run_bridge(")


def load_notebook(path=NOTEBOOK):
    """Execute the notebook cells that define the network and the sampler; return their namespace."""
    ns = dict(__name__="bridge_notebook", math=math, np=np, torch=torch, nn=nn, F=F,
              linear_sum_assignment=linear_sum_assignment, DEVICE=torch.device("cpu"))
    found = []
    for index, cell in enumerate(json.load(open(path))["cells"]):
        text = "".join(cell["source"])
        if cell["cell_type"] == "code" and any(key in text for key in CELLS):
            name = f"<bridge notebook cell {index}>"
            linecache.cache[name] = (len(text), None, text.splitlines(True), name)
            exec(compile(text, name, "exec"), ns)
            found += [key for key in CELLS if key in text]
    assert sorted(found) == sorted(CELLS), f"expected one cell for each of {CELLS}, found {found}"
    return ns


def load_sampler(notebook=NOTEBOOK, checkpoint=CHECKPOINT):
    """Return sample(A, B, T0, steps) -> scores, using the trained weights.

    A, B: [n, n] adjacency matrices divided by their spectral radius, with A = P B P^T. (A > 0) is the binary graph.
    T0: [n, n] random orthogonal start. Ignore it if the bridge draws its own start.
    steps: number of bridge steps.
    scores: [n, n]; a larger scores[i, j] means vertex i of A is more likely vertex j of B.
    One call is one try. The benchmark does the rounding, the repeated tries and the choice of the best try.
    """
    ns = load_notebook(notebook)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    settings = {key: ns[key] for key in saved["cfg"]}
    assert settings == saved["cfg"], f"notebook settings {settings} differ from the checkpoint's {saved['cfg']}"
    network = ns["GroupBridgeNet"]()
    network.load_state_dict(saved["ema"])  # the notebook evaluates the moving-average weights
    network.eval()

    def sample(A, B, T0, steps):
        # run_bridge draws its own Haar start and step noise from torch's generator, which BridgeModel seeds from T0.
        A, B = ((X > 0).to(torch.float32)[None] for X in (A, B))
        Q, _, _ = ns["run_bridge"](network, A, B, n_steps=steps)
        return (Q[0] ** 2).to(T0.dtype)  # the notebook rounds Q o Q: the bridge ends at a permutation up to signs

    return sample


def placeholder_sampler(A, B, T0, steps):
    """Untrained sampler for testing the pipeline."""
    X = T0
    for _ in range(steps):
        X = A @ X @ B + 0.1 * torch.randn_like(X)
    return X


class BridgeModel(nn.Module):
    """Call the sampler one pair at a time, with torch's random seed taken from T0.

    The benchmark creates a new try by changing T0. Seeding from T0 makes each try different even if the sampler
    ignores T0, and makes results reproducible and independent of the batch size.
    """

    def __init__(self, sample, steps):
        super().__init__()
        self.sample, self.steps = sample, steps
        self.register_buffer("_dtype_anchor", torch.empty(0))  # the benchmark reads the input dtype from here

    def forward(self, A, B, T0):
        scores = []
        with torch.random.fork_rng():
            for a, b, t in zip(A, B, T0):
                digest = hashlib.sha256(t.cpu().numpy().tobytes()).digest()
                torch.manual_seed(int.from_bytes(digest[:8], "little") >> 1)
                scores.append(self.sample(a, b, t, self.steps))
        return torch.stack(scores)


def build(steps=(1, 50), placeholder=False):
    """Benchmark registry {name: ("model", model)} with one entry per number of bridge steps."""
    sample = placeholder_sampler if placeholder else load_sampler()
    prefix = "placeholder" if placeholder else "Schrodinger bridge"
    # No ", " in names: the benchmark uses it to append the number of starts.
    return {f"{prefix} {k} step{'s' if k > 1 else ''}": ("model", BridgeModel(sample, k).eval()) for k in steps}


def with_faq(registry, ns):
    """One FAQ run after each bridge, started from its scores as for the benchmark's other models + FAQ.

    check_faq_start.py compares other starts on validation; none is clearly better.
    """
    import methods  # from ../noisy_size_benchmark/harness, which every script here puts on the path
    return {f"{name} + FAQ": ("model", methods.FAQRefinement(model, ns)) for name, (_, model) in registry.items()}
