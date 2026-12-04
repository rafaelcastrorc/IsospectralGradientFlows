"""Load template Sections 1-6, the spectral score model, the reference data and checkpoints."""
import json
import linecache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO = ROOT / "upstream/P1_Isospectral_Gradient_Flows-main"
SPECTRAL_MODEL_REPO = ROOT / "upstream/P1_Isospectral_Gradient_Flows-oscar-spectral-model"
DATA_DIR = ROOT / "upstream/data/gi_experiments/datasets/9624d142d7f6d6f3f1ba5aff"
LEARNED_FLOW_CKPT = DATA_DIR / "learned_flow/35363363223f0cd31fec248f/best.pt"
SCORE_ONLY_CKPT = DATA_DIR / "score_only/19af3c98da663e606c9ad4f7/best.pt"
SPECTRAL_MODEL_CKPT = SPECTRAL_MODEL_REPO / "spectral_score_best.pt"


def _run_cell(text, name, namespace):
    linecache.cache[name] = (len(text), None, text.splitlines(True), name)
    exec(compile(text, name, "exec"), namespace)


def _notebook_cells(path):
    return json.load(open(path))["cells"]


def load(sections=range(1, 7)):
    """Execute template Sections 1-6 and the spectral score model cell; return the namespace."""
    ns = {"__name__": "template_ns"}
    section = 0
    for index, cell in enumerate(_notebook_cells(MAIN_REPO / "Learned_Isospectral_Flows_Research_Template.ipynb")):
        text = "".join(cell["source"])
        if cell["cell_type"] == "markdown" and text.startswith("## "):
            section = int(text[3:].split(".")[0])
        elif cell["cell_type"] == "code" and section in sections:
            _run_cell(text, f"<template cell {index}>", ns)

    for index, cell in enumerate(_notebook_cells(SPECTRAL_MODEL_REPO / "Spectral_Score_Model.ipynb")):
        text = "".join(cell["source"])
        if cell["cell_type"] == "code" and "class SpectralScoreNetwork" in text:
            _run_cell(text, f"<spectral model cell {index}>", ns)
    return ns


def load_data():
    import pickle
    return pickle.load(open(DATA_DIR / "data.pkl", "rb"))


def load_models(ns, device="cpu"):
    import torch

    def weights(model, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        return model.to(device).eval()

    return {
        "learned flow + recovery": weights(ns["ReferenceLearnedFlow"](), LEARNED_FLOW_CKPT),
        "recovery only": weights(ns["ReferenceScoreNetwork"](), SCORE_ONLY_CKPT),
        "spectral score model": weights(ns["SpectralScoreNetwork"](seed=0), SPECTRAL_MODEL_CKPT),
    }
