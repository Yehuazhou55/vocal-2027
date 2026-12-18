"""Shared paths, seeding and evaluation metrics for all experiments."""
import json
import os
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
FIGS = ROOT.parent / "paper" / "figs"
TABLES = ROOT.parent / "paper" / "tables"
for _d in (CACHE, RESULTS):
    _d.mkdir(exist_ok=True)

OULAD_CLASSES = ["Withdrawn", "Fail", "Pass", "Distinction"]   # ordinal order
CUTOFF_WEEKS = [4, 8, 12, 16, 20, 25]
SEEDS = [0, 1, 2, 3, 4]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ece_score(prob, y, n_bins=15):
    """Expected calibration error of the top-label confidence."""
    conf = prob.max(1)
    pred = prob.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(ece)


def classification_metrics(prob, y, risk_classes=(0, 1)):
    """Metrics for ordinal multi-class competency prediction.

    prob: (N, C) class probabilities, y: (N,) integer labels.
    risk_classes: classes merged into the binary 'at-risk' target.
    """
    pred = prob.argmax(1)
    out = {
        "acc": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "qwk": cohen_kappa_score(y, pred, weights="quadratic"),
        "ece": ece_score(prob, y),
        "per_class_f1": f1_score(y, pred, average=None,
                                 labels=list(range(prob.shape[1]))).tolist(),
    }
    if risk_classes is not None:
        risk = np.isin(y, risk_classes).astype(int)
        if 0 < risk.sum() < len(risk):
            out["auc_risk"] = roc_auc_score(risk, prob[:, list(risk_classes)].sum(1))
    return {k: (float(v) if not isinstance(v, list) else v) for k, v in out.items()}


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def get_device(name="auto"):
    import torch
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def n_threads():
    return int(os.environ.get("N_THREADS", min(8, os.cpu_count() or 1)))
