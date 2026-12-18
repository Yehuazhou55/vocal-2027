"""Generalisation check on xAPI-Edu-Data (480 learners, Kalboard 360 LMS).

Four sources: demographic (D), academic context (A), LMS behaviour (B) and
family/attendance (F); target: performance level L < M < H.
Evaluation: stratified 5-fold cross-validation repeated with 5 seeds.
Models: class prior, LR, RF, HGB, an early-fusion MLP and ProFuse-Tab (one
encoder per source, cross-source attention and a reliability gate), plus its
single-source and leave-one-source-out variants.

Usage: python run_xapi.py   (CPU, a few minutes)
"""
import itertools
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from common import DATA, RESULTS, SEEDS, classification_metrics, save_json, set_seed
from models import mlp

OUT = RESULTS / "xapi"
SOURCES = {
    "D": ["gender", "NationalITy", "PlaceofBirth", "Relation"],
    "A": ["StageID", "GradeID", "SectionID", "Topic", "Semester"],
    "B": ["raisedhands", "VisITedResources", "AnnouncementsView", "Discussion"],
    "F": ["ParentAnsweringSurvey", "ParentschoolSatisfaction", "StudentAbsenceDays"],
}
NUMERIC = set(SOURCES["B"])
CLASSES = ["L", "M", "H"]


def load():
    df = pd.read_csv(DATA / "xapi" / "xAPI-Edu-Data.csv")
    y = df.Class.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    blocks, groups = [], {}
    start = 0
    for s, cols in SOURCES.items():
        parts = []
        for c in cols:
            if c in NUMERIC:
                parts.append(df[[c]].astype(float))
            else:
                parts.append(pd.get_dummies(df[c].astype(str), prefix=c, dtype=float))
        b = pd.concat(parts, axis=1)
        groups[s] = list(range(start, start + b.shape[1]))
        start += b.shape[1]
        blocks.append(b)
    X = pd.concat(blocks, axis=1)
    return X.to_numpy(np.float32), y, groups, list(X.columns)


class ProFuseTab(nn.Module):
    def __init__(self, groups, sources, d=32, p=0.3, n_classes=3, gate=True):
        super().__init__()
        self.groups = groups
        self.names = list(groups)
        self.use = [self.names.index(s) for s in sources]
        self.enc = nn.ModuleList([mlp(len(groups[s]), 64, d, p) for s in self.names])
        self.type_emb = nn.Parameter(torch.randn(len(self.names), d) * 0.02)
        self.inter = nn.TransformerEncoderLayer(d, 4, 2 * d, p, batch_first=True,
                                                norm_first=True)
        self.gate_on = gate
        self.gate = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
        self.cls = mlp(d, d, n_classes, p)

    def forward(self, x):
        tok = torch.stack([self.enc[i](x[:, self.groups[s]])
                           for i, s in enumerate(self.names)], 1) + self.type_emb
        tok = tok[:, self.use]
        tok = self.inter(tok)
        if self.gate_on:
            a = torch.softmax(self.gate(tok).squeeze(-1), -1)
        else:
            a = torch.full(tok.shape[:2], 1.0 / tok.shape[1], device=tok.device)
        return self.cls((a.unsqueeze(-1) * tok).sum(1)), a


class EarlyMLP(nn.Module):
    def __init__(self, d_in, p=0.3, n_classes=3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 64), nn.LayerNorm(64), nn.GELU(),
                                 nn.Dropout(p), nn.Linear(64, n_classes))

    def forward(self, x):
        return self.net(x), None


def fit_nn(model, Xtr, ytr, Xva, yva, seed, epochs=300, patience=30):
    set_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr)
    Xv = torch.tensor(Xva)
    best, state, wait = -1, None, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]
            loss = F.cross_entropy(model(Xt[b])[0], yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.softmax(model(Xv)[0], -1).numpy()
        f1 = classification_metrics(pv, yva, risk_classes=None)["macro_f1"]
        if f1 > best:
            best, wait = f1, 0
            state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(state)
    return model


def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    X, y, groups, cols = load()
    num_idx = [cols.index(c) for c in SOURCES["B"]]
    variants = {"profuse": dict(sources="DABF"), "profuse_nogate": dict(sources="DABF", gate=False)}
    variants.update({f"only_{s}": dict(sources=s) for s in "DABF"})
    variants.update({f"drop_{s}": dict(sources="DABF".replace(s, "")) for s in "DABF"})
    methods = ["prior", "lr", "rf", "hgb", "mlp"] + list(variants)
    rows = []
    alphas = []
    t0 = time.time()
    for seed in SEEDS:
        skf = StratifiedKFold(5, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            Xs = X.copy()
            sc = StandardScaler().fit(X[tr][:, num_idx])
            Xs[:, num_idx] = sc.transform(X[:, num_idx])
            tr2, va = train_test_split(tr, test_size=0.15, random_state=seed, stratify=y[tr])
            for m in methods:
                if m == "prior":
                    p = np.tile(np.bincount(y[tr], minlength=3) / len(tr), (len(te), 1))
                elif m == "lr":
                    p = LogisticRegression(max_iter=3000, C=0.5).fit(Xs[tr], y[tr]).predict_proba(Xs[te])
                elif m == "rf":
                    p = RandomForestClassifier(500, random_state=seed, n_jobs=2).fit(
                        X[tr], y[tr]).predict_proba(X[te])
                elif m == "hgb":
                    p = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300,
                                                       random_state=seed).fit(
                        X[tr], y[tr]).predict_proba(X[te])
                else:
                    model = EarlyMLP(X.shape[1]) if m == "mlp" else ProFuseTab(groups, **variants[m])
                    model = fit_nn(model, Xs[tr2], y[tr2], Xs[va], y[va], seed)
                    with torch.no_grad():
                        lg, a = model(torch.tensor(Xs[te]))
                    p = torch.softmax(lg, -1).numpy()
                    if m == "profuse":
                        alphas.append(np.column_stack([a.numpy(), y[te]]))
                r = classification_metrics(p, y[te], risk_classes=(0,))
                r.update(method=m, seed=seed, fold=fold)
                rows.append(r)
        print(f"seed {seed} done ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "xapi_folds.csv", index=False)
    np.save(OUT / "xapi_profuse_alpha.npy", np.concatenate(alphas))
    summ = df.groupby("method")[["acc", "macro_f1", "qwk", "auc_risk", "ece"]].agg(["mean", "std"])
    print(summ.round(4))
    save_json({"n": int(len(y)), "classes": np.bincount(y).tolist(),
               "n_features": {s: len(g) for s, g in groups.items()}}, OUT / "xapi_stats.json")


if __name__ == "__main__":
    main()
