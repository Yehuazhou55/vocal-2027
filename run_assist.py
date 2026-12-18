"""Skill-level competency assessment on ASSISTments 2009-2010 (skill builder).

Each interaction carries three sources of evidence:
  P  performance : skill id and correctness
  B  behaviour   : log response time, attempts, hints, bottom-out hint, first action
  C  context     : answer type, original vs scaffolding item, tutor mode, opportunity
A model reads the history up to step t and predicts whether step t+1 is answered
correctly, given the skill (and, when C is used, the context) of step t+1, which
are known before the learner responds. Behaviour of step t+1 is never an input.

Models: per-skill mean, PFA (logistic regression on per-skill success/failure
counts), DKT (P only), concatenation fusion (P+B+C), and ProFuse-KT, which fuses
the per-step source tokens with a learned reliability gate before the LSTM;
plus the ablations P+B and P+C of ProFuse-KT.

Preprocessing of the original (uncorrected) release: one row per order_id (the
release repeats a response once per tagged skill; the first skill is kept), rows
without a skill removed, learners with fewer than 5 responses removed, sequences
cut into windows of 200. Learners are split 80/20 per seed; 10% of the training
learners are used for early stopping.

Usage: python run_assist.py [--seeds 0 1 2 3 4] [--models dkt profuse_kt] [--epochs 30]
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mean_squared_error, roc_auc_score
from scipy.stats import spearmanr

from common import CACHE, DATA, RESULTS, SEEDS, get_device, save_json, set_seed

OUT = RESULTS / "assist"
WIN = 200
MODELS = ["skill_mean", "pfa", "dkt", "concat_kt", "pb_kt", "pc_kt", "profuse_kt"]
SRC_OF = {"dkt": "P", "concat_kt": "PBC", "pb_kt": "PB", "pc_kt": "PC", "profuse_kt": "PBC"}


# --------------------------------------------------------------------------- data
def load(multiskill=False):
    """multiskill=False: one row per response (first tagged skill kept).
    multiskill=True: one row per (response, skill); the repeated copies of a
    response are flagged in `dup` and are never used as prediction targets, so
    a response cannot be predicted from its own copy."""
    cache = CACHE / ("assist_multiskill.npz" if multiskill else "assist.npz")
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    d = pd.read_csv(DATA / "assistments" / "skill_builder_data.csv",
                    encoding="latin-1", low_memory=False)
    n_raw = len(d)
    if multiskill:
        d = d.sort_values(["order_id", "skill_id"]).drop_duplicates(["order_id", "skill_id"])
    else:
        d = d.sort_values("order_id").drop_duplicates("order_id")
    n_dedup = len(d)
    d = d[d.skill_id.notna()]
    n_skill = len(d)
    cnt = d.groupby("user_id").order_id.transform("size")
    d = d[cnt >= 5].copy()
    skills = np.sort(d.skill_id.unique())
    sk = {s: i for i, s in enumerate(skills)}
    names = d.drop_duplicates("skill_id").set_index("skill_id").skill_name
    d["skill"] = d.skill_id.map(sk)
    ms = d.ms_first_response.clip(0, 600000) / 1000.0
    beh = np.stack([
        np.log1p(ms), np.log1p(d.attempt_count.clip(0, 20)),
        np.log1p(d.hint_count.clip(0, 10)), d.bottom_hint.fillna(0),
        d.first_action == 0, d.first_action == 1, d.first_action == 2,
    ], 1).astype(np.float32)
    ctx = np.stack([
        d.answer_type == "algebra", d.answer_type == "choose_1",
        d.answer_type == "fill_in_1", d.answer_type.isin(["choose_n", "open_response"]),
        d.original == 1, d.tutor_mode == "test", np.log1p(d.opportunity) / 8.0,
    ], 1).astype(np.float32)
    oid = d.order_id.to_numpy()
    dup = np.r_[False, oid[1:] == oid[:-1]]
    out = dict(user=d.user_id.to_numpy(), skill=d.skill.to_numpy(np.int64),
               correct=d.correct.to_numpy(np.int64), beh=beh, ctx=ctx, dup=dup,
               skill_names=np.array([str(names[s]) for s in skills]),
               counts=np.array([n_raw, n_dedup, n_skill, len(d)]))
    np.savez_compressed(cache, **out)
    return out


def windows(D, users):
    """Cut each learner's sequence into windows of WIN steps."""
    seqs = []
    for u in users:
        ix = D["by_user"][u]
        for s in range(0, len(ix), WIN):
            w = ix[s:s + WIN]
            if len(w) >= 2:
                seqs.append(w)
    return seqs


def batchify(D, seqs, dev):
    L = max(len(s) for s in seqs)
    B = len(seqs)
    sk = np.zeros((B, L), np.int64); co = np.zeros((B, L), np.int64)
    be = np.zeros((B, L, D["beh"].shape[1]), np.float32)
    cx = np.zeros((B, L, D["ctx"].shape[1]), np.float32)
    m = np.zeros((B, L), bool)
    for i, s in enumerate(seqs):
        n = len(s)
        sk[i, :n] = D["skill"][s]; co[i, :n] = D["correct"][s]
        be[i, :n] = D["beh_n"][s]; cx[i, :n] = D["ctx"][s]
        # target mask: repeated copies of a response (multi-skill mode) are never targets
        m[i, :n] = ~D["dup"][s] if "dup" in D else True
    t = lambda a: torch.as_tensor(a, device=dev)
    return t(sk), t(co), t(be), t(cx), t(m)


# -------------------------------------------------------------------------- models
class KT(nn.Module):
    def __init__(self, n_skill, f_beh, f_ctx, sources="PBC", fusion="gate", d=128, p=0.2):
        super().__init__()
        self.src, self.fusion = sources, fusion
        self.inter = nn.Embedding(2 * n_skill, d)
        self.qskill = nn.Embedding(n_skill, d)
        if "B" in sources:
            self.beh = nn.Sequential(nn.Linear(f_beh + 1, d), nn.GELU(), nn.Linear(d, d))
        if "C" in sources:
            self.ctx = nn.Sequential(nn.Linear(f_ctx, d), nn.GELU(), nn.Linear(d, d))
            self.qctx = nn.Linear(f_ctx, d)
        n_tok = len(sources)
        if fusion == "gate":
            self.gate = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
            self.type_emb = nn.Parameter(torch.randn(n_tok, d) * 0.02)
            d_in = d
        else:
            d_in = n_tok * d
        self.lstm = nn.LSTM(d_in, d, batch_first=True)
        self.drop = nn.Dropout(p)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, 1))

    def tokens(self, sk, co, be, cx):
        toks = [self.inter(2 * sk + co)]
        if "B" in self.src:   # correctness is appended so behaviour is read in context
            toks.append(self.beh(torch.cat([be, co.unsqueeze(-1).float()], -1)))
        if "C" in self.src:
            toks.append(self.ctx(cx))
        return torch.stack(toks, 2)                          # (B,L,S,d)

    def forward(self, sk, co, be, cx):
        tok = self.tokens(sk, co, be, cx)
        if self.fusion == "gate":
            tok = tok + self.type_emb
            alpha = torch.softmax(self.gate(tok).squeeze(-1), -1)   # (B,L,S)
            x = (alpha.unsqueeze(-1) * tok).sum(2)
        else:
            alpha = None
            x = tok.flatten(2)
        h, _ = self.lstm(self.drop(x))
        return h, alpha

    def query(self, h, sk_next, cx_next):
        q = self.qskill(sk_next)
        if "C" in self.src:
            q = q + self.qctx(cx_next)
        return self.head(torch.cat([self.drop(h), q], -1)).squeeze(-1)

    def step_logits(self, sk, co, be, cx):
        h, alpha = self.forward(sk, co, be, cx)
        return self.query(h[:, :-1], sk[:, 1:], cx[:, 1:]), alpha


def eval_nn(model, D, seqs, dev, bs=128):
    model.eval()
    ps, ys, als = [], [], []
    with torch.no_grad():
        for i in range(0, len(seqs), bs):
            sk, co, be, cx, m = batchify(D, seqs[i:i + bs], dev)
            lg, alpha = model.step_logits(sk, co, be, cx)
            mm = m[:, 1:]
            ps.append(torch.sigmoid(lg)[mm].cpu()); ys.append(co[:, 1:][mm].cpu())
            if alpha is not None:
                als.append(alpha[:, :-1][mm].cpu())
    p, y = torch.cat(ps).numpy(), torch.cat(ys).numpy()
    return p, y, (torch.cat(als).numpy() if als else None)


def metrics(p, y):
    return {"auc": float(roc_auc_score(y, p)), "acc": float(accuracy_score(y, p > 0.5)),
            "rmse": float(np.sqrt(mean_squared_error(y, p)))}


def train_nn(name, D, tr, va, te, seed, dev, epochs):
    set_seed(seed)
    model = KT(D["n_skill"], D["beh"].shape[1], D["ctx"].shape[1], sources=SRC_OF[name],
               fusion="concat" if name == "concat_kt" else "gate").to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    rng = np.random.default_rng(seed)
    best, state, wait, hist = -1, None, 0, []
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(tr))
        tot, n = 0.0, 0
        for i in range(0, len(order), 64):
            sk, co, be, cx, m = batchify(D, [tr[j] for j in order[i:i + 64]], dev)
            lg, _ = model.step_logits(sk, co, be, cx)
            mm = m[:, 1:]
            loss = F.binary_cross_entropy_with_logits(lg[mm], co[:, 1:][mm].float())
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item() * mm.sum().item(); n += mm.sum().item()
        auc = metrics(*eval_nn(model, D, va, dev)[:2])["auc"]
        hist.append({"epoch": ep, "loss": tot / n, "val_auc": auc})
        if auc > best:
            best, wait = auc, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 5:
                break
    model.load_state_dict(state)
    p, y, alpha = eval_nn(model, D, te, dev)
    res = metrics(p, y)
    res.update(best_val_auc=best, epochs=len(hist), history=hist,
               n_params=sum(q.numel() for q in model.parameters()))
    if alpha is not None:
        res["alpha_mean"] = alpha.mean(0).tolist()
    return model, res, p, y, alpha


def pfa_features(D, users):
    """Per-skill prior successes/failures (log counts) + skill one-hot, PFA style."""
    rows, ys = [], []
    S = D["n_skill"]
    for u in users:
        succ = np.zeros(S); fail = np.zeros(S)
        for k, ix in enumerate(D["by_user"][u]):
            s, c = D["skill"][ix], D["correct"][ix]
            if k % WIN != 0:          # same prediction set as the sequence models
                rows.append((s, np.log1p(succ[s]), np.log1p(fail[s]))); ys.append(c)
            succ[s] += c; fail[s] += 1 - c
    sk = np.array([r[0] for r in rows]); X = np.zeros((len(rows), 3 * S), np.float32)
    X[np.arange(len(rows)), sk] = 1
    X[np.arange(len(rows)), S + sk] = [r[1] for r in rows]
    X[np.arange(len(rows)), 2 * S + sk] = [r[2] for r in rows]
    return X, np.array(ys), sk


# ------------------------------------------------------------ mastery validation
@torch.no_grad()
def mastery_validation(model, D, users, dev):
    """Competency-profile check: read the history up to 80% of each test learner's
    sequence, query every skill, and compare the predicted mastery with the
    learner's observed accuracy on that skill in the remaining 20%."""
    model.eval()
    preds, obs, prof, skl, nlat, succ = [], [], [], [], [], []
    S = D["n_skill"]
    for u in users:
        ix = D["by_user"][u]
        if len(ix) < 20:
            continue
        cut = int(0.8 * len(ix))
        hist = ix[max(0, cut - WIN):cut]
        fut = ix[cut:]
        sk, co, be, cx, _ = batchify(D, [hist], dev)
        h, _ = model.forward(sk, co, be, cx)
        hl = h[:, -1:].expand(S, 1, -1).reshape(S, 1, -1)
        cxn = torch.as_tensor(np.tile(D["ctx_mean"], (S, 1, 1)), device=dev)
        m = torch.sigmoid(model.query(hl, torch.arange(S, device=dev).view(S, 1), cxn))
        m = m.squeeze(-1).cpu().numpy()
        prof.append(m)
        keep = ~D["dup"][fut] if "dup" in D else np.ones(len(fut), bool)
        fs = D["skill"][fut]; fc = D["correct"][fut]
        for s in np.unique(fs):
            sel = (fs == s) & keep
            if sel.sum() >= 2:
                preds.append(m[s]); obs.append(fc[sel].mean())
                skl.append(s); nlat.append(int(sel.sum())); succ.append(int(fc[sel].sum()))
    preds, obs = np.array(preds), np.array(obs)
    skl, nlat, succ = np.array(skl), np.array(nlat), np.array(succ)
    rho = spearmanr(preds, obs).correlation
    hi = obs >= 0.75
    auc = roc_auc_score(hi, preds) if 0 < hi.sum() < len(hi) else float("nan")
    # Bayesian smoothing of the observed accuracy toward the skill's training mean
    # (Beta prior of strength 2), for skills with few later responses
    mu = D["skill_rate"][skl]
    obs_s = (succ + 2.0 * mu) / (nlat + 2.0)
    rho_s = spearmanr(preds, obs_s).correlation
    brier = float(np.mean((preds - obs) ** 2))
    brier_s = float(np.mean((preds - obs_s) ** 2))
    # control for skill difficulty: correlate the deviations of predicted and
    # observed accuracy from each skill's mean over test learners
    dp, do = preds.copy(), obs.copy()
    for s in np.unique(skl):
        k = skl == s
        dp[k] -= preds[k].mean(); do[k] -= obs[k].mean()
    multi = np.isin(skl, [s for s in np.unique(skl) if (skl == s).sum() >= 5])
    rho_w = spearmanr(dp[multi], do[multi]).correlation
    return {"n_pairs": int(len(preds)), "spearman": float(rho),
            "auc_mastered": float(auc), "spearman_smoothed": float(rho_s),
            "brier": brier, "brier_smoothed": brier_s,
            "spearman_within_skill": float(rho_w)}, np.array(prof), preds, obs, skl, nlat


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--multiskill", action="store_true",
                    help="sensitivity: keep one row per (response, skill)")
    a = ap.parse_args()
    global OUT
    if a.multiskill:
        OUT = RESULTS / "assist_multiskill"
    dev = get_device(a.device)
    OUT.mkdir(parents=True, exist_ok=True)
    D = load(a.multiskill)
    D["n_skill"] = int(D["skill"].max()) + 1
    order = np.argsort(D["user"], kind="stable")
    users_sorted = D["user"][order]
    uu, starts = np.unique(users_sorted, return_index=True)
    D["by_user"] = dict(zip(uu, np.split(order, starts[1:])))   # chronological (sorted by order_id)
    stats = {"rows_raw": int(D["counts"][0]), "rows_dedup": int(D["counts"][1]),
             "rows_with_skill": int(D["counts"][2]), "rows_final": int(D["counts"][3]),
             "learners": int(len(uu)), "skills": D["n_skill"],
             "correct_rate": float(D["correct"].mean())}
    save_json(stats, OUT / "data_stats.json")
    print(stats)
    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(uu)
        n_te = int(0.2 * len(perm)); n_va = int(0.1 * (len(perm) - n_te))
        u_te, u_va, u_tr = perm[:n_te], perm[n_te:n_te + n_va], perm[n_te + n_va:]
        tr_rows = np.concatenate([D["by_user"][u] for u in u_tr])
        mu, sd = D["beh"][tr_rows].mean(0), D["beh"][tr_rows].std(0) + 1e-6
        D["beh_n"] = (D["beh"] - mu) / sd
        D["ctx_mean"] = D["ctx"][tr_rows].mean(0, keepdims=True)
        S = D["n_skill"]
        D["skill_rate"] = ((np.bincount(D["skill"][tr_rows], D["correct"][tr_rows], minlength=S) + 1.0)
                           / (np.bincount(D["skill"][tr_rows], minlength=S) + 2.0))
        tr, va, te = windows(D, u_tr), windows(D, u_va), windows(D, u_te)
        for name in a.models:
            path = OUT / f"{name}_s{seed}.json"
            if path.exists():
                continue
            t0 = time.time()
            if name in ("skill_mean", "pfa"):
                Xtr, ytr, sktr = pfa_features(D, np.concatenate([u_tr, u_va]))
                Xte, yte, skte = pfa_features(D, u_te)
                if name == "skill_mean":
                    rate = np.bincount(sktr, ytr, minlength=D["n_skill"]) / \
                        np.maximum(np.bincount(sktr, minlength=D["n_skill"]), 1)
                    p = rate[skte]
                else:
                    lr = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr, ytr)
                    p = lr.predict_proba(Xte)[:, 1]
                res = metrics(p, yte)
            else:
                model, res, p, yte, alpha = train_nn(name, D, tr, va, te, seed, dev, a.epochs)
                if name in ("profuse_kt", "dkt"):
                    mv, prof, mp_, mo, skl, nlat = mastery_validation(model, D, u_te, dev)
                    res["mastery"] = mv
                    np.savez_compressed(OUT / f"{name}_s{seed}_mastery.npz", profiles=prof,
                                        pred=mp_, obs=mo, skill=skl, n_later=nlat)
                if alpha is not None:
                    np.save(OUT / f"{name}_s{seed}_alpha.npy", alpha[:200000].astype(np.float16))
            res.update(model=name, seed=seed, time_s=time.time() - t0, n_test=int(len(yte)))
            save_json(res, path)
            np.save(OUT / f"{name}_s{seed}_pred.npy",
                    np.stack([p, yte]).astype(np.float32))
            print(f"[done] {name} s{seed} AUC={res['auc']:.4f} ({res['time_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
