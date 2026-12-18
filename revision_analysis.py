"""Post-hoc analyses on the saved test predictions (CPU, no training):

  fairness   per-group macro-F1, at-risk AUC and ECE (gender, age, disability,
             deprivation band) for ProFuse, HGB, HGB-avail and LR at week 12
  decision   at-risk decision curves (net benefit), precision-recall, and the
             recall of Withdrawn learners as the at-risk threshold is lowered
  bootstrap  paired differences ProFuse - baseline with learner-level and
             hierarchical (cutoff x seed x learner) bootstrap CIs, and Cohen's d_z
  profiles   profile validity against criteria never used in training (final-exam
             score in CCC/DDD) and consensus clustering across seeds

Usage: python revision_analysis.py [--only fairness decision bootstrap profiles]
Outputs: results/oulad/revision/*.json|csv and ../paper/figs/fig_decision.pdf,
         fig_fairness.pdf
"""
import argparse
import itertools
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, average_precision_score,
                             normalized_mutual_info_score, precision_recall_curve,
                             roc_auc_score)
from sklearn.preprocessing import StandardScaler

from common import CUTOFF_WEEKS, DATA, FIGS, RESULTS, SEEDS, ece_score, save_json
from oulad_data import load_cutoff

OUT = RESULTS / "oulad" / "revision"
OUT.mkdir(parents=True, exist_ok=True)
KIND = {"profuse": "neural", "concat": "neural", "tabmlp": "neural",
        "tabmlp_avail": "neural", "profuse_ord": "neural",
        "lr": "classical", "rf": "classical", "hgb": "classical",
        "late_hgb": "classical", "hgb_avail": "classical"}
LAB = {"profuse": "ProFuse", "hgb": "HGB", "hgb_avail": "HGB-avail", "lr": "LR",
       "concat": "Concat", "rf": "RF", "late_hgb": "Late-HGB", "tabmlp": "MLP",
       "tabmlp_avail": "MLP-avail", "profuse_ord": "ProFuse-ord"}
COL = {"profuse": "#e34948", "hgb": "#1baf7a", "hgb_avail": "#6250d6", "lr": "#2a78d6"}


def pred(method, week, seed):
    f = RESULTS / "oulad" / KIND[method] / f"{method}_w{week}_s{seed}.npz"
    z = np.load(f)
    return z["prob"].astype(np.float64), z["y"], z["test_idx"]


def available(method):
    return (RESULTS / "oulad" / KIND[method] / f"{method}_w12_s0.npz").exists()


# --------------------------------------------------------------------- fairness
def groups(info):
    g = {}
    g["gender"] = info.gender.map({"M": "male", "F": "female"})
    g["age"] = np.where(info.age_band == "0-35", "under 35", "35 and over")
    g["disability"] = info.disability.map({"Y": "disability", "N": "no disability"})
    imd = info.imd_band.fillna("missing")
    low = imd.isin(["0-10%", "10-20", "20-30%"])
    high = imd.isin(["70-80%", "80-90%", "90-100%"])
    g["deprivation"] = np.where(imd == "missing", "unknown",
                                np.where(low, "most deprived 30%",
                                         np.where(high, "least deprived 30%", "middle 40%")))
    return {k: np.asarray(v) for k, v in g.items()}


def fast_macro_f1(y, p, w=None, K=4):
    cm = np.bincount(y * K + p, weights=w, minlength=K * K).reshape(K, K)
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12), 0)
    return f1.mean()


def fairness(week=12):
    data = load_cutoff(week)
    rows = []
    meths = [m for m in ("profuse", "hgb", "hgb_avail", "lr") if available(m)]
    for m in meths:
        for s in SEEDS:
            prob, y, te = pred(m, week, s)
            g = groups(data["info"].iloc[te])
            for attr, vals in g.items():
                for v in np.unique(vals):
                    k = vals == v
                    risk = np.isin(y[k], (0, 1))
                    rows.append({"method": m, "seed": s, "attribute": attr, "group": v,
                                 "n": int(k.sum()),
                                 "macro_f1": fast_macro_f1(y[k], prob[k].argmax(1)),
                                 "auc_risk": roc_auc_score(risk, prob[k][:, :2].sum(1)),
                                 "ece": ece_score(prob[k], y[k]),
                                 "risk_recall_t50": float(((prob[k][:, :2].sum(1) >= 0.5)
                                                           & risk).sum() / max(risk.sum(), 1))})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "fairness_w12.csv", index=False)
    summ = df.groupby(["attribute", "group", "method"]).mean(numeric_only=True).drop(columns="seed")
    gap = (df.groupby(["method", "seed", "attribute"])
             .agg(f1_gap=("macro_f1", lambda x: x.max() - x.min()),
                  auc_gap=("auc_risk", lambda x: x.max() - x.min()),
                  ece_gap=("ece", lambda x: x.max() - x.min()))
             .groupby(["method", "attribute"]).mean())
    gap.to_csv(OUT / "fairness_gaps_w12.csv")
    summ.to_csv(OUT / "fairness_summary_w12.csv")
    print(summ.round(3)); print(gap.round(3))

    attrs = list(groups(data["info"]).keys())
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.0), sharey=True)
    order = [(a, v) for a in attrs for v in sorted(df[df.attribute == a].group.unique())]
    ypos = {k: i for i, k in enumerate(order)}
    for ax, met, lab in zip(axes, ("macro_f1", "auc_risk", "ece"),
                            ("Macro-F1", "At-risk AUC", "ECE")):
        for j, m in enumerate(meths):
            s = summ.xs(m, level="method")[met]
            ys = [ypos[k] + (j - 1.5) * 0.17 for k in s.index]
            ax.scatter(s.values, ys, s=14, color=COL.get(m, "#888"), label=LAB[m], zorder=3)
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), [f"{v} ({a[:3]}.)" for a, v in order], fontsize=7)
    axes[0].invert_yaxis()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.55, 1.04), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGS / "fig_fairness.pdf"); fig.savefig(FIGS / "fig_fairness.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------- decision
def decision(week=12):
    meths = [m for m in ("profuse", "hgb", "hgb_avail", "lr") if available(m)]
    ts = np.linspace(0.05, 0.8, 31)
    res = {"thresholds": ts.tolist()}
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))
    for m in meths:
        nb_all, ap, rec_w = [], [], []
        for s in SEEDS:
            prob, y, _ = pred(m, week, s)
            risk = np.isin(y, (0, 1)).astype(int)
            p = prob[:, :2].sum(1)
            N = len(y)
            nb = [((p >= t) & (risk == 1)).sum() / N - ((p >= t) & (risk == 0)).sum() / N * t / (1 - t)
                  for t in ts]
            nb_all.append(nb)
            ap.append(average_precision_score(risk, p))
            rec_w.append([((p >= t) & (y == 0)).sum() / max((y == 0).sum(), 1) for t in ts])
            if s == 0:
                pr, rc, _ = precision_recall_curve(risk, p)
                axes[1].plot(rc, pr, color=COL.get(m), lw=1.6, label=LAB[m])
        nb_m = np.mean(nb_all, 0)
        axes[0].plot(ts, nb_m, color=COL.get(m), lw=1.6, label=LAB[m])
        axes[2].plot(ts, np.mean(rec_w, 0), color=COL.get(m), lw=1.6, label=LAB[m])
        res[m] = {"net_benefit": nb_m.tolist(), "avg_precision": float(np.mean(ap)),
                  "avg_precision_sd": float(np.std(ap)),
                  "withdrawn_recall": np.mean(rec_w, 0).tolist()}
    prob, y, _ = pred(meths[0], week, 0)
    prev = np.isin(y, (0, 1)).mean()
    treat_all = prev - (1 - prev) * ts / (1 - ts)
    axes[0].plot(ts, treat_all, color="#888", ls="--", lw=1, label="flag all")
    axes[0].axhline(0, color="#555", lw=0.8)
    axes[0].set_ylim(-0.05, prev + 0.03)
    axes[0].set_xlabel("Threshold probability"); axes[0].set_ylabel("Net benefit")
    axes[1].set_xlabel("Recall (at-risk)"); axes[1].set_ylabel("Precision")
    axes[2].set_xlabel("At-risk threshold"); axes[2].set_ylabel("Withdrawn learners flagged")
    for ax, l in zip(axes, "abc"):
        ax.text(-0.15, 1.05, f"({l})", transform=ax.transAxes, fontweight="bold")
    axes[0].legend(fontsize=7)
    res["prevalence"] = float(prev)
    for m in meths:
        nb = np.array(res[m]["net_benefit"])
        res[m]["nb_at"] = {f"{t:.2f}": float(nb[np.argmin(np.abs(ts - t))]) for t in (0.2, 0.3, 0.4, 0.5)}
        res[m]["wdr_recall_at"] = {f"{t:.2f}": float(np.array(res[m]["withdrawn_recall"])[np.argmin(np.abs(ts - t))])
                                   for t in (0.2, 0.3, 0.4, 0.5)}
    res["treat_all_at"] = {f"{t:.2f}": float(prev - (1 - prev) * t / (1 - t)) for t in (0.2, 0.3, 0.4, 0.5)}
    fig.tight_layout()
    fig.savefig(FIGS / "fig_decision.pdf"); fig.savefig(FIGS / "fig_decision.png", dpi=200)
    plt.close(fig)
    save_json(res, OUT / "decision_w12.json")
    for m in meths:
        print(m, "AP", round(res[m]["avg_precision"], 3), "NB", res[m]["nb_at"], "Wdr recall", res[m]["wdr_recall_at"])
    print("treat all", res["treat_all_at"])


# -------------------------------------------------------------------- bootstrap
def bootstrap(B=1000):
    base = ["lr", "rf", "hgb", "late_hgb", "hgb_avail", "tabmlp", "tabmlp_avail", "concat"]
    base = [m for m in base if available(m)]
    N = len(pd.read_csv(RESULTS.parent / "cache" / "oulad_info.csv", usecols=["id_student"]))
    rng = np.random.default_rng(2024)
    W = rng.poisson(1.0, size=(B, N)).astype(np.float64)      # learner weights, shared
    cut_idx = rng.integers(0, len(CUTOFF_WEEKS), size=(B, len(CUTOFF_WEEKS)))
    seed_idx = rng.integers(0, len(SEEDS), size=(B, len(SEEDS)))
    rows = []
    # cache ProFuse predictions
    P = {(w, s): pred("profuse", w, s) for w in CUTOFF_WEEKS for s in SEEDS}
    for m in base:
        D = np.zeros((B, len(CUTOFF_WEEKS), len(SEEDS)))
        point = np.zeros((len(CUTOFF_WEEKS), len(SEEDS)))
        for (i, w), (j, s) in itertools.product(enumerate(CUTOFF_WEEKS), enumerate(SEEDS)):
            pa, y, te = P[(w, s)]
            pb, yb, teb = pred(m, w, s)
            assert (te == teb).all()
            a, b = pa.argmax(1), pb.argmax(1)
            point[i, j] = fast_macro_f1(y, a) - fast_macro_f1(y, b)
            for r in range(B):
                ww = W[r, te]
                D[r, i, j] = fast_macro_f1(y, a, ww) - fast_macro_f1(y, b, ww)
        learner = D.mean((1, 2))
        hier = np.array([D[r][np.ix_(cut_idx[r], seed_idx[r])].mean() for r in range(B)])
        diffs = point.ravel()
        rows.append({"baseline": m, "delta": 100 * diffs.mean(),
                     "ci_learner_lo": 100 * np.percentile(learner, 2.5),
                     "ci_learner_hi": 100 * np.percentile(learner, 97.5),
                     "ci_hier_lo": 100 * np.percentile(hier, 2.5),
                     "ci_hier_hi": 100 * np.percentile(hier, 97.5),
                     "d_z": diffs.mean() / diffs.std(ddof=1),
                     "wins": int((diffs > 0).sum()), "pairs": int(diffs.size)})
        print(rows[-1])
    pd.DataFrame(rows).to_csv(OUT / "bootstrap_macro_f1.csv", index=False)


# --------------------------------------------------------------------- profiles
EXAM_CACHE = RESULTS.parent / "cache" / "oulad_exam_scores.csv"


def exam_scores():
    """Mean final-exam score per enrolment. Built from the raw OULAD tables when
    they are present and cached, so machines holding only cache/ can still run."""
    key = ["code_module", "code_presentation", "id_student"]
    raw_a, raw_sa = DATA / "oulad" / "assessments.csv", DATA / "oulad" / "studentAssessment.csv"
    if raw_a.exists() and raw_sa.exists():
        a = pd.read_csv(raw_a, na_values="?")
        sa = pd.read_csv(raw_sa, na_values="?")
        e = sa.merge(a[a.assessment_type == "Exam"], on="id_assessment")
        s = e.groupby(key).score.mean()
        s.reset_index().to_csv(EXAM_CACHE, index=False)
        return s
    if EXAM_CACHE.exists():
        return pd.read_csv(EXAM_CACHE).set_index(key).score
    raise FileNotFoundError(f"need {raw_a} and {raw_sa}, or the cached {EXAM_CACHE}")


def eta2(values, labels):
    ok = ~np.isnan(values)
    v, l = values[ok], labels[ok]
    tot = ((v - v.mean()) ** 2).sum()
    btw = sum(((v[l == k].mean() - v.mean()) ** 2) * (l == k).sum() for k in np.unique(l))
    return float(btw / tot)


def embed(X, seed):
    return PCA(10, random_state=seed).fit_transform(StandardScaler().fit_transform(X))


def consensus(label_sets, k, seed=0):
    """Cluster-ensemble: k-means on the concatenated one-hot memberships."""
    H = np.concatenate([np.eye(k)[l] for l in label_sets], 1)
    return KMeans(k, n_init=20, random_state=seed).fit_predict(H)


def profiles(week=12, K=5):
    data = load_cutoff(week)
    ex = exam_scores()
    rows, labs = [], {"profuse_z": [], "raw_features": []}
    te = None
    for s in SEEDS:
        z = np.load(RESULTS / "oulad" / "neural" / f"profuse_w{week}_s{s}.npz")
        te = z["test_idx"]
        info = data["info"].iloc[te]
        key = list(zip(info.code_module, info.code_presentation, info.id_student))
        exam = np.array([ex.get(k, np.nan) for k in key], float)
        y = data["y"][te]
        Xr = data["tab"].iloc[te].to_numpy(np.float64)
        Xr = np.nan_to_num(np.where(np.isnan(Xr), np.nanmedian(Xr, 0), Xr))
        for sp, X in (("profuse_z", z["z"].astype(np.float32)), ("raw_features", Xr)):
            for k in (3, 5, 8):
                lab = KMeans(k, n_init=10, random_state=s).fit_predict(embed(X, s))
                if k == K:
                    labs[sp].append(lab)
                rows.append({"space": sp, "K": k, "seed": s,
                             "exam_eta2": eta2(exam, lab),
                             "n_exam": int((~np.isnan(exam)).sum()),
                             "nmi_outcome": normalized_mutual_info_score(y, lab)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "profile_external_w12.csv", index=False)
    print(df.groupby(["space", "K"]).mean(numeric_only=True).round(4))
    # consensus across seeds and leave-one-seed-out stability
    info = data["info"].iloc[te]
    key = list(zip(info.code_module, info.code_presentation, info.id_student))
    exam = np.array([ex.get(k, np.nan) for k in key], float)
    y = data["y"][te]
    cons = {}
    for sp, L in labs.items():
        full = consensus(L, K)
        loo = [consensus([l for j, l in enumerate(L) if j != i], K) for i in range(len(L))]
        stab = np.mean([adjusted_rand_score(a, b) for a, b in itertools.combinations(loo, 2)])
        single = np.mean([adjusted_rand_score(a, b) for a, b in itertools.combinations(L, 2)])
        cons[sp] = {"stability_single": float(single), "stability_consensus": float(stab),
                    "nmi_outcome": float(normalized_mutual_info_score(y, full)),
                    "exam_eta2": eta2(exam, full)}
    print(cons)
    save_json(cons, OUT / "profile_consensus_w12.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    jobs = {"fairness": fairness, "decision": decision, "bootstrap": bootstrap,
            "profiles": profiles}
    for n, f in jobs.items():
        if a.only and n not in a.only:
            continue
        print("==", n)
        f()


if __name__ == "__main__":
    main()
