"""Classical baselines on the OULAD aggregate features (same splits as the
neural models): class prior, multinomial logistic regression, random forest,
histogram gradient boosting (early fusion), per-source late fusion, an
availability-aware HGB trained with the same source dropout as ProFuse, and a
gradient-boosting regressor for the continuous competency score.
Robustness: a removed source has its columns set to NaN (handled natively by
gradient boosting, by median imputation for LR/RF); the scenarios are the
shared masks of oulad_data.scenario_masks.

Usage: python baselines_oulad.py [--weeks 12] [--seeds 0] [--methods hgb lr]
       python baselines_oulad.py --test-pres 2013J --weeks 12 25 --methods hgb hgb_avail lr
"""
import argparse
import itertools
import time

import numpy as np
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (CUTOFF_WEEKS, RESULTS, SEEDS, classification_metrics,
                    n_threads, save_json, set_seed)
from oulad_data import load_cutoff, scenario_masks, source_columns
from train_oulad import DEFAULT_TEST, HP, drop_sources, split_indices

METHODS = ["prior", "lr", "rf", "hgb", "late_hgb", "hgb_avail"]
AUG_COPIES = 2      # source-dropout copies added to the training set for hgb_avail


def out_dir(test_pres):
    if test_pres == DEFAULT_TEST:
        return RESULTS / "oulad" / "classical"
    return RESULTS / "oulad" / f"lopo_{test_pres}" / "classical"


def make(method, seed):
    if method == "lr":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             StandardScaler(),
                             LogisticRegression(max_iter=3000, C=1.0,
                                                class_weight="balanced"))
    if method == "rf":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                                    class_weight="balanced_subsample",
                                                    n_jobs=n_threads(), random_state=seed))
    if method in ("hgb", "late_hgb", "hgb_avail"):
        return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=600,
                                              max_leaf_nodes=31, l2_regularization=1.0,
                                              class_weight="balanced", early_stopping=True,
                                              validation_fraction=0.15, n_iter_no_change=30,
                                              random_state=seed)
    raise ValueError(method)


def apply_removal(X, avail, removed, sidx, with_avail):
    """Set removed sources to NaN; optionally append availability indicators."""
    X = X.copy()
    av = avail.copy()
    if removed is not None:
        for s in range(3):
            rows = np.where(removed[:, s])[0]
            X[np.ix_(rows, sidx[s])] = np.nan
            av[rows, s] = False
    if with_avail:
        X = np.concatenate([X, av.astype(float)], 1)
    return X


def run(method, week, seed, test_pres=DEFAULT_TEST):
    out = out_dir(test_pres)
    path = out / f"{method}_w{week}_s{seed}.json"
    if path.exists():
        return
    set_seed(seed)
    data = load_cutoff(week, test_pres)
    tr, va, te = split_indices(data, seed)
    tab = data["tab"]
    X = tab.to_numpy(np.float64)
    y = data["y"]
    avail = data["avail"]
    sc = source_columns(tab)
    cols = list(tab.columns)
    sidx = [[cols.index(c) for c in sc[s]] for s in ("s1", "s2", "s3")]
    scen = scenario_masks(data, te)
    t0 = time.time()
    res = {"method": method, "week": week, "seed": seed, "test_pres": test_pres,
           "scenarios": {}}
    prob0 = None

    if method == "prior":
        p = np.bincount(y[tr], minlength=4) / len(tr)
        prob0 = np.tile(p, (len(te), 1))
        for k in scen:
            res["scenarios"][k] = classification_metrics(prob0, y[te])
    elif method == "late_hgb":
        models = [make("hgb", seed).fit(X[tr][:, sidx[s]], y[tr]) for s in range(3)]
        for k, removed in scen.items():
            Xt = apply_removal(X[te], avail[te], removed, sidx, False)
            a = avail[te] & ~removed
            P = np.stack([m.predict_proba(Xt[:, sidx[s]]) for s, m in enumerate(models)], 1)
            w = a[..., None].astype(float)
            # a learner with no source left falls back to the S1 model
            w[w.sum(1)[:, 0] == 0, 0] = 1.0
            prob = (P * w).sum(1) / w.sum(1)
            res["scenarios"][k] = classification_metrics(prob, y[te])
            if k == "none":
                prob0 = prob
    else:
        with_avail = method == "hgb_avail"
        Xtr, ytr = X[tr], y[tr]
        if with_avail:
            rng = np.random.default_rng(seed)
            parts_X = [apply_removal(Xtr, avail[tr], None, sidx, True)]
            parts_y = [ytr]
            for _ in range(AUG_COPIES):
                removed = avail[tr] & ~drop_sources(avail[tr], HP["moddrop"], rng)
                parts_X.append(apply_removal(Xtr, avail[tr], removed, sidx, True))
                parts_y.append(ytr)
            Xtr, ytr = np.concatenate(parts_X), np.concatenate(parts_y)
        m = make(method, seed).fit(Xtr, ytr)
        for k, removed in scen.items():
            Xt = apply_removal(X[te], avail[te], None if k == "none" else removed,
                               sidx, with_avail)
            prob = m.predict_proba(Xt)
            res["scenarios"][k] = classification_metrics(prob, y[te])
            if k == "none":
                prob0 = prob
        if method == "hgb":       # continuous competency score
            sc_y = data["score"]
            ok_tr = tr[~np.isnan(sc_y[tr])]
            ok_te = te[~np.isnan(sc_y[te])]
            reg = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=600,
                                                early_stopping=True, random_state=seed)
            reg.fit(X[ok_tr], sc_y[ok_tr])
            res["scenarios"]["none"]["score_mae"] = float(
                np.abs(reg.predict(X[ok_te]) - sc_y[ok_te]).mean() * 100)
    res["test"] = res["scenarios"]["none"]
    res["fit_time_s"] = time.time() - t0
    out.mkdir(parents=True, exist_ok=True)
    save_json(res, path)
    np.savez_compressed(path.with_suffix(".npz"), y=y[te], test_idx=te,
                        prob=prob0.astype(np.float32))
    print(f"[done] {test_pres} {method} w{week} s{seed} F1={res['test']['macro_f1']:.4f} "
          f"({res['fit_time_s']:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--weeks", nargs="+", type=int, default=CUTOFF_WEEKS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--test-pres", default=DEFAULT_TEST)
    a = ap.parse_args()
    for w, s, m in itertools.product(a.weeks, a.seeds, a.methods):
        run(m, w, s, a.test_pres)


if __name__ == "__main__":
    main()
