"""Learner profiling from the fused representation z (OULAD, test cohort 2014J).

For every seed, the ProFuse embedding of the test learners at a cutoff is
standardised, reduced to 10 principal components and clustered with k-means
for K = 3..8. The same procedure is applied to the raw aggregate features
(early-fusion view) as the reference profile space.
Reported per space and K: silhouette, NMI and ARI with the final result
(external validity), and cross-seed stability (mean pairwise ARI of the
partitions obtained from different seeds).
The K used to describe profiles is fixed in advance (K_DESCRIBE), and each
profile is described by its size, engagement, assessment and outcome statistics
and its mean source weights alpha.

Usage: python profiles_oulad.py [--week 12]
"""
import argparse
import itertools

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score)
from sklearn.preprocessing import StandardScaler

from common import OULAD_CLASSES, RESULTS, SEEDS, save_json
from oulad_data import load_cutoff

NEURAL = RESULTS / "oulad" / "neural"
OUT = RESULTS / "oulad" / "profiles"
KS = range(3, 9)
K_DESCRIBE = 5


def embed(X, seed):
    X = StandardScaler().fit_transform(X)
    return PCA(10, random_state=seed).fit_transform(X)


def cluster(E, k, seed):
    return KMeans(k, n_init=10, random_state=seed).fit_predict(E)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--week", type=int, default=12)
    ap.add_argument("--neural-dir", default=str(NEURAL))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_cutoff(a.week)
    tab = data["tab"]
    spaces = {"profuse_z": {}, "raw_features": {}}
    alpha, te_ref = {}, None
    seeds = []
    for s in SEEDS:
        f = f"{a.neural_dir}/profuse_w{a.week}_s{s}.npz"
        try:
            z = np.load(f)
        except FileNotFoundError:
            continue
        seeds.append(s)
        te = z["test_idx"]
        te_ref = te if te_ref is None else te_ref
        assert (te == te_ref).all()
        spaces["profuse_z"][s] = embed(z["z"].astype(np.float32), s)
        alpha[s] = z["alpha"]
        Xr = tab.iloc[te].to_numpy(np.float64)
        Xr = np.where(np.isnan(Xr), np.nanmedian(Xr, 0), Xr)
        Xr = np.nan_to_num(Xr)
        spaces["raw_features"][s] = embed(Xr, s)
    if not seeds:
        raise SystemExit("no ProFuse outputs found")
    y = data["y"][te_ref]

    rows, labels = [], {}
    for sp, k in itertools.product(spaces, KS):
        parts = []
        for s in seeds:
            E = spaces[sp][s]
            lab = cluster(E, k, s)
            parts.append(lab)
            sub = np.random.default_rng(s).choice(len(E), min(4000, len(E)), replace=False)
            rows.append({"space": sp, "K": k, "seed": s,
                         "silhouette": silhouette_score(E[sub], lab[sub]),
                         "nmi_outcome": normalized_mutual_info_score(y, lab),
                         "ari_outcome": adjusted_rand_score(y, lab)})
        stab = [adjusted_rand_score(p, q) for p, q in itertools.combinations(parts, 2)]
        for r in rows[-len(seeds):]:
            r["stability_ari"] = float(np.mean(stab)) if stab else float("nan")
        labels[(sp, k)] = parts
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"profile_quality_w{a.week}.csv", index=False)
    print(df.groupby(["space", "K"]).mean(numeric_only=True).round(3))

    # describe the K_DESCRIBE profiles of the first seed, ordered by pass rate
    s0 = seeds[0]
    lab = labels[("profuse_z", K_DESCRIBE)][0]
    t = tab.iloc[te_ref].reset_index(drop=True)
    desc = pd.DataFrame({
        "profile": lab, "y": y,
        "clicks": np.expm1(t["s2_clk_total"]), "active_days": t["s2_active_days"],
        "n_sites": np.expm1(t["s2_n_sites"]), "mean_score": t["s3_mean_score"],
        "submit_rate": t["s3_n_submitted"] / t["s3_n_visible"].replace(0, np.nan),
        "prev_attempts": t["s1_num_of_prev_attempts"],
        "a_s1": alpha[s0][:, 0], "a_s2": alpha[s0][:, 1], "a_s3": alpha[s0][:, 2],
    })
    for i, c in enumerate(OULAD_CLASSES):
        desc[c] = (desc.y == i).astype(float)
    g = desc.groupby("profile")
    summ = g.mean(numeric_only=True).drop(columns=["y"])
    summ.insert(0, "share", g.size() / len(desc))
    summ["success"] = summ["Pass"] + summ["Distinction"]
    summ = summ.sort_values("success").reset_index()
    order = {p: i for i, p in enumerate(summ.profile)}
    summ["profile"] = [f"P{i+1}" for i in range(len(summ))]
    summ.to_csv(OUT / f"profile_description_w{a.week}.csv", index=False)
    print(summ.round(3).to_string())

    # 2-D projection for the figure (first seed)
    E = spaces["profuse_z"][s0]
    np.savez_compressed(OUT / f"profile_projection_w{a.week}.npz",
                        xy=E[:, :2], profile=np.array([order[p] for p in lab]), y=y)
    save_json({"week": a.week, "seeds": seeds, "K_describe": K_DESCRIBE,
               "n_test": int(len(y))}, OUT / f"profile_meta_w{a.week}.json")


if __name__ == "__main__":
    main()
