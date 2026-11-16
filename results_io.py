"""Load all result files into tidy DataFrames (shared by tables and figures)."""
import glob
import json

import numpy as np
import pandas as pd

from common import RESULTS

METRICS = ["acc", "macro_f1", "qwk", "auc_risk", "ece", "score_mae"]


def oulad_results():
    rows = []
    for kind in ("neural", "classical"):
        for f in glob.glob(str(RESULTS / "oulad" / kind / "*.json")):
            r = json.load(open(f))
            name = r.get("variant", r.get("method"))
            for sc, m in r["scenarios"].items():
                row = {"method": name, "week": r["week"], "seed": r["seed"],
                       "scenario": sc, "kind": kind}
                row.update({k: m.get(k, np.nan) for k in METRICS})
                for i, v in enumerate(m.get("per_class_f1", [])):
                    row[f"f1_c{i}"] = v
                if sc == "none":
                    row["epochs"] = r.get("epochs", np.nan)
                    row["time_s"] = r.get("train_time_s", r.get("fit_time_s", np.nan))
                    row["n_params"] = r.get("n_params", np.nan)
                rows.append(row)
    return pd.DataFrame(rows)


def assist_results():
    rows = []
    for f in glob.glob(str(RESULTS / "assist" / "*_s[0-9].json")):
        r = json.load(open(f))
        row = {k: r.get(k) for k in ("model", "seed", "auc", "acc", "rmse", "epochs",
                                     "time_s", "n_params")}
        mv = r.get("mastery") or {}
        row["mastery_rho"] = mv.get("spearman", np.nan)
        row["mastery_auc"] = mv.get("auc_mastered", np.nan)
        a = r.get("alpha_mean")
        if a:
            for i, v in enumerate(a):
                row[f"alpha{i}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def xapi_results():
    f = RESULTS / "xapi" / "xapi_folds.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def mean_std(df, keys, metric):
    g = df.groupby(keys)[metric]
    return g.mean(), g.std(ddof=0)
