"""Cutoff-specific multi-source views of OULAD.

For a cutoff of w weeks (cutoff day c = 7w) the information available about an
enrolment is restricted to what an institution would hold at day c:
  S1  profile and course context (static, known at registration),
  S2  weekly clicks per activity type for days < c,
  S3  non-exam assessments whose deadline is < c or that were submitted before c.
Learners who unregistered before day c are removed: their outcome is already
known at the cutoff, so predicting it would inflate every method.

Split: presentations 2013B, 2013J and 2014B train; 2014J (the most recent
cohort) is the test set, so models are always evaluated on a future cohort.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from common import CACHE

TEST_PRESENTATION = "2014J"
S1_CATS = ["gender", "region", "highest_education", "imd_band", "age_band",
           "disability", "code_module", "semester"]
S1_NUMS = ["num_of_prev_attempts", "log_credits", "date_registration",
           "reg_missing", "module_presentation_length"]


@lru_cache(maxsize=1)
def _base():
    z = np.load(CACHE / "oulad_base.npz", allow_pickle=True)
    base = {k: z[k] for k in z.files}
    info = pd.read_csv(CACHE / "oulad_info.csv")
    daily = pd.read_csv(CACHE / "oulad_daily.csv")
    fsd = pd.read_csv(CACHE / "oulad_first_site_day.csv")
    return base, info, daily, fsd


def static_frame(info):
    df = info.copy()
    df["semester"] = df.code_presentation.str[-1]
    df["imd_band"] = df.imd_band.fillna("missing")
    df["log_credits"] = np.log1p(df.studied_credits)
    df["reg_missing"] = df.date_registration.isna().astype(float)
    df["date_registration"] = df.date_registration.fillna(df.date_registration.median())
    df["num_of_prev_attempts"] = df.num_of_prev_attempts.clip(upper=4)
    oh = pd.get_dummies(df[S1_CATS].astype(str), prefix=S1_CATS, dtype=float)
    out = pd.concat([df[S1_NUMS].astype(float), oh], axis=1)
    out.columns = ["s1_" + c for c in out.columns]
    return out


def load_cutoff(week, test_pres=TEST_PRESENTATION):
    base, info, daily, fsd = _base()
    c = 7 * week
    keep = ~(base["unreg"] < c)
    idx = np.where(keep)[0]
    inf = info.iloc[idx].reset_index(drop=True)

    # ---- S1
    s1 = static_frame(info).iloc[idx].reset_index(drop=True)
    n_num = len(S1_NUMS)

    # ---- S2 sequence: bins 0 (pre-start) .. week
    clk = base["clicks"][idx, : week + 1, :]
    dys = base["days"][idx, : week + 1] / 7.0
    seq = np.concatenate([np.log1p(clk), dys[..., None]], axis=2).astype(np.float32)
    s2_avail = clk.sum((1, 2)) > 0

    # ---- S2 aggregates
    acts = list(base["acts"])
    tot = clk.sum(1)
    agg2 = pd.DataFrame(np.log1p(tot), columns=[f"s2_clk_{a}" for a in acts])
    weekly = clk.sum(2)                                   # (n, week+1)
    agg2["s2_clk_total"] = np.log1p(weekly.sum(1))
    agg2["s2_clk_prestart"] = np.log1p(weekly[:, 0])
    agg2["s2_active_days"] = base["days"][idx, : week + 1].sum(1)
    agg2["s2_active_weeks"] = (weekly[:, 1:] > 0).sum(1)
    agg2["s2_clk_last2w"] = np.log1p(weekly[:, -2:].sum(1))
    agg2["s2_clk_max_week"] = np.log1p(weekly[:, 1:].max(1))
    lw = np.log1p(weekly[:, 1:])
    t = np.arange(lw.shape[1]) - (lw.shape[1] - 1) / 2
    agg2["s2_trend"] = (lw * t).sum(1) / max((t ** 2).sum(), 1e-9)
    d = daily[daily.date < c].groupby("idx").date.agg(["min", "max"])
    first = pd.Series(np.nan, index=range(len(info)));  first[d.index] = d["min"]
    last = pd.Series(np.nan, index=range(len(info)));   last[d.index] = d["max"]
    agg2["s2_first_access"] = first.to_numpy()[idx]
    agg2["s2_days_since_last"] = c - last.to_numpy()[idx]
    ns = fsd[fsd.date < c].groupby("idx").size()
    nsites = pd.Series(0.0, index=range(len(info)));  nsites[ns.index] = ns
    agg2["s2_n_sites"] = np.log1p(nsites.to_numpy()[idx])

    # ---- S3 items
    it = base["items"][idx]                       # deadline, weight, tma, sub, score, banked
    deadline, weight, tma, sub, score, banked = (it[..., k] for k in range(6))
    exists = ~np.isnan(deadline)
    submitted = exists & ~np.isnan(sub) & (sub < c)
    visible = exists & ((deadline < c) | submitted)
    sc = np.where(submitted, np.nan_to_num(score), 0.0)
    late = np.where(submitted, np.clip((sub - deadline) / 14.0, -2, 4), 0.0)
    feats = np.stack([
        sc / 100.0, submitted.astype(float), late,
        np.nan_to_num(banked) * submitted, np.nan_to_num(tma),
        np.nan_to_num(weight) / 100.0, np.nan_to_num(deadline) / c,
    ], axis=-1)
    feats = np.where(visible[..., None], feats, 0.0).astype(np.float32)
    s3_avail = visible.any(1)

    # ---- S3 aggregates
    with np.errstate(invalid="ignore", divide="ignore"):
        scm = np.where(submitted, sc, np.nan)
        due = visible & (np.nan_to_num(deadline) < c)
        agg3 = pd.DataFrame({
            "s3_n_visible": visible.sum(1),
            "s3_n_submitted": submitted.sum(1),
            "s3_n_missed": (due & ~submitted).sum(1),
            "s3_mean_score": np.nanmean(scm, 1),
            "s3_min_score": np.nanmin(np.where(submitted, sc, np.inf), 1),
            "s3_weighted_score": (np.where(due, sc * np.nan_to_num(weight), 0).sum(1)
                                  / np.where(due, np.nan_to_num(weight), 0).sum(1)),
            "s3_mean_late": np.nanmean(np.where(submitted, late, np.nan), 1),
            "s3_n_late": (submitted & (late > 0)).sum(1),
            "s3_tma_mean": np.nanmean(np.where(submitted & (tma == 1), sc, np.nan), 1),
            "s3_cma_mean": np.nanmean(np.where(submitted & (tma == 0), sc, np.nan), 1),
            "s3_n_banked": (np.nan_to_num(banked) * submitted).sum(1),
        })
        lastpos = np.where(visible, np.nan_to_num(deadline), -1e9).argmax(1)
        last_sc = sc[np.arange(len(sc)), lastpos]
        agg3["s3_last_score"] = np.where(s3_avail, last_sc, np.nan)
    agg3 = agg3.replace([np.inf, -np.inf], np.nan)

    tab = pd.concat([s1, agg2, agg3], axis=1)
    return {
        "week": week, "info": inf,
        "is_test": (inf.code_presentation == test_pres).to_numpy(),
        "y": base["y"][idx], "score": base["comp_score"][idx] / 100.0,
        "s1": s1.to_numpy(np.float32), "s1_n_num": n_num, "s1_names": list(s1.columns),
        "seq": seq, "items": feats, "item_mask": visible,
        "avail": np.stack([np.ones(len(idx), bool), s2_avail, s3_avail], 1),
        "tab": tab,
    }


STRUCT_S3_MODULES = ("BBB", "FFF")   # modules whose assessment export is "absent"
STRUCT_S2_MODULES = ("CCC", "DDD")   # modules whose platform log is "absent"


def scenario_masks(data, te):
    """Test-time source-removal scenarios as boolean masks (len(te), 3); True =
    the source is removed for that learner. Shared by all methods, so every
    method is tested on exactly the same learners and sources."""
    n = len(te)
    rng = np.random.default_rng(123)
    r50 = np.zeros((n, 3), bool)
    r50[:, 1:] = rng.random((n, 2)) < 0.5
    mod = data["info"].code_module.to_numpy()[te]
    out = {"none": np.zeros((n, 3), bool)}
    for name, cols in (("miss_s1", [0]), ("miss_s2", [1]), ("miss_s3", [2]),
                       ("miss_s2s3", [1, 2])):
        m = np.zeros((n, 3), bool)
        m[:, cols] = True
        out[name] = m
    out["rand50"] = r50
    m = np.zeros((n, 3), bool); m[np.isin(mod, STRUCT_S3_MODULES), 2] = True
    out["struct_s3"] = m
    m = np.zeros((n, 3), bool); m[np.isin(mod, STRUCT_S2_MODULES), 1] = True
    out["struct_s2"] = m
    return out


def source_columns(tab):
    return {s: [c for c in tab.columns if c.startswith(s + "_")] for s in ("s1", "s2", "s3")}


if __name__ == "__main__":
    for w in (4, 12, 25):
        d = load_cutoff(w)
        print(w, "n", len(d["y"]), "test", d["is_test"].sum(), "seq", d["seq"].shape,
              "items", d["items"].shape, "tab", d["tab"].shape,
              "avail", d["avail"].mean(0).round(3), "classes", np.bincount(d["y"]))
