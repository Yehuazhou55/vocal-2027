"""Build the OULAD multi-source base cache (run once).

Produces cache/oulad_base.npz holding, for every enrolment
(code_module, code_presentation, id_student):
  * static profile/context variables (source S1, raw, encoded later),
  * weekly click tensor by activity type and weekly active days (source S2),
  * the enrolment's non-exam assessment items with deadlines and submissions (S3),
  * labels: final result (ordinal) and the continuous competency score,
  * the unregistration day, used to remove learners who withdrew before a cutoff.

Exam rows are excluded everywhere: the exam determines the final result, so it
cannot be an input. Clicks are kept up to the latest cutoff only (week 25).

Usage: python prep_oulad.py
"""
import time

import numpy as np
import pandas as pd

from common import CACHE, CUTOFF_WEEKS, DATA, OULAD_CLASSES

SRC = DATA / "oulad"
KEY = ["code_module", "code_presentation", "id_student"]
MAX_DAY = 7 * max(CUTOFF_WEEKS)          # last day any cutoff can see
N_BINS = 1 + max(CUTOFF_WEEKS)           # bin 0 = all pre-start days, bins 1.. = weeks 0..


def main():
    t0 = time.time()
    info = pd.read_csv(SRC / "studentInfo.csv", na_values="?")
    reg = pd.read_csv(SRC / "studentRegistration.csv", na_values="?")
    courses = pd.read_csv(SRC / "courses.csv")
    info = info.merge(reg, on=KEY, how="left").merge(
        courses, on=["code_module", "code_presentation"], how="left")
    info = info.reset_index(drop=True)
    info["idx"] = np.arange(len(info))
    N = len(info)
    print(f"enrolments: {N}")

    # ---------------- S2: clickstream -----------------
    vle = pd.read_csv(SRC / "vle.csv", usecols=["id_site", "activity_type"])
    acts = sorted(vle.activity_type.unique())
    act_id = {a: i for i, a in enumerate(acts)}
    site_act = dict(zip(vle.id_site, vle.activity_type.map(act_id)))
    sv = pd.read_csv(SRC / "studentVle.csv",
                     dtype={"id_student": np.int32, "id_site": np.int32,
                            "date": np.int16, "sum_click": np.int32})
    print(f"studentVle rows: {len(sv)}  ({time.time()-t0:.0f}s)")
    sv = sv[sv.date < MAX_DAY]
    sv = sv.merge(info[KEY + ["idx"]], on=KEY, how="inner")
    sv["act"] = sv.id_site.map(site_act).astype(np.int16)
    sv["bin"] = np.where(sv.date < 0, 0, sv.date // 7 + 1).astype(np.int16)

    clicks = np.zeros((N, N_BINS, len(acts)), dtype=np.float32)
    g = sv.groupby(["idx", "bin", "act"], sort=False).sum_click.sum()
    i, b, a = (g.index.get_level_values(k).to_numpy() for k in range(3))
    clicks[i, b, a] = g.to_numpy()

    days = np.zeros((N, N_BINS), dtype=np.float32)
    gd = sv.drop_duplicates(["idx", "date"]).groupby(["idx", "bin"]).size()
    days[gd.index.get_level_values(0), gd.index.get_level_values(1)] = gd.to_numpy()

    # first / last access day and distinct sites are cutoff dependent, so keep a
    # compact per-enrolment daily activity record instead.
    daily = sv.groupby(["idx", "date"]).sum_click.sum().reset_index()
    first_site_day = sv.groupby(["idx", "id_site"]).date.min().reset_index()
    del sv
    print(f"clicks built ({time.time()-t0:.0f}s)")

    # ---------------- S3: assessments -----------------
    asm = pd.read_csv(SRC / "assessments.csv", na_values="?")
    asm = asm[asm.assessment_type != "Exam"].copy()
    sa = pd.read_csv(SRC / "studentAssessment.csv", na_values="?")
    asm = asm.sort_values(["code_module", "code_presentation", "date"])
    asm["slot"] = asm.groupby(["code_module", "code_presentation"]).cumcount()
    A_MAX = int(asm.slot.max()) + 1
    # raw item fields: deadline, weight, is_tma, date_submitted, score, banked
    items = np.full((N, A_MAX, 6), np.nan, dtype=np.float32)
    em = info[KEY + ["idx"]].merge(
        asm[["code_module", "code_presentation", "id_assessment", "slot",
             "date", "weight", "assessment_type"]],
        on=["code_module", "code_presentation"], how="inner")
    em = em.merge(sa, on=["id_assessment", "id_student"], how="left")
    ii, ss = em.idx.to_numpy(), em.slot.to_numpy()
    items[ii, ss, 0] = em.date.to_numpy()
    items[ii, ss, 1] = em.weight.to_numpy()
    items[ii, ss, 2] = (em.assessment_type == "TMA").to_numpy()
    items[ii, ss, 3] = em.date_submitted.to_numpy()
    # a submission without a recorded score is treated as a score of 0
    sc = em.score.to_numpy().astype(float)
    sc[np.isnan(sc) & ~np.isnan(em.date_submitted.to_numpy())] = 0.0
    items[ii, ss, 4] = sc
    items[ii, ss, 5] = em.is_banked.to_numpy()

    # continuous competency score: mean of all submitted non-exam scores
    comp = em.groupby("idx").score.mean()
    comp_score = np.full(N, np.nan, dtype=np.float32)
    comp_score[comp.index.to_numpy()] = comp.to_numpy()

    y = info.final_result.map({c: i for i, c in enumerate(OULAD_CLASSES)}).to_numpy()

    np.savez_compressed(
        CACHE / "oulad_base.npz",
        clicks=clicks, days=days, items=items, y=y.astype(np.int64),
        comp_score=comp_score, acts=np.array(acts),
        unreg=info.date_unregistration.to_numpy(dtype=float),
    )
    info.drop(columns=["idx"]).to_csv(CACHE / "oulad_info.csv", index=False)
    daily.to_csv(CACHE / "oulad_daily.csv", index=False)
    first_site_day.to_csv(CACHE / "oulad_first_site_day.csv", index=False)
    print(f"done in {time.time()-t0:.0f}s; A_MAX={A_MAX}, acts={len(acts)}")


if __name__ == "__main__":
    main()
