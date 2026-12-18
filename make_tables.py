"""Write every results table of the paper as LaTeX into ../paper/tables/.
Values are mean +- population std over seeds (OULAD, ASSISTments) or over
seeds x folds (xAPI), in percent unless stated. Tables without results are
skipped. Usage: python make_tables.py
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import CUTOFF_WEEKS, RESULTS, TABLES
from results_io import assist_results, oulad_results, xapi_results

TABLES.mkdir(parents=True, exist_ok=True)
LABEL = {"prior": "Class prior", "lr": "Logistic regression", "rf": "Random forest",
         "hgb": "Gradient boosting (HGB)", "late_hgb": "Late fusion (per-source HGB)",
         "tabmlp": "MLP, early fusion", "concat": "Concatenation fusion",
         "profuse": "\\textbf{ProFuse (ours)}"}
MAIN = ["prior", "lr", "rf", "hgb", "late_hgb", "tabmlp", "concat", "profuse"]
ABL = [("profuse", "ProFuse (full)"), ("no_xattn", "w/o cross-source attention"),
       ("mean_pool", "w/o reliability gate (mean pooling)"),
       ("concat", "concatenation instead of gated fusion"),
       ("no_moddrop", "w/o source dropout"), ("no_mtl", "w/o competency-score head"),
       ("drop_s1", "w/o S1 (profile and context)"), ("drop_s2", "w/o S2 (behaviour)"),
       ("drop_s3", "w/o S3 (assessment)"), ("only_s1", "S1 only"),
       ("only_s2", "S2 only"), ("only_s3", "S3 only")]


def pm(mu, sd, scale=100, d=1):
    if pd.isna(mu):
        return "--"
    return f"{scale*mu:.{d}f}$\\pm${scale*sd:.{d}f}"


def write(name, body):
    (TABLES / f"{name}.tex").write_text(body)
    print("wrote", name)


def bold_best(cells, values, higher=True):
    v = np.array([np.nan if x is None else x for x in values], float)
    if np.isnan(v).all():
        return cells
    b = np.nanargmax(v) if higher else np.nanargmin(v)
    cells = list(cells)
    cells[b] = "\\textbf{" + cells[b] + "}"
    return cells


def tab_main(df, weeks=(12, 25)):
    d = df[df.scenario == "none"]
    mets = [("acc", "Acc.", True), ("macro_f1", "Macro-F1", True), ("qwk", "QWK", True),
            ("auc_risk", "AUC$_{risk}$", True), ("ece", "ECE", False)]
    lines = []
    for w in weeks:
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{Cutoff week {w}}}}} \\\\")
        dw = d[d.week == w]
        cols = {}
        for key, _, hi in mets:
            mu = [dw[dw.method == m][key].mean() for m in MAIN]
            sd = [dw[dw.method == m][key].std(ddof=0) for m in MAIN]
            cells = [pm(a, b) for a, b in zip(mu, sd)]
            cols[key] = bold_best(cells, [None if m == "prior" else x for m, x in zip(MAIN, mu)], hi)
        for i, m in enumerate(MAIN):
            if not (dw.method == m).any():
                continue
            lines.append(LABEL[m] + " & " + " & ".join(cols[k][i] for k, _, _ in mets) + " \\\\")
        lines.append("\\midrule")
    lines = lines[:-1]
    body = ("\\begin{tabular}{l" + "c" * len(mets) + "}\n\\toprule\nMethod & " +
            " & ".join(h for _, h, _ in mets) + " \\\\\n\\midrule\n" + "\n".join(lines) +
            "\n\\bottomrule\n\\end{tabular}\n")
    write("tab_main", body)


def tab_early(df):
    d = df[df.scenario == "none"]
    meths = [m for m in MAIN if m != "prior"]
    rows = {m: [] for m in meths}
    for w in CUTOFF_WEEKS:
        dw = d[d.week == w]
        mu = [dw[dw.method == m].macro_f1.mean() for m in meths]
        sd = [dw[dw.method == m].macro_f1.std(ddof=0) for m in meths]
        cells = bold_best([pm(a, b) for a, b in zip(mu, sd)], mu)
        for m, c in zip(meths, cells):
            rows[m].append(c)
    lines = [LABEL[m] + " & " + " & ".join(rows[m]) + " \\\\" for m in meths]
    n = d[d.method == "profuse"].groupby("week").size()
    body = ("\\begin{tabular}{l" + "c" * len(CUTOFF_WEEKS) + "}\n\\toprule\nMethod & " +
            " & ".join(f"Week {w}" for w in CUTOFF_WEEKS) + " \\\\\n\\midrule\n" +
            "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("tab_early", body)


def tab_ablation(df, weeks=(4, 12, 25)):
    d = df[df.scenario == "none"]
    ref = d[d.method == "profuse"].set_index(["week", "seed"]).macro_f1
    lines = []
    for v, lab in ABL:
        x = d[d.method == v]
        if x.empty:
            continue
        cells = []
        for w in weeks:
            xw = x[x.week == w].macro_f1
            cells.append(pm(xw.mean(), xw.std(ddof=0)))
        allw = x.groupby("week").macro_f1.mean()
        delta = (x.set_index(["week", "seed"]).macro_f1 - ref).dropna()
        dm = 100 * delta.mean() if v != "profuse" else 0.0
        cells.append(f"{100*allw.mean():.1f}")
        cells.append("--" if v == "profuse" else f"{dm:+.1f}")
        lines.append(lab + " & " + " & ".join(cells) + " \\\\")
        if v in ("profuse", "no_mtl", "drop_s3"):
            lines.append("\\midrule")
    while lines and lines[-1] == "\\midrule":
        lines.pop()
    body = ("\\begin{tabular}{l" + "c" * (len(weeks) + 2) + "}\n\\toprule\nVariant & " +
            " & ".join(f"Week {w}" for w in weeks) +
            " & Mean (6 weeks) & $\\Delta$ vs.\\ full \\\\\n\\midrule\n" +
            "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("tab_ablation", body)


def tab_robust(df, week=12):
    sc = [("none", "All sources"), ("miss_s2", "S2 missing"), ("miss_s3", "S3 missing"),
          ("miss_s2s3", "S1 only"), ("rand50", "50\\% random")]
    meths = ["lr", "hgb", "late_hgb", "tabmlp", "concat", "no_moddrop", "profuse"]
    lab = dict(LABEL, no_moddrop="ProFuse w/o source dropout")
    d = df[df.week == week]
    cols = {}
    for s, _ in sc:
        mu = [d[(d.method == m) & (d.scenario == s)].macro_f1.mean() for m in meths]
        sd = [d[(d.method == m) & (d.scenario == s)].macro_f1.std(ddof=0) for m in meths]
        cols[s] = bold_best([pm(a, b) for a, b in zip(mu, sd)], mu)
    lines = [lab[m] + " & " + " & ".join(cols[s][i] for s, _ in sc) + " \\\\"
             for i, m in enumerate(meths)]
    body = ("\\begin{tabular}{l" + "c" * len(sc) + "}\n\\toprule\nMethod & " +
            " & ".join(h for _, h in sc) + " \\\\\n\\midrule\n" + "\n".join(lines) +
            "\n\\bottomrule\n\\end{tabular}\n")
    write("tab_robust", body)


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def tab_stats(df):
    d = df[df.scenario == "none"]
    ref = d[d.method == "profuse"].set_index(["week", "seed"])
    rows = []
    for m in ["lr", "rf", "hgb", "late_hgb", "tabmlp", "concat"]:
        x = d[d.method == m].set_index(["week", "seed"])
        for met in ("macro_f1", "qwk"):
            j = ref[[met]].join(x[[met]], rsuffix="_b", how="inner")
            if len(j) < 5:
                continue
            diff = j[met] - j[met + "_b"]
            p = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
            rows.append({"m": m, "met": met, "n": len(j), "delta": 100 * diff.mean(),
                         "wins": int((diff > 0).sum()), "p": p})
    if not rows:
        raise ValueError("no paired results")
    r = pd.DataFrame(rows)
    r["p_holm"] = holm(r.p.to_numpy())
    lines = []
    for _, x in r.iterrows():
        met = "Macro-F1" if x.met == "macro_f1" else "QWK"
        ptxt = lambda v: "$<$0.001" if v < 0.001 else f"{v:.3f}"
        lines.append(f"{LABEL[x.m]} & {met} & {x.n} & {x.delta:+.2f} & {x.wins}/{x.n} & "
                     f"{ptxt(x.p)} & {ptxt(x.p_holm)} \\\\")
    body = ("\\begin{tabular}{llccccc}\n\\toprule\nBaseline & Metric & Pairs & "
            "$\\Delta$ (points) & ProFuse wins & $p$ (Wilcoxon) & $p$ (Holm) \\\\\n\\midrule\n" +
            "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("tab_stats", body)
    r.to_csv(RESULTS / "oulad" / "stats_tests.csv", index=False)


def tab_profiles(week=12):
    P = RESULTS / "oulad" / "profiles"
    q = pd.read_csv(P / f"profile_quality_w{week}.csv")
    lines = []
    for sp, lab in (("raw_features", "Raw aggregate features"), ("profuse_z", "ProFuse profile $z$")):
        for k in (3, 5, 8):
            x = q[(q.space == sp) & (q.K == k)]
            lines.append(f"{lab} & {k} & {x.silhouette.mean():.3f} & {x.nmi_outcome.mean():.3f}"
                         f"$\\pm${x.nmi_outcome.std(ddof=0):.3f} & {x.ari_outcome.mean():.3f} & "
                         f"{x.stability_ari.mean():.3f} \\\\")
        lines.append("\\midrule")
    body = ("\\begin{tabular}{lccccc}\n\\toprule\nProfile space & $K$ & Silhouette & "
            "NMI (outcome) & ARI (outcome) & Stability (ARI) \\\\\n\\midrule\n" +
            "\n".join(lines[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")
    write("tab_profile_quality", body)
    dsc = pd.read_csv(P / f"profile_description_w{week}.csv")
    lines = []
    for _, x in dsc.iterrows():
        lines.append(f"{x.profile} & {100*x.share:.1f} & {x.clicks:.0f} & {x.active_days:.1f} & "
                     f"{x.mean_score:.1f} & {100*x.submit_rate:.1f} & {x.a_s1:.2f}/{x.a_s2:.2f}/{x.a_s3:.2f} & "
                     f"{100*x.Withdrawn:.1f} & {100*x.Fail:.1f} & {100*x.Pass:.1f} & {100*x.Distinction:.1f} \\\\")
    body = ("\\begin{tabular}{lcccccccccc}\n\\toprule\n"
            "Profile & Share & Clicks & Active days & Mean score & Submitted & "
            "$\\alpha$ (S1/S2/S3) & Wdr. & Fail & Pass & Dist. \\\\\n"
            " & (\\%) & (to wk " + str(week) + ") & & (0--100) & (\\%) & & (\\%) & (\\%) & (\\%) & (\\%) \\\\\n"
            "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("tab_profile_desc", body)


KT = [("skill_mean", "Per-skill mean"), ("pfa", "PFA (logistic)"), ("dkt", "DKT (P)"),
      ("pb_kt", "ProFuse-KT, P+B"), ("pc_kt", "ProFuse-KT, P+C"),
      ("concat_kt", "Concatenation, P+B+C"), ("profuse_kt", "\\textbf{ProFuse-KT, P+B+C}")]


def tab_assist():
    df = assist_results()
    if df.empty:
        raise ValueError("no ASSISTments results")
    mets = [("auc", True), ("acc", True), ("rmse", False), ("mastery_rho", True), ("mastery_auc", True)]
    cols = {}
    for k, hi in mets:
        mu = [df[df.model == m][k].mean() for m, _ in KT]
        sd = [df[df.model == m][k].std(ddof=0) for m, _ in KT]
        dd = 1 if k != "mastery_rho" else 3
        sc = 100 if k != "mastery_rho" else 1
        cols[k] = bold_best([pm(a, b, sc, dd) for a, b in zip(mu, sd)], mu, hi)
    lines = [lab + " & " + " & ".join(cols[k][i] for k, _ in mets) + " \\\\"
             for i, (m, lab) in enumerate(KT) if (df.model == m).any()]
    body = ("\\begin{tabular}{lccccc}\n\\toprule\nModel & AUC & Acc. & RMSE & "
            "Mastery $\\rho$ & Mastery AUC \\\\\n\\midrule\n" + "\n".join(lines) +
            "\n\\bottomrule\n\\end{tabular}\n")
    write("tab_assist", body)


XL = {"prior": "Class prior", "lr": "Logistic regression", "rf": "Random forest",
      "hgb": "Gradient boosting (HGB)", "mlp": "MLP, early fusion",
      "profuse_nogate": "ProFuse-Tab w/o gate", "profuse": "\\textbf{ProFuse-Tab}",
      "only_D": "D only", "only_A": "A only", "only_B": "B only", "only_F": "F only",
      "drop_D": "w/o D", "drop_A": "w/o A", "drop_B": "w/o B", "drop_F": "w/o F"}


def tab_xapi():
    df = xapi_results()
    if df.empty:
        raise ValueError("no xAPI results")
    mets = [("acc", True), ("macro_f1", True), ("qwk", True), ("auc_risk", True)]
    order = [m for m in XL if (df.method == m).any()]
    groups = [order[:7], order[7:]]
    lines = []
    for grp in groups:
        cols = {}
        for k, hi in mets:
            mu = [df[df.method == m][k].mean() for m in grp]
            sd = [df[df.method == m][k].std(ddof=0) for m in grp]
            cells = [pm(a, b) for a, b in zip(mu, sd)]
            cols[k] = bold_best(cells, [None if m == "prior" else x for m, x in zip(grp, mu)], hi) \
                if grp is groups[0] else cells
        for i, m in enumerate(grp):
            lines.append(XL[m] + " & " + " & ".join(cols[k][i] for k, _ in mets) + " \\\\")
        lines.append("\\midrule")
    body = ("\\begin{tabular}{lcccc}\n\\toprule\nMethod & Acc. & Macro-F1 & QWK & AUC$_{low}$ \\\\\n"
            "\\midrule\n" + "\n".join(lines[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")
    write("tab_xapi", body)


def tab_data():
    from oulad_data import load_cutoff
    lines = []
    for w in CUTOFF_WEEKS:
        d = load_cutoff(w)
        tr, te = ~d["is_test"], d["is_test"]
        cnt = np.bincount(d["y"][te], minlength=4)
        lines.append(f"{w} & {tr.sum():,} & {te.sum():,} & " +
                     " & ".join(f"{c:,}" for c in cnt) +
                     f" & {100*d['avail'][:,1].mean():.1f} & {100*d['avail'][:,2].mean():.1f} \\\\")
    body = ("\\begin{tabular}{ccccccccc}\n\\toprule\nCutoff & Train & Test & "
            "\\multicolumn{4}{c}{Test outcomes (Wdr./Fail/Pass/Dist.)} & S2 avail. & S3 avail. \\\\\n"
            "week & enrolments & enrolments & & & & & (\\%) & (\\%) \\\\\n\\midrule\n" +
            "\n".join(lines).replace(",", "{,}") + "\n\\bottomrule\n\\end{tabular}\n")
    write("tab_oulad_cutoffs", body)


def main():
    df = None
    try:
        df = oulad_results()
    except Exception as e:
        print("no OULAD results:", e)
    jobs = [("data", tab_data)]
    if df is not None and not df.empty:
        jobs += [("main", lambda: tab_main(df)), ("early", lambda: tab_early(df)),
                 ("ablation", lambda: tab_ablation(df)), ("robust", lambda: tab_robust(df)),
                 ("stats", lambda: tab_stats(df))]
    jobs += [("profiles", tab_profiles), ("assist", tab_assist), ("xapi", tab_xapi)]
    for n, f in jobs:
        try:
            f()
        except Exception as e:
            print(f"skip {n}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
