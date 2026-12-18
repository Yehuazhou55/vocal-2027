"""Generate every data figure of the paper into ../paper/figs/.
A figure whose inputs are not yet available is skipped with a message, so the
script can be run at any stage. Usage: python make_figures.py [--only name ...]
"""
import argparse
import json
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CACHE, CUTOFF_WEEKS, FIGS, OULAD_CLASSES, RESULTS
from results_io import assist_results, oulad_results, xapi_results

FIGS.mkdir(parents=True, exist_ok=True)
# reference categorical palette (light mode), fixed order
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OUTCOME_C = {"Withdrawn": "#e34948", "Fail": "#eda100", "Pass": "#2a78d6", "Distinction": "#008300"}
SRC_C = {"S1": C[0], "S2": C[1], "S3": C[2]}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
METHOD_LABEL = {"lr": "LR", "rf": "RF", "hgb": "HGB", "late_hgb": "Late-HGB",
                "tabmlp": "MLP (early)", "concat": "Concat fusion", "profuse": "ProFuse"}
METHOD_ORDER = ["lr", "rf", "hgb", "late_hgb", "tabmlp", "concat", "profuse"]
METHOD_C = dict(zip(METHOD_ORDER, C[:7]))
METHOD_C["profuse"] = C[7]


def panel_label(ax, s):
    ax.text(-0.14, 1.06, s, transform=ax.transAxes, fontweight="bold", fontsize=10,
            va="bottom", color=INK)


def save(fig, name):
    fig.savefig(FIGS / f"{name}.pdf")
    fig.savefig(FIGS / f"{name}.png", dpi=200)
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------------ data figures
def fig_eda_grid():
    z = np.load(CACHE / "oulad_base.npz", allow_pickle=True)
    clicks, y, acts = z["clicks"], z["y"], list(z["acts"])
    top = np.argsort(-clicks.sum((0, 1)))[:9]
    weeks = np.arange(clicks.shape[1]) - 1
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.0), sharex=True)
    for ax, a, lab in zip(axes.flat, top, "abcdefghi"):
        for ci, c in enumerate(OULAD_CLASSES):
            m = clicks[y == ci, 1:, a].mean(0)
            ax.plot(weeks[1:], m, color=OUTCOME_C[c], lw=1.6, label=c)
        ax.set_title(f"({lab}) {acts[a]}", loc="left")
        ax.set_yscale("log") if clicks[:, 1:, a].mean() > 0 else None
    for ax in axes[-1]:
        ax.set_xlabel("Week of presentation")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean clicks / learner")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "fig_eda_grid")


def fig_sources():
    from oulad_data import load_cutoff
    av = []
    for w in CUTOFF_WEEKS:
        d = load_cutoff(w)
        av.append(d["avail"].mean(0))
    av = np.array(av)
    d = load_cutoff(12)
    t, y = d["tab"], d["y"]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5))
    ax = axes[0]
    for j, s in enumerate(["S1", "S2", "S3"]):
        ax.plot(CUTOFF_WEEKS, 100 * av[:, j], marker="o", ms=4, color=SRC_C[s], label=s)
    ax.set_xlabel("Cutoff week"); ax.set_ylabel("Learners with source (%)")
    ax.set_ylim(75, 101); ax.legend(loc="lower right"); panel_label(ax, "(a)")
    for ax, col, lab, ttl in ((axes[1], "s2_clk_total", "log(1+clicks)", "(b)"),
                              (axes[2], "s3_mean_score", "Mean assessment score", "(c)")):
        data = [t[col][y == i].dropna().to_numpy() for i in range(4)]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False,
                        medianprops=dict(color=INK, lw=1.2))
        for b, c in zip(bp["boxes"], OULAD_CLASSES):
            b.set_facecolor(OUTCOME_C[c]); b.set_alpha(0.75); b.set_edgecolor(INK2)
        ax.set_xticks(range(1, 5), ["Wdr", "Fail", "Pass", "Dist"])
        ax.set_ylabel(lab); panel_label(ax, ttl)
    axes[1].set_title("Engagement by outcome (week 12)", loc="left")
    axes[2].set_title("Assessment by outcome (week 12)", loc="left")
    fig.tight_layout()
    save(fig, "fig_sources")


def _main(df):
    return df[df.scenario == "none"]


def fig_early(df):
    d = _main(df)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))
    for ax, met, lab, pl in zip(axes, ["macro_f1", "qwk", "auc_risk"],
                                ["Macro-F1", "Quadratic weighted kappa", "AUC (at-risk)"],
                                "abc"):
        for m in METHOD_ORDER:
            g = d[d.method == m].groupby("week")[met]
            if g.ngroups == 0:
                continue
            mu, sd = g.mean(), g.std(ddof=0).fillna(0)
            lw = 2.4 if m == "profuse" else 1.4
            ax.plot(mu.index, mu, marker="o", ms=3.5, lw=lw, color=METHOD_C[m],
                    label=METHOD_LABEL[m], zorder=3 if m == "profuse" else 2)
            ax.fill_between(mu.index, mu - sd, mu + sd, color=METHOD_C[m], alpha=0.15, lw=0)
        ax.set_xlabel("Cutoff week"); ax.set_ylabel(lab); panel_label(ax, f"({pl})")
        ax.set_xticks(CUTOFF_WEEKS)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, "fig_early_prediction")


ABL = ["no_xattn", "mean_pool", "concat", "no_moddrop", "no_mtl",
       "drop_s1", "drop_s2", "drop_s3", "only_s1", "only_s2", "only_s3"]
ABL_LABEL = {"no_xattn": "w/o cross-source attn", "mean_pool": "mean pooling (no gate)",
             "concat": "concatenation fusion", "no_moddrop": "w/o source dropout",
             "no_mtl": "w/o score head", "drop_s1": "w/o S1 profile",
             "drop_s2": "w/o S2 behaviour", "drop_s3": "w/o S3 assessment",
             "only_s1": "S1 only", "only_s2": "S2 only", "only_s3": "S3 only"}


def fig_ablation(df):
    d = _main(df)
    ref = d[d.method == "profuse"].set_index(["week", "seed"]).macro_f1
    M = np.full((len(ABL), len(CUTOFF_WEEKS)), np.nan)
    for i, v in enumerate(ABL):
        x = d[d.method == v].set_index(["week", "seed"]).macro_f1
        delta = (x - ref).dropna().groupby(level=0).mean()
        for j, w in enumerate(CUTOFF_WEEKS):
            if w in delta.index:
                M[i, j] = 100 * delta[w]
    if np.isnan(M).all():
        raise FileNotFoundError("no ablation results")
    lim = np.nanmax(np.abs(M))
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", ["#c0392b", "#f3f2ef", "#2a78d6"])
    im = ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(CUTOFF_WEEKS)), [f"w{w}" for w in CUTOFF_WEEKS])
    ax.set_yticks(range(len(ABL)), [ABL_LABEL[v] for v in ABL])
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=7,
                        color=INK)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("$\\Delta$ macro-F1 vs. ProFuse (points)")
    ax.set_xlabel("Cutoff week")
    fig.tight_layout()
    save(fig, "fig_ablation_heatmap")


SCEN = ["none", "miss_s1", "miss_s2", "miss_s3", "miss_s2s3", "rand50", "struct_s3"]
SCEN_LABEL = {"none": "all", "miss_s1": "no S1", "miss_s2": "no S2", "miss_s3": "no S3",
              "miss_s2s3": "S1 only", "rand50": "50% rand.", "struct_s3": "S3 absent\n(BBB, FFF)"}


def fig_robust(df):
    meths = ["lr", "hgb", "hgb_avail", "late_hgb", "concat", "no_moddrop", "profuse"]
    lab = dict(METHOD_LABEL, no_moddrop="ProFuse w/o dropout", hgb_avail="HGB-avail")
    col = dict(METHOD_C, no_moddrop=C[6], hgb_avail="#8a6a4a")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    w = 12
    bw = 0.8 / len(meths)
    for k, m in enumerate(meths):
        vals = [df[(df.method == m) & (df.week == w) & (df.scenario == s)].macro_f1.mean()
                for s in SCEN]
        ax.bar(np.arange(len(SCEN)) + (k - len(meths) / 2 + 0.5) * bw, vals, bw * 0.9,
               color=col[m], label=lab[m])
    ax.set_xticks(range(len(SCEN)), [SCEN_LABEL[s] for s in SCEN])
    ax.set_ylabel("Macro-F1 (week 12)"); panel_label(ax, "(a)")
    ax.legend(ncol=4, loc="upper right", bbox_to_anchor=(1.0, 1.3), fontsize=6.5)
    ax = axes[1]
    for m in meths:
        r = []
        for wk in CUTOFF_WEEKS:
            a = df[(df.method == m) & (df.week == wk) & (df.scenario == "miss_s3")].macro_f1.mean()
            b = df[(df.method == m) & (df.week == wk) & (df.scenario == "none")].macro_f1.mean()
            r.append(100 * a / b)
        ax.plot(CUTOFF_WEEKS, r, marker="o", ms=3.5, color=col[m], label=lab[m],
                lw=2.4 if m == "profuse" else 1.4)
    ax.set_xlabel("Cutoff week"); ax.set_ylabel("Macro-F1 retained without S3 (%)")
    ax.set_xticks(CUTOFF_WEEKS); panel_label(ax, "(b)")
    fig.tight_layout()
    save(fig, "fig_robustness")


def _npz(method, w, s):
    return np.load(RESULTS / "oulad" / "neural" / f"{method}_w{w}_s{s}.npz")


def fig_gates():
    from common import SEEDS
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))
    A = []
    for w in CUTOFF_WEEKS:
        a = [_npz("profuse", w, s)["alpha"].mean(0) for s in SEEDS
             if (RESULTS / "oulad" / "neural" / f"profuse_w{w}_s{s}.npz").exists()]
        A.append(np.mean(a, 0))
    A = np.array(A)
    ax = axes[0]
    for j, s in enumerate(["S1", "S2", "S3"]):
        ax.plot(CUTOFF_WEEKS, A[:, j], marker="o", ms=4, color=SRC_C[s], label=s)
    ax.set_xlabel("Cutoff week"); ax.set_ylabel("Mean source weight $\\alpha$")
    ax.set_xticks(CUTOFF_WEEKS); ax.legend(); panel_label(ax, "(a)")
    z = _npz("profuse", 12, 0)
    ax = axes[1]
    bw = 0.25
    for j, s in enumerate(["S1", "S2", "S3"]):
        vals = [z["alpha"][z["y"] == i, j].mean() for i in range(4)]
        ax.bar(np.arange(4) + (j - 1) * bw, vals, bw * 0.9, color=SRC_C[s], label=s)
    ax.set_xticks(range(4), ["Wdr", "Fail", "Pass", "Dist"])
    ax.set_ylabel("Mean $\\alpha$ (week 12)"); panel_label(ax, "(b)")
    z = _npz("profuse", 25, 0)
    ax = axes[2]
    wt = z["w_time"].astype(np.float32)
    for i, c in enumerate(OULAD_CLASSES):
        ax.plot(np.arange(wt.shape[1]) - 1, wt[z["y"] == i].mean(0), color=OUTCOME_C[c],
                lw=1.5, label=c)
    ax.set_xlabel("Week (−1 = before start)"); ax.set_ylabel("Temporal attention (week 25)")
    ax.legend(fontsize=7); panel_label(ax, "(c)")
    fig.tight_layout()
    save(fig, "fig_gates")


def fig_profiles():
    P = RESULTS / "oulad" / "profiles"
    pr = np.load(P / "profile_projection_w12.npz")
    q = pd.read_csv(P / "profile_quality_w12.csv")
    desc = pd.read_csv(P / "profile_description_w12.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
    ax = axes[0]
    rng = np.random.default_rng(0)
    sub = rng.choice(len(pr["xy"]), min(3000, len(pr["xy"])), replace=False)
    K = desc.shape[0]
    pc = ["#e34948", "#eb6834", "#eda100", "#1baf7a", "#2a78d6", "#6250d6", "#e87ba4", "#008300"]
    for k in range(K):
        m = sub[pr["profile"][sub] == k]
        ax.scatter(pr["xy"][m, 0], pr["xy"][m, 1], s=4, color=pc[k], alpha=0.6,
                   label=f"P{k+1}", lw=0)
    ax.set_xlabel("PC1 of fused profile $z$"); ax.set_ylabel("PC2")
    ax.legend(markerscale=3, ncol=3, fontsize=7, loc="upper left", bbox_to_anchor=(0, 1.3),
              handletextpad=0.1, columnspacing=0.6); panel_label(ax, "(a)")
    ax = axes[1]
    bottom = np.zeros(K)
    for c in OULAD_CLASSES:
        ax.bar(desc.profile, desc[c], bottom=bottom, color=OUTCOME_C[c], label=c,
               edgecolor="white", lw=0.8)
        bottom += desc[c].to_numpy()
    ax.set_ylabel("Share of learners"); ax.legend(fontsize=7, loc="upper left",
                                                   bbox_to_anchor=(0, 1.28), ncol=2)
    panel_label(ax, "(b)")
    ax = axes[2]
    for sp, c, lab in (("profuse_z", C[7], "fused $z$"), ("raw_features", C[0], "raw features")):
        g = q[q.space == sp].groupby("K").nmi_outcome
        ax.errorbar(g.mean().index, g.mean(), yerr=g.std(ddof=0), color=c, marker="o",
                    ms=4, capsize=2, label=lab)
    ax.set_xlabel("Number of profiles $K$"); ax.set_ylabel("NMI with final result")
    ax.legend(); panel_label(ax, "(c)")
    fig.tight_layout()
    save(fig, "fig_profiles")


def fig_calibration():
    from sklearn.metrics import confusion_matrix
    meths = [("lr", "classical"), ("hgb", "classical"), ("profuse", "neural")]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9))
    for k, (m, kind) in enumerate(meths):
        z = np.load(RESULTS / "oulad" / kind / f"{m}_w12_s0.npz")
        p, y = z["prob"].astype(np.float64), z["y"]
        conf, pred = p.max(1), p.argmax(1)
        bins = np.linspace(0, 1, 11)
        xs, ys, ns = [], [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            s = (conf > lo) & (conf <= hi)
            if s.sum() >= 20:
                xs.append(conf[s].mean()); ys.append((pred[s] == y[s]).mean()); ns.append(s.sum())
        ax = axes[0, k]
        ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
        ax.plot(xs, ys, marker="o", ms=4, color=METHOD_C[m])
        ax.set_xlim(0.2, 1); ax.set_ylim(0.2, 1)
        ax.set_title(f"({'abc'[k]}) {METHOD_LABEL[m]} reliability", loc="left")
        ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy")
        cm = confusion_matrix(y, pred, normalize="true")
        ax = axes[1, k]
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.55 else INK)
        t = ["Wdr", "Fail", "Pass", "Dist"]
        ax.set_xticks(range(4), t); ax.set_yticks(range(4), t)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"({'def'[k]}) {METHOD_LABEL[m]} confusion", loc="left")
    fig.tight_layout()
    save(fig, "fig_calibration_confusion")


KT_LABEL = {"skill_mean": "Skill mean", "pfa": "PFA", "dkt": "DKT (P)",
            "pb_kt": "ProFuse-KT (P+B)", "pc_kt": "ProFuse-KT (P+C)",
            "concat_kt": "Concat (P+B+C)", "profuse_kt": "ProFuse-KT (P+B+C)"}
KT_ORDER = ["skill_mean", "pfa", "dkt", "pb_kt", "pc_kt", "concat_kt", "profuse_kt"]


def fig_assist():
    df = assist_results()
    if df.empty:
        raise FileNotFoundError("no ASSISTments results")
    names = json.load(open(RESULTS / "assist" / "data_stats.json"))
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), gridspec_kw={"width_ratios": [1.1, 1.2, 1]})
    ax = axes[0]
    order = [m for m in KT_ORDER if m in set(df.model)]
    mu = df.groupby("model").auc.mean().reindex(order)
    sd = df.groupby("model").auc.std(ddof=0).reindex(order).fillna(0)
    ax.barh(range(len(order)), mu, xerr=sd, color=[C[7] if m == "profuse_kt" else C[0] for m in order],
            height=0.65, capsize=2)
    ax.set_yticks(range(len(order)), [KT_LABEL[m] for m in order])
    ax.set_xlim(0.6, max(mu) + 0.03); ax.set_xlabel("Test AUC"); panel_label(ax, "(a)")
    z = np.load(RESULTS / "assist" / "profuse_kt_s0_mastery.npz")
    prof = z["profiles"]
    D = np.load(CACHE / "assist.npz", allow_pickle=True)
    freq = np.bincount(D["skill"], minlength=prof.shape[1])
    top = np.argsort(-freq)[:20]
    rng = np.random.default_rng(1)
    rows = rng.choice(len(prof), min(30, len(prof)), replace=False)
    M = prof[np.ix_(rows, top)]
    M = M[np.argsort(M.mean(1))]
    ax = axes[1]
    im = ax.imshow(M.T, cmap="Blues", vmin=0, vmax=1, aspect="auto"); ax.grid(False)
    ax.set_yticks(range(len(top)), [str(D["skill_names"][s])[:22] for s in top], fontsize=5.5)
    ax.set_xlabel("Test learners (sorted by mean mastery)"); ax.set_xticks([])
    fig.colorbar(im, ax=ax, shrink=0.85, label="Predicted mastery")
    panel_label(ax, "(b)")
    ax = axes[2]
    p, o = z["pred"], z["obs"]
    bins = np.quantile(p, np.linspace(0, 1, 11))
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, 9)
    bx = [p[idx == b].mean() for b in range(10)]
    by = [o[idx == b].mean() for b in range(10)]
    ax.plot([0, 1], [0, 1], ls="--", color=INK2, lw=1)
    ax.plot(bx, by, marker="o", ms=4, color=C[7])
    ax.set_xlabel("Predicted mastery")
    ax.set_ylabel("Later observed accuracy"); panel_label(ax, "(c)")
    fig.tight_layout()
    save(fig, "fig_assist")


XAPI_ORDER = ["prior", "lr", "rf", "hgb", "mlp", "profuse_nogate", "profuse",
              "only_D", "only_A", "only_B", "only_F", "drop_D", "drop_A", "drop_B", "drop_F"]


def fig_xapi():
    df = xapi_results()
    if df.empty:
        raise FileNotFoundError("no xAPI results")
    from run_xapi import SOURCES
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    order = [m for m in XAPI_ORDER if m in set(df.method)]
    mu = df.groupby("method").macro_f1.mean().reindex(order)
    sd = df.groupby("method").macro_f1.std(ddof=0).reindex(order)
    cols = [C[7] if m == "profuse" else (C[2] if m.startswith(("only", "drop")) else C[0])
            for m in order]
    ax.bar(range(len(order)), mu, yerr=sd, color=cols, capsize=2, width=0.7)
    ax.set_xticks(range(len(order)), order, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("Macro-F1 (5$\\times$5-fold CV)"); ax.set_ylim(0, 1); panel_label(ax, "(a)")
    a = np.load(RESULTS / "xapi" / "xapi_profuse_alpha.npy")
    ax = axes[1]
    bw = 0.2
    for j, s in enumerate(SOURCES):
        vals = [a[a[:, -1] == k, j].mean() for k in range(3)]
        ax.bar(np.arange(3) + (j - 1.5) * bw, vals, bw * 0.9, color=C[j], label=s)
    ax.set_xticks(range(3), ["Low", "Middle", "High"])
    ax.set_ylabel("Mean source weight $\\alpha$"); ax.legend(ncol=4, fontsize=7)
    panel_label(ax, "(b)")
    fig.tight_layout()
    save(fig, "fig_xapi")


def fig_training():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for k, w in enumerate([4, 12, 25]):
        r = json.load(open(RESULTS / "oulad" / "neural" / f"profuse_w{w}_s0.json"))
        h = pd.DataFrame(r["history"])
        axes[0].plot(h.epoch, h.loss, color=C[k], label=f"week {w}")
        axes[1].plot(h.epoch, h.val_macro_f1, color=C[k], label=f"week {w}")
        b = h.val_macro_f1.idxmax()
        axes[1].scatter(h.epoch[b], h.val_macro_f1[b], color=C[k], s=25, zorder=3)
    axes[0].set_ylabel("Training loss"); axes[1].set_ylabel("Validation macro-F1")
    for ax, l in zip(axes, "ab"):
        ax.set_xlabel("Epoch"); ax.legend(); panel_label(ax, f"({l})")
    fig.tight_layout()
    save(fig, "fig_training")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    df = None
    try:
        df = oulad_results()
    except Exception:
        pass
    jobs = {
        "eda": fig_eda_grid, "sources": fig_sources,
        "early": lambda: fig_early(df), "ablation": lambda: fig_ablation(df),
        "robust": lambda: fig_robust(df), "gates": fig_gates, "profiles": fig_profiles,
        "calibration": fig_calibration, "assist": fig_assist, "xapi": fig_xapi,
        "training": fig_training,
    }
    for name, f in jobs.items():
        if a.only and name not in a.only:
            continue
        try:
            f()
        except (FileNotFoundError, KeyError, ValueError, OSError) as e:
            print(f"skip {name}: {type(e).__name__}: {e}")
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    main()
