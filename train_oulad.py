"""Train ProFuse, its ablation and sensitivity variants and the neural baselines
on OULAD for every (cutoff week, seed); evaluate on the held-out presentation,
also with sources removed at test time (robustness to missing sources).

Usage examples
  python train_oulad.py                          # all variants, all weeks (server)
  python train_oulad.py --weeks 12 --seeds 0 --variants profuse --epochs 5   # smoke test
  python train_oulad.py --workers 4              # 4 parallel jobs on one GPU
  python train_oulad.py --test-pres 2013J --weeks 12 25 --variants profuse concat
Results: results/oulad/neural/<variant>_w<week>_s<seed>.json (+ .npz outputs);
for another test presentation: results/oulad/lopo_<pres>/neural/...
"""
import argparse
import itertools
import multiprocessing as mp
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

from common import (CUTOFF_WEEKS, RESULTS, SEEDS, classification_metrics,
                    get_device, save_json, set_seed)
from models import ProFuse, TabMLP

DEFAULT_TEST = "2014J"

VARIANTS = {
    "profuse":    {},
    "no_xattn":   {"xattn": False},
    "mean_pool":  {"fusion": "mean"},
    "concat":     {"fusion": "concat", "xattn": False},
    "no_moddrop": {"moddrop": 0.0},
    "no_mtl":     {"mtl": False},
    "only_s1":    {"sources": (0,)},
    "only_s2":    {"sources": (1,)},
    "only_s3":    {"sources": (2,)},
    "drop_s1":    {"sources": (1, 2)},
    "drop_s2":    {"sources": (0, 2)},
    "drop_s3":    {"sources": (0, 1)},
    "profuse_ord": {"ordinal": True},          # CORAL ordinal head
    "tabmlp":     {},                          # early fusion of aggregate features
    "tabmlp_avail": {},                        # + availability indicators + source dropout
    # sensitivity (run at week 12)
    "rho_0.1": {"moddrop": 0.1}, "rho_0.3": {"moddrop": 0.3}, "rho_0.5": {"moddrop": 0.5},
    "lam_0.3": {"lam": 0.3}, "lam_3": {"lam": 3.0},
    "d_32": {"d": 32}, "d_128": {"d": 128},
    "heads_2": {"heads": 2}, "heads_8": {"heads": 8},
}
MAIN_VARIANTS = ["profuse", "no_xattn", "mean_pool", "concat", "no_moddrop", "no_mtl",
                 "only_s1", "only_s2", "only_s3", "drop_s1", "drop_s2", "drop_s3",
                 "profuse_ord", "tabmlp", "tabmlp_avail"]
SENS_VARIANTS = ["rho_0.1", "rho_0.3", "rho_0.5", "lam_0.3", "lam_3",
                 "d_32", "d_128", "heads_2", "heads_8"]
TABULAR = ("tabmlp", "tabmlp_avail")

HP = dict(d=64, dropout=0.2, lr=1e-3, wd=1e-4, batch=256, max_epochs=60, patience=8,
          moddrop=0.2, lam=1.0, val_frac=0.15)


def out_dir(test_pres):
    if test_pres == DEFAULT_TEST:
        return RESULTS / "oulad" / "neural"
    return RESULTS / "oulad" / f"lopo_{test_pres}" / "neural"


def split_indices(data, seed):
    tr = np.where(~data["is_test"])[0]
    te = np.where(data["is_test"])[0]
    tr, va = train_test_split(tr, test_size=HP["val_frac"], random_state=seed,
                              stratify=data["y"][tr])
    return tr, va, te


def prepare(data, tr):
    """Standardise with training statistics only."""
    s1 = data["s1"].copy()
    k = data["s1_n_num"]
    mu, sd = s1[tr, :k].mean(0), s1[tr, :k].std(0) + 1e-6
    s1[:, :k] = (s1[:, :k] - mu) / sd
    seq = data["seq"]
    m2, s2 = seq[tr].mean((0, 1)), seq[tr].std((0, 1)) + 1e-6
    seq = (seq - m2) / s2
    tab = data["tab"].to_numpy(np.float32)
    nan = np.isnan(tab)
    med = np.nanmedian(tab[tr], 0)
    med = np.where(np.isnan(med), 0, med)
    tab = np.where(nan, med, tab)
    mt, st = tab[tr].mean(0), tab[tr].std(0) + 1e-6
    tab = np.concatenate([(tab - mt) / st, nan[:, nan[tr].any(0)].astype(np.float32)], 1)
    score = np.nan_to_num(data["score"], nan=-1.0).astype(np.float32)
    return dict(s1=s1, seq=seq.astype(np.float32), items=data["items"],
                item_mask=data["item_mask"], avail=data["avail"], tab=tab,
                y=data["y"], score=score)


def to_t(arrs, idx, dev):
    return {k: torch.as_tensor(v[idx]).to(dev) for k, v in arrs.items()}


class TabView:
    """Tabular input with optional availability indicators. A removed source has
    its columns set to the training median (0 after standardisation) and, when
    indicators are used, its indicator set to 0."""

    def __init__(self, data, T, with_avail):
        from oulad_data import source_columns
        sc = source_columns(data["tab"])
        cols = list(data["tab"].columns)
        self.cols = [[cols.index(c) for c in sc[s]] for s in ("s1", "s2", "s3")]
        self.with_avail = with_avail
        self.T = T

    def x(self, idx, removed=None):
        tab = self.T["tab"][idx].copy()
        av = self.T["avail"][idx].copy()
        if removed is not None:
            for s in range(3):
                rows = removed[:, s]
                tab[np.ix_(rows, self.cols[s])] = 0.0
                av[rows, s] = False
        if self.with_avail:
            tab = np.concatenate([tab, av.astype(np.float32)], 1)
        return tab

    @property
    def dim(self):
        return self.T["tab"].shape[1] + (3 if self.with_avail else 0)


def drop_sources(avail, rho, rng):
    """Random source dropout: remove each available source with probability rho,
    keeping the original sources if all would be removed (any source, S1 included)."""
    m = rng.random(avail.shape) < rho
    new = avail & ~m
    keep = ~new.any(1)
    new[keep] = avail[keep]
    return new


@torch.no_grad()
def predict(model, T, idx, dev, tv=None, removed=None, bs=2048):
    model.eval()
    outs = {"prob": [], "score": [], "z": [], "alpha": [], "w_time": []}
    for i in range(0, len(idx), bs):
        sl = slice(i, i + bs)
        if tv is not None:
            xb = torch.as_tensor(tv.x(idx[sl], None if removed is None else removed[sl])).to(dev)
            outs["prob"].append(torch.softmax(model(xb), -1).cpu())
            continue
        b = to_t(T, idx[sl], dev)
        if removed is not None:
            b["avail"] &= ~torch.as_tensor(removed[sl], device=dev)
        o = model(b["s1"], b["seq"], b["items"], b["item_mask"], b["avail"])
        outs["prob"].append(torch.softmax(o["logits"], -1).cpu())
        for k in ("score", "z", "alpha", "w_time"):
            outs[k].append(o[k].cpu())
    return {k: torch.cat(v).numpy() for k, v in outs.items() if v}


def coral_loss(ord_logits, y, w):
    """Weighted binary cross-entropy on the K-1 cumulative targets 1[y > k]."""
    K1 = ord_logits.shape[1]
    tgt = (y.unsqueeze(1) > torch.arange(K1, device=y.device)).float()
    l = F.binary_cross_entropy_with_logits(ord_logits, tgt, reduction="none").sum(1)
    return (l * w[y]).sum() / w[y].sum()


def train_one(variant, week, seed, device="auto", max_epochs=None, quiet=True,
              test_pres=DEFAULT_TEST):
    from oulad_data import load_cutoff, scenario_masks
    out = out_dir(test_pres)
    path = out / f"{variant}_w{week}_s{seed}.json"
    if path.exists():
        return str(path)
    set_seed(seed)
    dev = get_device(device)
    data = load_cutoff(week, test_pres)
    tr, va, te = split_indices(data, seed)
    T = prepare(data, tr)
    cfg = dict(VARIANTS[variant])
    moddrop = cfg.pop("moddrop", HP["moddrop"])
    lam = cfg.pop("lam", HP["lam"])
    d = cfg.pop("d", HP["d"])
    tabular = variant in TABULAR
    tv = None
    if tabular:
        tv = TabView(data, T, with_avail=(variant == "tabmlp_avail"))
        model = TabMLP(tv.dim, p=HP["dropout"]).to(dev)
        moddrop = HP["moddrop"] if variant == "tabmlp_avail" else 0.0
    else:
        model = ProFuse(T["s1"].shape[1], T["seq"].shape[2], T["items"].shape[2],
                        d=d, p=HP["dropout"], **cfg).to(dev)
    ordinal = cfg.get("ordinal", False)
    mtl = cfg.get("mtl", True) and not tabular
    opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
    cnt = np.bincount(T["y"][tr], minlength=4)
    cw = torch.tensor((cnt.sum() / (4 * cnt)) ** 0.5, dtype=torch.float32, device=dev)

    best, best_state, wait, hist = -1, None, 0, []
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for ep in range(max_epochs or HP["max_epochs"]):
        model.train()
        perm = rng.permutation(tr)
        tot = 0.0
        for i in range(0, len(perm), HP["batch"]):
            bi = perm[i:i + HP["batch"]]
            y = torch.as_tensor(T["y"][bi]).to(dev)
            if tabular:
                removed = None
                if moddrop > 0:
                    av = T["avail"][bi]
                    removed = av & ~drop_sources(av, moddrop, rng)
                o = {"logits": model(torch.as_tensor(tv.x(bi, removed)).to(dev))}
            else:
                b = to_t(T, bi, dev)
                if moddrop > 0:
                    b["avail"] = torch.as_tensor(
                        drop_sources(T["avail"][bi], moddrop, rng)).to(dev)
                o = model(b["s1"], b["seq"], b["items"], b["item_mask"], b["avail"])
            if ordinal:
                loss = coral_loss(o["ord_logits"], y, cw)
            else:
                loss = F.cross_entropy(o["logits"], y, weight=cw)
            if mtl:
                ok = b["score"] >= 0
                if ok.any():
                    loss = loss + lam * F.mse_loss(o["score"][ok], b["score"][ok])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(bi)
        pv = predict(model, T, va, dev, tv)
        f1 = classification_metrics(pv["prob"], T["y"][va])["macro_f1"]
        hist.append({"epoch": ep, "loss": tot / len(tr), "val_macro_f1": f1})
        if not quiet:
            print(f"  ep {ep:2d} loss {tot/len(tr):.4f} val F1 {f1:.4f}")
        if f1 > best:
            best, wait = f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= HP["patience"]:
                break
    model.load_state_dict(best_state)
    train_time = time.time() - t0

    res = {"variant": variant, "week": week, "seed": seed, "test_pres": test_pres,
           "n_train": len(tr), "n_val": len(va), "n_test": len(te),
           "best_val_macro_f1": best, "epochs": len(hist), "train_time_s": train_time,
           "history": hist, "n_params": sum(p.numel() for p in model.parameters()),
           "scenarios": {}}
    yte = T["y"][te]
    saved = {}
    for name, removed in scenario_masks(data, te).items():
        p = predict(model, T, te, dev, tv, removed=None if name == "none" else removed)
        m = classification_metrics(p["prob"], yte)
        if "score" in p and mtl:
            ok = T["score"][te] >= 0
            m["score_mae"] = float(np.abs(p["score"][ok] - T["score"][te][ok]).mean() * 100)
        res["scenarios"][name] = m
        if name == "none":
            saved = p
    res["test"] = res["scenarios"]["none"]
    save_json(res, path)
    np.savez_compressed(path.with_suffix(".npz"), y=yte, test_idx=te,
                        **{k: v.astype(np.float16 if k in ("z", "w_time") else np.float32)
                           for k, v in saved.items()})
    return str(path)


def _job(args):
    v, w, s, dev, ep, pres = args
    torch.set_num_threads(1)
    t = time.time()
    out = train_one(v, w, s, dev, ep, test_pres=pres)
    print(f"[done] {pres} {v} w{w} s{s} {time.time()-t:.0f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=MAIN_VARIANTS)
    ap.add_argument("--weeks", nargs="+", type=int, default=CUTOFF_WEEKS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--test-pres", default=DEFAULT_TEST)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    out_dir(a.test_pres).mkdir(parents=True, exist_ok=True)
    jobs = [(v, w, s, a.device, a.epochs, a.test_pres)
            for w, s, v in itertools.product(a.weeks, a.seeds, a.variants)]
    print(f"{len(jobs)} jobs")
    if a.workers > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(a.workers) as pool:
            list(pool.imap_unordered(_job, jobs))
    else:
        for j in jobs:
            _job(j)


if __name__ == "__main__":
    main()
