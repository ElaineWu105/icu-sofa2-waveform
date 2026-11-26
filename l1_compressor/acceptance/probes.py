"""Downstream acceptance probes for the L1 compressor (README section 8).

Protocol (that of the first L1 acceptance, so the numbers are comparable):
  - gate patients, the clip sample of acceptance/labels.py, 5 patient-grouped folds (fold = hash of subject id)
  - each feature set standardized on the training folds; --pca 64 (the first protocol) reduces it to 64 principal
    components fitted on the training folds (labels not used); --pca 0 fits the ridge on all standardized dimensions
    (11-24: 64 components cut most of what z carries, e.g. HR R2 0.95 vs 0.99). Ridge alpha from an inner 3-fold
    patient-grouped search
  - metrics on the pooled out-of-fold predictions: MAE, R2 and within-patient R2 (prediction and label centered on
    each patient's mean: tracking inside a patient rather than telling patients apart)
  - 95 % intervals by patient bootstrap (1,000 draws), including paired differences
Feature sets (acceptance/features.py): z_mod (main readout, 3 x 768), z_all_pc (all 30 tokens), hbar (h-bar1, the
current fallback), h_mod (per-modality h-bar1), mean_copy (per-modality clip mean + last-minute mean), last (last
10-s window). Plain baselines: mean (training-fold mean) and, for future targets, copy (the current clip's value;
for a change target copy = 0).
Tasks (acceptance/labels.py):
  within the clip   hr, rr, map: non-inferiority of z_mod vs hbar (lower bound of the R2 and within-R2 difference
                    > -0.01); hr_sd, hr_trend: superiority (lower bound > 0)
  outside the clip  <v>_f1/f3/f15 and the changes d<v>_f1/f3/f15 for v in hr, rr, map; z_mod is compared with hbar,
                    mean_copy and copy (reported, no pass rule)
Writes aggregates only to results/acceptance_<run>_pca<k>.json and prints a table.
Usage: python acceptance/probes.py --run l1c_a1 --pca 0 --device cuda:0
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "private" / "acceptance"
RESULTS = HERE / "results"
ALPHAS = (0.1, 1., 10., 100., 1000., 10000.)
FOLDS, PCA_DIM, DRAWS = 5, 64, 1000
WITHIN = {"hr": ("hr", "non-inferiority"), "rr": ("rr", "non-inferiority"), "map": ("map", "non-inferiority"),
          "hr_sd": ("hr", "superiority"), "hr_trend": ("hr", "superiority")}
FUTURE = [(f"{d}{v}_{h}", v) for v in ("hr", "rr", "map") for d in ("", "d") for h in ("f1", "f3", "f15")]
SETS = ("z_mod", "z_all_pc", "hbar", "h_mod", "mean_copy", "last")
PAIRS = (("z_mod", "hbar"), ("z_mod", "h_mod"), ("z_mod", "mean_copy"), ("z_all_pc", "hbar"), ("z_mod", "copy"),
         ("hbar", "copy"))


def fold_of(subjects, k):
    return np.array([int(hashlib.sha256(f"probe:{s}".encode()).hexdigest(), 16) % k for s in subjects])


class Projector:
    """Standardize + 64 principal components fitted on the training rows (GPU), cached per (flag, set, fold)."""

    def __init__(self, device):
        self.device, self.cache = device, {}

    def __call__(self, key, x, train):
        if key not in self.cache:
            t = torch.from_numpy(x).to(self.device, torch.float32)
            mu, sd = t[train].mean(0), t[train].std(0) + 1e-6
            z = (t - mu) / sd
            torch.manual_seed(0)
            _, _, v = torch.pca_lowrank(z[train], q=PCA_DIM, center=True, niter=6)
            self.cache[key] = ((z - z[train].mean(0)) @ v).double().cpu().numpy()
        return self.cache[key]


def ridge_all_dims(x, y, subj, train, test, device):
    """Standardize on train, ridge on every dimension (GPU, float64), alpha by inner 3-fold patient search;
    one eigendecomposition per fit serves all alphas."""
    t = torch.from_numpy(x).to(device, torch.float64)
    yt = torch.from_numpy(y).to(device, torch.float64)
    tr, te = np.flatnonzero(train), np.flatnonzero(test)
    mu, sd = t[tr].mean(0), t[tr].std(0) + 1e-6
    t = (t - mu) / sd

    def fit(rows):
        a, b = t[rows], yt[rows]
        ma, mb = a.mean(0), b.mean()
        e, v = torch.linalg.eigh((a - ma).T @ (a - ma))
        proj = v.T @ ((a - ma).T @ (b - mb))
        return lambda q, al: (q - ma) @ (v @ (proj / (e + al))) + mb

    inner = fold_of(subj[tr], 3)
    err = {al: 0.0 for al in ALPHAS}
    for f in range(3):
        m = fit(tr[inner != f])
        for al in ALPHAS:
            err[al] += float((m(t[tr[inner == f]], al) - yt[tr[inner == f]]).abs().sum())
    best = min(err, key=err.get)
    return fit(tr)(t[te], best).cpu().numpy()


def ridge_fit(x, y, alpha):
    mx, my = x.mean(0), y.mean()
    a = x - mx
    coef = np.linalg.solve(a.T @ a + alpha * np.eye(x.shape[1]), a.T @ (y - my))
    return lambda q: (q - mx) @ coef + my


def ridge_cv(xtr, ytr, subj):
    inner = fold_of(subj, 3)
    best = min(ALPHAS, key=lambda al: sum(np.abs(ridge_fit(xtr[inner != f], ytr[inner != f], al)(xtr[inner == f])
                                                 - ytr[inner == f]).sum() for f in range(3)))
    return ridge_fit(xtr, ytr, best)


def metrics(y, p, g):
    """MAE, R2, within-patient R2; g = integer patient group per row."""
    cnt = np.bincount(g)
    cnt = np.maximum(cnt, 1)
    yc = y - (np.bincount(g, y) / cnt)[g]
    pc = p - (np.bincount(g, p) / cnt)[g]
    return {"mae": float(np.abs(y - p).mean()), "r2": float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "within_r2": float(1 - ((yc - pc) ** 2).sum() / max((yc ** 2).sum(), 1e-9))}


def bootstrap(y, preds, subj, rng):
    patients, g0 = np.unique(subj, return_inverse=True)
    rows = [np.flatnonzero(g0 == i) for i in range(len(patients))]
    sizes = np.array([len(r) for r in rows])
    draws = []
    for _ in range(DRAWS):
        pick = rng.integers(0, len(patients), len(patients))
        idx = np.concatenate([rows[i] for i in pick])
        g = np.repeat(np.arange(len(pick)), sizes[pick])
        draws.append({k: metrics(y[idx], v[idx], g) for k, v in preds.items()})
    q = lambda vals: [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]  # noqa: E731
    out = {k: {m: q([d[k][m] for d in draws]) for m in draws[0][k]} for k in preds}
    for a, b in PAIRS:
        if a in preds and b in preds:
            out[f"{a}_minus_{b}"] = {m: q([d[a][m] - d[b][m] for d in draws]) for m in draws[0][a]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="l1c_a1")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--pca", type=int, default=0, help="64 = first protocol; 0 = ridge on all dimensions")
    args = ap.parse_args()
    global PCA_DIM
    PCA_DIM = args.pca or PCA_DIM
    table = pd.read_pickle(OUT / "labels.pkl")
    f = np.load(OUT / f"features_{args.run}.npz")
    feats = {k: f[k] for k in ("z_mod", "z_all_pc", "hbar", "h_mod", "last")}
    feats["mean_copy"] = np.concatenate((f["h_mod"], f["h_last"]), 1)
    proj = Projector(torch.device(args.device))
    rng = np.random.default_rng(0)
    result = {"run": args.run, "pca": args.pca, "complete": False, "tasks": {}}
    path = RESULTS / f"acceptance_{args.run}_pca{args.pca}.json"

    def write():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=1))
        tmp.replace(path)

    tasks = [(t, flag, rule) for t, (flag, rule) in WITHIN.items()] + [(t, v, None) for t, v in FUTURE]
    for task, flag, rule in tasks:
        base = table[f"for_{flag}"].to_numpy()
        keep = base & np.isfinite(table[task].to_numpy(float))
        future = rule is None
        if future:
            keep &= np.isfinite(table[flag].to_numpy(float))
        y = table[task].to_numpy(float)[keep]
        subj = table["subject_id"].to_numpy()[keep]
        base_idx = np.flatnonzero(base)                      # PCA rows: every clip of this label family
        pos = np.searchsorted(base_idx, np.flatnonzero(keep))
        folds_base = fold_of(table["subject_id"].to_numpy()[base_idx], FOLDS)
        folds = folds_base[pos]
        preds = {"mean": np.empty(len(y))}
        for f_ in range(FOLDS):
            preds["mean"][folds == f_] = y[folds != f_].mean()
        for name in SETS:
            p = np.empty(len(y))
            for f_ in range(FOLDS):
                tr, te = folds != f_, folds == f_
                if args.pca:
                    x = proj((flag, name, f_), feats[name][base_idx], folds_base != f_)[pos]
                    p[te] = ridge_cv(x[tr], y[tr], subj[tr])(x[te])
                else:
                    p[te] = ridge_all_dims(feats[name][base_idx][pos].astype(np.float32), y, subj, tr, te, proj.device)
            preds[name] = p
        if future:
            preds["copy"] = np.zeros(len(y)) if task.startswith("d") else table[flag].to_numpy(float)[keep]
        g = np.unique(subj, return_inverse=True)[1]
        point = {k: metrics(y, v, g) for k, v in preds.items()}
        ci = bootstrap(y, preds, subj, rng)
        entry = {"clips": int(keep.sum()), "patients": int(len(np.unique(subj))), "label_sd": float(y.std()),
                 "point": point, "ci95": ci}
        if rule:
            d = ci["z_mod_minus_hbar"]
            bound = -0.01 if rule == "non-inferiority" else 0.0
            entry["rule"], entry["pass"] = rule, bool(d["r2"][0] > bound and d["within_r2"][0] > bound)
        result["tasks"][task] = entry
        write()
        show = ("z_mod", "z_all_pc", "hbar", "h_mod", "mean_copy") + (("copy",) if future else ())
        line = "  ".join(f"{k} {point[k]['r2']:.3f}/{point[k]['within_r2']:.3f}" for k in show)
        d = ci["z_mod_minus_hbar"]
        verdict = f"  {rule}: {'PASS' if entry['pass'] else 'FAIL'}" if rule else ""
        print(f"{task:>10} n={keep.sum():>6} pts={entry['patients']:>3}  R2/withinR2  {line}"
              f"   z_mod-hbar r2 [{d['r2'][0]:+.3f},{d['r2'][1]:+.3f}] within [{d['within_r2'][0]:+.3f},{d['within_r2'][1]:+.3f}]{verdict}",
              flush=True)
    result["complete"] = True
    write()


if __name__ == "__main__":
    main()
