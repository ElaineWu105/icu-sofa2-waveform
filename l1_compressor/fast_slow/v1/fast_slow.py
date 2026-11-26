"""Stage 1: fast/slow weight w per pair and modality (README section 4.4, version 1), and checks 1-3 of that section.

S = log(E_mean / E_copy): how much better the last-minute mean of clip t (copy) predicts the first 6 windows of clip
t+1 than the whole-clip mean does. Null: the 24 windows (clip t + first minute of t+1) are cut into blocks of 10, 20
or 30 s, the block order is shuffled R = 2000 times (same permutations for every pair), and S is recomputed.
All error terms are sums of the 24 x 24 Gram matrix of standardized h, so a permutation costs O(blocks^2).

  p = (n(S* > S) + (n(S* = S) + 1) / 2) / (R + 1)       mid-p, so p is never 0 or 1 (the plan used (1+#)/(R+1))
  z = Phi^-1(1 - p)
  w = 1 - min(1, pi0 f0(z) / f(z)), 0 for z <= 0, then isotonic increasing in z     (Efron local fdr)
pi0 by Storey (lambda 0.5); f by Lindsey (120-bin histogram on [-4, 4], degree-7 Poisson regression); f0 = N(0,1),
or the central-matching empirical null when it is off by more than 0.1 in mean or SD. Fits use training pairs only.

Outputs: private/w.npz (per block length x modality x pair: S, p, z, zs, w_theo, w_emp, w), results/fast_slow.json,
results/fast_slow_30s.png. Usage: python fast_slow/v1/fast_slow.py --device cuda:6
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import PoissonRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common_l1c import DIM, MODALITIES, PRIVATE, RESULTS, load_h, load_pairs  # noqa: E402

BLOCK_SECONDS = (10, 20, 30)
R, MAIN = 2000, 30
EDGES = np.linspace(-4, 4, 121)


def standardized_gram(h, train):
    """h fp16 [N,24,3,D] -> Gram G [3,N,24,24] of per-modality standardized features (statistics from train pairs)."""
    n = len(h)
    grams = np.empty((3, n, 24, 24), dtype=np.float32)
    for m in range(3):
        total, total_sq, count = np.zeros(DIM), np.zeros(DIM), 0
        for a in range(0, n, 4096):
            x = h[a:a + 4096, :, m][train[a:a + 4096]].astype(np.float64).reshape(-1, DIM)
            total, total_sq, count = total + x.sum(0), total_sq + (x ** 2).sum(0), count + len(x)
        mean = total / count
        sd = np.sqrt(np.maximum(total_sq / count - mean ** 2, 1e-12))
        for a in range(0, n, 4096):
            x = (h[a:a + 4096, :, m].astype(np.float32) - mean.astype(np.float32)) / sd.astype(np.float32)
            grams[m, a:a + 4096] = np.einsum("nid,njd->nij", x, x, optimize=True) / DIM
    return grams


def permutation_sets(blocks, rng):
    """Indicator rows [R+1, blocks] for context, copy and target; row 0 is the observed order."""
    nc, nl = blocks * 18 // 24, blocks * 6 // 24
    orders = [np.arange(blocks)] + [rng.permutation(blocks) for _ in range(R)]
    sets = np.zeros((3, R + 1, blocks), dtype=np.float32)
    for r, o in enumerate(orders):
        sets[0, r, o[:nc]] = 1
        sets[1, r, o[nc - nl:nc]] = 1
        sets[2, r, o[nc:]] = 1
    return sets


def s_statistics(gram, block_windows, device, rng, chunk=4096):
    """gram [N,24,24] -> S for the observed order [N] and its null summary (n greater, n equal, mean, SD)."""
    blocks = 24 // block_windows
    pool = np.kron(np.eye(blocks, dtype=np.float32), np.ones((block_windows, 1), dtype=np.float32))  # [24, blocks]
    uc, ul, ut = (torch.from_numpy(s).to(device) for s in permutation_sets(blocks, rng))
    pool = torch.from_numpy(pool).to(device)
    out = {k: [] for k in ("S", "gt", "eq", "mean", "sd")}
    for a in range(0, len(gram), chunk):
        g = torch.from_numpy(gram[a:a + chunk]).to(device)
        diag = torch.diagonal(g, dim1=1, dim2=2) @ pool                    # [n, blocks]
        gb = pool.T @ g @ pool                                             # [n, blocks, blocks]
        guc, gul = gb @ uc.T, gb @ ul.T                                    # [n, blocks, R+1]
        quad_c = (uc.T * guc).sum(1)
        quad_l = (ul.T * gul).sum(1)
        cross_tc = (ut.T * guc).sum(1)
        cross_tl = (ut.T * gul).sum(1)
        dt = diag @ ut.T                                                   # [n, R+1]
        e_mean = dt / 6 - cross_tc / 54 + quad_c / 324
        e_copy = dt / 6 - cross_tl * 2 / 36 + quad_l / 36
        s = torch.log(e_mean.clamp_min(1e-8)) - torch.log(e_copy.clamp_min(1e-8))
        obs, null = s[:, 0], s[:, 1:]
        tie = (null - obs[:, None]).abs() <= 1e-5
        out["S"].append(obs.cpu())
        out["gt"].append(((null > obs[:, None]) & ~tie).sum(1).cpu())
        out["eq"].append(tie.sum(1).cpu())
        out["mean"].append(null.mean(1).cpu())
        out["sd"].append(null.std(1).cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def lindsey_density(z):
    counts, _ = np.histogram(z, EDGES)
    x = (EDGES[:-1] + EDGES[1:]) / 2
    basis = np.polynomial.legendre.legvander(x / 4, 7)[:, 1:]
    model = PoissonRegressor(alpha=0, max_iter=5000, tol=1e-10).fit(basis, counts)
    width = EDGES[1] - EDGES[0]
    return x, counts, model.predict(basis) / (len(z) * width)


def central_matching(x, f):
    keep = np.abs(x) < 1.5
    b2, b1, b0 = np.polyfit(x[keep], np.log(f[keep]), 2)
    if b2 >= 0:
        return float("nan"), float("nan"), float("nan")
    var = -1 / (2 * b2)
    mu = b1 * var
    pi0 = np.exp(b0 + mu ** 2 / (2 * var)) * np.sqrt(2 * np.pi * var)
    return float(mu), float(np.sqrt(var)), float(pi0)


def weight_curve(x, f, f0, pi0):
    lfdr = np.minimum(1, pi0 * f0 / np.maximum(f, 1e-300))
    w = np.where(x > 0, 1 - lfdr, 0.0)
    return IsotonicRegression(increasing=True, y_min=0, y_max=1).fit_transform(x, w)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    device = torch.device(args.device)
    pairs = load_pairs()
    train = (pairs.split == "train").to_numpy()
    print(f"{len(pairs)} pairs ({train.sum()} train); loading h", flush=True)
    gram = standardized_gram(load_h(pairs, 24), train)
    keys = ("S", "p", "z", "zs", "w_theo", "w_emp", "w")
    store = {k: np.zeros((len(BLOCK_SECONDS), 3, len(pairs)), dtype=np.float32) for k in keys}
    report = {"pairs": {"train": int(train.sum()), "val": int((~train).sum())}, "R": R, "blocks": {}}
    curves = {}
    for bi, seconds in enumerate(BLOCK_SECONDS):
        rep = report["blocks"][f"{seconds}s"] = {}
        for m, name in enumerate(MODALITIES):
            st = s_statistics(gram[m], seconds // 10, device, np.random.default_rng(3))
            p = (st["gt"] + (st["eq"] + 1) / 2) / (R + 1)
            z = norm.isf(p)
            x, counts, f = lindsey_density(z[train])
            pi0 = min(1.0, float((p[train] > .5).mean() / .5))
            mu0, sd0, pi0_cm = central_matching(x, f)
            w_theo_grid = weight_curve(x, f, norm.pdf(x), pi0)
            w_emp_grid = weight_curve(x, f, norm.pdf(x, mu0, sd0), min(1.0, pi0_cm)) if np.isfinite(sd0) else w_theo_grid
            empirical = bool(not np.isfinite(sd0) or abs(mu0) > .1 or abs(sd0 - 1) > .1)
            w_theo, w_emp = np.interp(z, x, w_theo_grid), np.interp(z, x, w_emp_grid)
            w = w_emp if empirical else w_theo
            for k, v in (("S", st["S"]), ("p", p), ("z", z), ("zs", (st["S"] - st["mean"]) / np.maximum(st["sd"], 1e-8)),
                         ("w_theo", w_theo), ("w_emp", w_emp), ("w", w)):
                store[k][bi, m] = v
            wt = w[train]
            rep[name] = {
                "pi0_storey": pi0, "empirical_null": {"mu0": mu0, "sd0": sd0, "pi0": pi0_cm}, "uses_empirical_null": empirical,
                "S_positive_fraction": float((st["S"][train] > 0).mean()),
                "null_S_mean_median": float(np.median(st["mean"][train])),
                "z_quantiles": {q: float(np.quantile(z[train], q)) for q in (.05, .25, .5, .75, .95)},
                "p_below_0.05": float((p[train] < .05).mean()),
                "w_mean": float(wt.mean()), "w_gt_0.5": float((wt > .5).mean()), "w_gt_0.9": float((wt > .9).mean()),
                "w_eq_0": float((wt == 0).mean()),
                "w_mean_val": float(w[~train].mean()), "w_gt_0.5_val": float((w[~train] > .5).mean()),
            }
            curves[(seconds, name)] = (x, counts, f, pi0, mu0, sd0, pi0_cm, w_theo_grid, w_emp_grid)
            print(seconds, name, json.dumps({k: rep[name][k] for k in ("pi0_storey", "empirical_null", "w_mean", "w_gt_0.5")}), flush=True)
    any_fast = (store["w"][BLOCK_SECONDS.index(MAIN)] > .5).any(0)
    report["main"] = {"block_seconds": MAIN, "any_modality_w_gt_0.5_train": float(any_fast[train].mean())}
    report["stability"] = {}
    for m, name in enumerate(MODALITIES):
        report["stability"][name] = {
            f"{BLOCK_SECONDS[i]}s_vs_{BLOCK_SECONDS[j]}s": {
                "spearman_w": float(spearmanr(store["w"][i, m][train], store["w"][j, m][train])[0]),
                "spearman_z": float(spearmanr(store["z"][i, m][train], store["z"][j, m][train])[0])}
            for i in range(3) for j in range(i + 1, 3)}
    report["between_modalities_30s_spearman_z"] = {
        f"{MODALITIES[i]}_{MODALITIES[j]}": float(spearmanr(store["z"][2, i][train], store["z"][2, j][train])[0])
        for i in range(3) for j in range(i + 1, 3)}
    np.savez(PRIVATE / "w.npz", block_seconds=np.array(BLOCK_SECONDS), **store)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "fast_slow.json").write_text(json.dumps(report, indent=1))
    plot(curves)
    print(json.dumps(report["main"]), json.dumps(report["stability"]), flush=True)


def plot(curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    for m, name in enumerate(MODALITIES):
        x, counts, f, pi0, mu0, sd0, pi0_cm, wt, we = curves[(MAIN, name)]
        width = x[1] - x[0]
        ax = axes[0, m]
        ax.bar(x, counts / (counts.sum() * width), width=width, color="#CFE2F4", label="z histogram (train)")
        ax.plot(x, f, color="#2C68AD", label="f (Lindsey)")
        ax.plot(x, pi0 * norm.pdf(x), color="#B0413A", ls="--", label=f"pi0 N(0,1), pi0={pi0:.2f}")
        if np.isfinite(sd0):
            ax.plot(x, pi0_cm * norm.pdf(x, mu0, sd0), color="#A86A12", ls=":",
                    label=f"empirical null mu={mu0:.2f} sd={sd0:.2f}")
        ax.set_title(f"{name}, {MAIN} s blocks")
        ax.legend(fontsize=7)
        ax2 = axes[1, m]
        ax2.plot(x, wt, color="#0E8577", label="w (theoretical null)")
        ax2.plot(x, we, color="#A86A12", ls=":", label="w (empirical null)")
        ax2.set_xlabel("z")
        ax2.set_ylim(-.02, 1.02)
        ax2.legend(fontsize=7)
    axes[1, 0].set_ylabel("w = 1 - local fdr")
    fig.tight_layout()
    fig.savefig(RESULTS / f"fast_slow_{MAIN}s.png", dpi=120)


if __name__ == "__main__":
    main()
