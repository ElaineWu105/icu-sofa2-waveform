"""Fast/slow weight w, version 2 (decided 11-24 after the Stage 1 check found no separate fast group).

w = max(0, 1 - E_copy / E_mean): the share of the error of the clip mean that is removed by using the latest state
instead, when predicting the whole next clip (the JEPA target). Absolute (each pair on its own, no ranking), no
threshold; a set of slow pairs gets w = 0 everywhere.
  h        per-modality frozen CSFM features (patch mean, private/h), standardized per modality and dimension with
           training-pair statistics
  mean_t   mean of the good windows of clip t
  copy_t   mean of the good windows of the last minute of clip t (windows 13-18)
  E_x      mean over the good windows j of clip t+1 of |h_j - x|^2 / D
Good windows: fast_slow/quality.py (Orphanidou 2015 for ECG/PPG, Charlton 2021 for Resp). Artifact windows do not enter
the statistic; w = 0 when the last minute or clip t+1 has no good window.
Also stored for comparison: w_all = the same without the quality mask.
Output: private/w2.npz (w, w_all, e_mean, e_copy: [N,3]), results/weights_v2.json.
Usage: python fast_slow/weights.py --device cuda:6
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_l1c import DIM, MODALITIES, PRIVATE, RESULTS, load_h, load_pairs  # noqa: E402

BANDS = ((0, 0), (0, .1), (.1, .3), (.3, .5), (.5, 1.01))


def stats(h, train, m):
    total, total_sq, count = np.zeros(DIM), np.zeros(DIM), 0
    for a in range(0, len(h), 4096):
        x = h[a:a + 4096, :18, m][train[a:a + 4096]].astype(np.float64).reshape(-1, DIM)
        total, total_sq, count = total + x.sum(0), total_sq + (x ** 2).sum(0), count + len(x)
    mean = total / count
    return mean, np.sqrt(np.maximum(total_sq / count - mean ** 2, 1e-12))


def errors(h, good, device, chunk=4096):
    """h [n,36,D] standardized, good [n,36] -> e_mean, e_copy [n] (NaN when undefined)."""
    out_m, out_c = [], []
    for a in range(0, len(h), chunk):
        x = torch.from_numpy(h[a:a + chunk]).to(device, torch.float32)
        g = torch.from_numpy(good[a:a + chunk]).to(device, torch.float32)
        gt, gl, gn = g[:, :18], g[:, 12:18], g[:, 18:]
        mean_t = (x[:, :18] * gt[..., None]).sum(1) / gt.sum(1, keepdim=True)
        copy_t = (x[:, 12:18] * gl[..., None]).sum(1) / gl.sum(1, keepdim=True)
        nxt = x[:, 18:]
        e = lambda c: (((nxt - c[:, None]) ** 2).mean(-1) * gn).sum(1) / gn.sum(1)  # noqa: E731
        out_m.append(e(mean_t).cpu())
        out_c.append(e(copy_t).cpu())
    return torch.cat(out_m).numpy(), torch.cat(out_c).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    device = torch.device(args.device)
    pairs = load_pairs()
    train = (pairs.split == "train").to_numpy()
    good = np.load(PRIVATE / "quality.npz")["good"]                    # [N,36,3]
    h = load_h(pairs, windows=36)                                        # [N,36,3,D] fp16
    n = len(pairs)
    res = {k: np.zeros((n, 3), np.float32) for k in ("w", "w_all", "e_mean", "e_copy")}
    for m in range(3):
        mean, sd = stats(h, train, m)
        x = ((h[:, :, m].astype(np.float32) - mean.astype(np.float32)) / sd.astype(np.float32))
        em, ec = errors(x, good[:, :, m], device)
        ok = good[:, 12:18, m].any(1) & good[:, 18:, m].any(1)
        res["w"][:, m] = np.where(ok & np.isfinite(em) & np.isfinite(ec), np.clip(1 - ec / np.maximum(em, 1e-9), 0, 1), 0)
        res["e_mean"][:, m], res["e_copy"][:, m] = em, ec
        em_all, ec_all = errors(x, np.ones((n, 36), bool), device)
        res["w_all"][:, m] = np.clip(1 - ec_all / em_all, 0, 1)
        del x
    np.savez(PRIVATE / "w2.npz", **res)

    med = np.load(PRIVATE / "numerics_pairs.npz")["medians"]             # [N, (HR,RR,MAP), (t, t+1, t+1 first min)]
    d_hr = np.abs(med[:, 0, 1] - med[:, 0, 0])
    summary = {"pairs": n, "definition": "w = max(0, 1 - E_copy / E_mean) on good windows, target = whole next clip"}
    for m, name in enumerate(MODALITIES):
        s = {}
        for key in ("w", "w_all"):
            w = res[key][:, m]
            bands = {}
            for lo, hi in BANDS:
                sel = (w == 0) if hi == 0 else ((w > lo) & (w < hi) if lo == 0 else (w >= lo) & (w < hi))
                v = sel & np.isfinite(d_hr)
                bands["0" if hi == 0 else f"{lo}-{min(hi, 1)}"] = {
                    "share": float(sel.mean()), "mean_abs_dHR": float(d_hr[v].mean()) if v.any() else None,
                    "dHR_gt5": float((d_hr[v] > 5).mean()) if v.any() else None}
            s[key] = {"mean": float(w.mean()), "gt_0.3": float((w > .3).mean()), "gt_0.5": float((w > .5).mean()),
                      "bands": bands}
        top = res["w_all"][:, m] > .5
        s["top_w_all_with_bad_window"] = float((~good[top, :, m].all(1)).mean()) if top.any() else None
        s["window_good_share"] = float(good[:, :, m].mean())
        summary[name] = s
    (RESULTS / "weights_v2.json").write_text(json.dumps(summary, indent=1))
    for name in MODALITIES:
        s = summary[name]
        print(name, f"w mean {s['w']['mean']:.3f} >0.3 {s['w']['gt_0.3']:.1%} >0.5 {s['w']['gt_0.5']:.1%} | "
              f"no mask: mean {s['w_all']['mean']:.3f} >0.5 {s['w_all']['gt_0.5']:.1%}; top no-mask pairs with a bad window "
              f"{s['top_w_all_with_bad_window']:.0%}")
        for k, b in s["w"]["bands"].items():
            print(f"   w {k:>8}: {b['share']:.1%} of pairs, |dHR| {b['mean_abs_dHR']:.2f} bpm, >5 bpm {b['dHR_gt5']:.1%}")


if __name__ == "__main__":
    main()
