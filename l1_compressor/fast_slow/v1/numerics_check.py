"""Check 4 of README section 4.4 (version 1 weights): does w track real vital-sign change? Monitor numerics are used for validation only.

For each pair: HR, RR and MAP medians over clip t (180 s), clip t+1 (180 s) and the first minute of t+1 (the windows S
is computed on). A median needs a positive value in at least half of its seconds (the rule of the first L1 acceptance).
Change events: |delta HR| > 5 bpm, |delta RR| > 3 rpm, |delta MAP| > 5 mmHg (t+1 minus t).
Reported on training pairs, 30-s blocks: AUROC of w, z and S per modality and of max-over-modalities w; event rate by
w band; Spearman between z and |delta|.

Outputs: private/numerics_pairs.npz (medians [N, 3 vitals, 3 spans]), results/numerics_check.json.
Usage: python fast_slow/v1/numerics_check.py   (after fast_slow/v1/fast_slow.py)
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common_l1c import MODALITIES, PRIVATE, RESULTS, load_pairs, read_meta  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "acceptance"))
from numerics import day_seconds, plan_lookup  # noqa: E402

VITALS = {"HR": ("HR [bpm]", 5.0), "RR": ("RR [rpm]", 3.0), "MAP": ("ABPm [mmHg]", 5.0)}
SPANS = ("t", "t+1", "t+1 first minute")
START = SEGMENTS = None


def median(x):
    ok = np.isfinite(x) & (x > 0)
    return float(np.median(x[ok])) if ok.sum() * 2 >= len(x) else np.nan


def day_job(job):
    stay, day, clips = job
    meta = read_meta(stay, day)
    sec, _ = day_seconds(meta["segment_index"], START[(stay, day)], SEGMENTS, [v[0] for v in VITALS.values()])
    out = np.full((len(clips), 3, 3), np.nan, dtype=np.float32)
    for v, (col, _) in enumerate(VITALS.values()):
        if col not in sec:
            continue
        x = sec[col]
        for i, k in enumerate(clips):
            a = int(k) * 180
            out[i, v] = (median(x[a:a + 180]), median(x[a + 180:a + 360]), median(x[a + 180:a + 240]))
    return out


def init(start, segments):
    global START, SEGMENTS
    START, SEGMENTS = start, segments


def main():
    pairs = load_pairs()
    path = PRIVATE / "numerics_pairs.npz"
    if path.is_file():
        med = np.load(path)["medians"]
    else:
        days = pairs[["stay_id", "day"]].drop_duplicates()
        start, segments = plan_lookup(days, read_meta)
        groups = pairs.groupby(["stay_id", "day"]).indices
        jobs = [(int(s), int(d), pairs["clip"].to_numpy()[idx]) for (s, d), idx in groups.items()]
        with ProcessPoolExecutor(32, initializer=init, initargs=(start, segments)) as pool:
            results = list(pool.map(day_job, jobs, chunksize=4))
        med = np.full((len(pairs), 3, 3), np.nan, dtype=np.float32)
        for (key, idx), r in zip(groups.items(), results):
            med[idx] = r
        np.savez(path, medians=med)
    if not (PRIVATE / "w.npz").is_file():
        print("medians saved; run again after fast_slow/v1/fast_slow.py for the analysis")
        return
    w = np.load(PRIVATE / "w.npz")
    b = list(w["block_seconds"]).index(30)
    train = (pairs.split == "train").to_numpy()
    report = {"thresholds": {k: v[1] for k, v in VITALS.items()},
              "label_coverage_train": {k: float(np.isfinite(med[train, i, :2]).all(1).mean()) for i, k in enumerate(VITALS)}}
    for span_i, span in ((1, "t+1"), (2, "t+1 first minute")):
        rep = report[f"t_vs_{span}"] = {}
        for v, (name, (_, thr)) in enumerate(VITALS.items()):
            delta = med[:, v, span_i] - med[:, v, 0]
            ok = train & np.isfinite(delta)
            event = np.abs(delta[ok]) > thr
            r = rep[name] = {"pairs": int(ok.sum()), "event_rate": float(event.mean())}
            if event.all() or not event.any():
                continue
            for m, mod in enumerate(MODALITIES):
                r[mod] = {"auroc_w": float(roc_auc_score(event, w["w"][b, m][ok])),
                          "auroc_z": float(roc_auc_score(event, w["z"][b, m][ok])),
                          "auroc_S": float(roc_auc_score(event, w["S"][b, m][ok])),
                          "spearman_z_absdelta": float(spearmanr(w["z"][b, m][ok], np.abs(delta[ok]))[0])}
                ww = w["w"][b, m][ok]
                r[mod]["event_rate_by_w"] = {
                    band: {"pairs": int(sel.sum()), "event_rate": float(event[sel].mean()) if sel.any() else None}
                    for band, sel in (("w<0.1", ww < .1), ("0.1<=w<0.5", (ww >= .1) & (ww < .5)), ("w>=0.5", ww >= .5))}
            wmax = w["w"][b][:, ok].max(0)
            r["max_over_modalities"] = {"auroc_w": float(roc_auc_score(event, wmax)),
                                        "event_rate_w>=0.5": float(event[wmax >= .5].mean()) if (wmax >= .5).any() else None,
                                        "event_rate_w<0.1": float(event[wmax < .1].mean()) if (wmax < .1).any() else None}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "numerics_check.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
