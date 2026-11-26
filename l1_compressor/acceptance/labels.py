"""Labels and clip sample for the L1 acceptance (README section 8). Monitor numerics are used for evaluation only.

Every clean 3-minute clip of the gate patients gets its labels from the bedside-monitor numerics (one value per
second, placed on the ICU day clock by numerics.py). Ranges: HR 20-250, RR 4-60; MAP keeps the seconds that pass the
CARMEN arterial-pressure filter (SBP 70-260, DBP 30-150, SBP - DBP >= 10).
Within the clip (180 s):
  hr, rr           clip means (>= 90 valid s)
  map              clip mean (>= 80 % of the clip valid, as in CARMEN)
  hr_sd            SD of the per-second HR inside the clip (>= 90 valid s)
  hr_trend         mean HR of the last 60 s minus the first 60 s (>= 30 valid s in each)
Outside the clip (same ICU day only; the clip ends at second e):
  <v>_f1           mean over (e, e + 60 s]                      (>= 30 valid s; MAP >= 80 %)
  <v>_f3           mean over (e, e + 180 s]  = the next clip     (>= 90 valid s; MAP >= 80 %)
  <v>_f15          mean over (e + 720 s, e + 900 s] = the 3-min clip ending 15 min after the input clip
  d<v>_f<h>        change: future mean minus the current clip mean
Sample: for each of hr, rr and map, up to 60 clips per patient that have that label (CARMEN caps windows per
patient), all labels following one shared random order (seed 0) so they reuse the same clips where possible. A clip
carries for_<label> = True when it was drawn for that label.

Output: private/acceptance/labels.pkl (patient-level, one row per sampled clip, sorted by stay, day, clip) and
results/acceptance_labels.json (counts only).
Usage: python acceptance/labels.py   (after `source env.sh` at the repository root)
"""
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "acceptance")]
from common_l1c import CLIPS_PER_DAY, PRIVATE, RESULTS, clean_clips, load_days, read_meta  # noqa: E402
from numerics import day_seconds, plan_lookup  # noqa: E402

OUT = PRIVATE / "acceptance"
COLS = ["HR [bpm]", "RR [rpm]", "ABPm [mmHg]", "ABPs [mmHg]", "ABPd [mmHg]"]
CLIP_S = 180
HORIZONS = {"f1": (0, 60), "f3": (0, 180), "f15": (720, 900)}
LABELS, CAP, SEED = ("hr", "rr", "map"), 60, 0


def masked(x, lo, hi):
    return np.where((x >= lo) & (x <= hi), x, np.nan)


def window_mean(x, a, b, need):
    if a < 0 or b > len(x):
        return np.nan
    seg = x[a:b]
    return float(np.nanmean(seg)) if np.isfinite(seg).sum() >= need else np.nan


def day_job(job):
    stay, day, start_us, segments = job
    meta = read_meta(stay, day)
    clean = np.flatnonzero(clean_clips(meta))
    sec, _ = day_seconds(meta["segment_index"], start_us, segments, COLS)
    nan = np.full(CLIPS_PER_DAY * CLIP_S, np.nan, np.float32)
    hr = masked(sec.get("HR [bpm]", nan), 20, 250)
    rr = masked(sec.get("RR [rpm]", nan), 4, 60)
    sbp, dbp, mbp = (sec.get(c, nan) for c in ("ABPs [mmHg]", "ABPd [mmHg]", "ABPm [mmHg]"))
    with np.errstate(invalid="ignore"):
        art = (sbp >= 70) & (sbp <= 260) & (dbp >= 30) & (dbp <= 150) & (sbp - dbp >= 10) & np.isfinite(mbp)
    mp = np.where(art, mbp, np.nan)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows
        for clip in clean:
            s, e = int(clip) * CLIP_S, (int(clip) + 1) * CLIP_S
            row = {"stay": stay, "day": day, "clip": int(clip),
                   "hr": window_mean(hr, s, e, 90), "rr": window_mean(rr, s, e, 90),
                   "map": window_mean(mp, s, e, int(.8 * CLIP_S))}
            row["hr_sd"] = float(np.nanstd(hr[s:e])) if np.isfinite(hr[s:e]).sum() >= 90 else np.nan
            row["hr_trend"] = window_mean(hr, e - 60, e, 30) - window_mean(hr, s, s + 60, 30)
            for name, x, frac in (("hr", hr, .5), ("rr", rr, .5), ("map", mp, .8)):
                for key, (a, b) in HORIZONS.items():
                    row[f"{name}_{key}"] = window_mean(x, e + a, e + b, int(np.ceil(frac * (b - a))))
            rows.append(row)
    return pd.DataFrame(rows)


def draw_sample(table):
    """Up to CAP clips per patient per label, one shared random order (seed SEED)."""
    table = table.copy()
    table["priority"] = np.random.default_rng(SEED).random(len(table))
    chosen = {}
    for name in LABELS:
        sub = table[table[name].notna()].sort_values("priority")
        chosen[name] = sub.groupby("subject_id").head(CAP).index.to_numpy()
    keep = np.unique(np.concatenate(list(chosen.values())))
    sample = table.loc[keep].drop(columns="priority")
    for name in LABELS:
        sample[f"for_{name}"] = sample.index.isin(chosen[name])
    return sample.sort_values(["stay", "day", "clip"]).reset_index(drop=True)


def main():
    os.umask(0o077)
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    days = load_days(("train",))
    days = days[days.group == "gate"].reset_index(drop=True)
    start, segments = plan_lookup(days, read_meta)
    jobs = [(int(st), int(d), int(start[(int(st), int(d))]), segments) for st, d in zip(days.stay_id, days.day)]
    print(f"{len(jobs)} gate days", flush=True)
    with ProcessPoolExecutor(32) as pool:
        table = pd.concat(pool.map(day_job, jobs, chunksize=4), ignore_index=True)
    table = table.merge(days[["stay_id", "day", "subject_id"]].rename(columns={"stay_id": "stay"}), on=["stay", "day"])
    sample = draw_sample(table)
    for name in LABELS:
        for key in HORIZONS:
            sample[f"d{name}_{key}"] = sample[f"{name}_{key}"] - sample[name]
    sample.to_pickle(OUT / "labels.pkl")
    summary = {"clean_clips": int(len(table)), "patients": int(table.subject_id.nunique()),
               "sampled_clips": int(len(sample)), "cap_per_patient": CAP, "labels": {}}
    for name in ("hr", "rr", "map", "hr_sd", "hr_trend") + tuple(f"{v}_{k}" for v in LABELS for k in HORIZONS):
        flag = sample[f"for_{name.split('_')[0]}"]
        g = sample[flag & sample[name].notna()]
        summary["labels"][name] = {"clips": int(len(g)), "patients": int(g.subject_id.nunique()),
                                   "mean": round(float(g[name].mean()), 2), "sd": round(float(g[name].std()), 2)}
    (RESULTS / "acceptance_labels.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
