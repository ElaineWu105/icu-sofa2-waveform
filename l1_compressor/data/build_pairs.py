"""Subset and samples for the L1 compressor (README section 2).

1,000 stays from pretraining patients (whole patients, random order, seed 0); 10% of those patients (seed 1) form the
validation split. A sample is a pair of adjacent clean clips (t, t+1) on one day (t <= 478). In each stay 10% of its
pairs are drawn at random (at least one when the stay has any).

Output: private/pairs.pkl (stay_id, day, clip, subject_id, split) and results/pairs_summary.json (counts only).
Usage: python data/build_pairs.py
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_l1c import CLIPS_PER_DAY, PAIRS, PRIVATE, RESULTS, clean_clips, load_days, read_meta  # noqa: E402

N_STAYS, FRACTION, VAL_FRACTION = 1000, 0.10, 0.10


def day_pairs(job):
    stay, day = job
    clean = clean_clips(read_meta(stay, day))
    return np.flatnonzero(clean[:-1] & clean[1:]), int(clean.sum())


def main():
    days = load_days(("train",))
    days = days[days.group == "pretrain"]
    stays = days.groupby("subject_id").stay_id.unique()
    chosen = []
    for s in np.random.default_rng(0).permutation(np.array(sorted(stays.index))):
        chosen.append(s)
        if sum(len(stays[x]) for x in chosen) >= N_STAYS:
            break
    chosen = np.array(chosen)
    val_subjects = set(np.random.default_rng(1).choice(chosen, size=round(VAL_FRACTION * len(chosen)), replace=False))
    days = days[days.subject_id.isin(chosen)].reset_index(drop=True)
    with ProcessPoolExecutor(32) as pool:
        found = list(pool.map(day_pairs, zip(days.stay_id.tolist(), days.day.tolist()), chunksize=8))
    rows, clean_total, pair_total = [], 0, 0
    for (stay, day, subject), (clips, n_clean) in zip(days[["stay_id", "day", "subject_id"]].itertuples(index=False), found):
        clean_total += n_clean
        pair_total += len(clips)
        rows += [(int(stay), int(day), int(c), int(subject)) for c in clips]
    every = pd.DataFrame(rows, columns=["stay_id", "day", "clip", "subject_id"])
    rng = np.random.default_rng(2)
    picked = []
    for _, idx in every.groupby("stay_id").indices.items():
        m = max(1, round(FRACTION * len(idx)))
        picked.extend(rng.choice(idx, size=m, replace=False))
    pairs = every.loc[sorted(picked)].reset_index(drop=True)
    pairs["split"] = np.where(pairs.subject_id.isin(val_subjects), "val", "train")
    os.umask(0o077)
    PRIVATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    pairs.to_pickle(PAIRS)
    summary = {
        "patients": int(len(chosen)), "val_patients": len(val_subjects),
        "stays": int(days.stay_id.nunique()), "days": int(len(days)),
        "clean_clips": clean_total, "clean_pairs_all": pair_total, "clips_per_day_max": CLIPS_PER_DAY,
        "stays_with_pairs": int(every.stay_id.nunique()),
        "pairs_sampled": {s: int((pairs.split == s).sum()) for s in ("train", "val")},
        "stays_sampled": {s: int(pairs[pairs.split == s].stay_id.nunique()) for s in ("train", "val")},
    }
    (RESULTS / "pairs_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
