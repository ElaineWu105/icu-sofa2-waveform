"""Bedside-monitor numerics aligned to the cut ICU days, one value per second.

Every ICU day d of a stay is [intime + 24 d h, intime + 24 (d+1) h) (waveform/icu_cut plan). The numerics.csv.gz of each
waveform record used on that day is placed on the day clock;
when several records overlap, the later one wins for that second.
"""
import json
import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

PLAN = Path(__file__).resolve().parents[2] / "waveform/icu_cut/output/plan/plan.sqlite"
DAY_S = 86_400


def plan_lookup(days, read_meta):
    """Day start times {(stay, day): start_us} and the segments {index: {path, origin_us}} used by these days."""
    db = sqlite3.connect(f"file:{PLAN}?mode=ro", uri=True)
    start = {(s, d): u for s, d, u in db.execute("SELECT stay_id, day, start_us FROM days")}
    wanted = sorted({int(p) for s, d in zip(days.stay_id, days.day)
                     for p in np.unique(read_meta(int(s), int(d))["segment_index"]) if p >= 0})
    segments = {}
    for a in range(0, len(wanted), 900):
        part = wanted[a:a + 900]
        query = f"SELECT segment_index, segment_json FROM segments WHERE segment_index IN ({','.join('?' * len(part))})"
        for index, text in db.execute(query, part):
            segments[index] = {k: v for k, v in json.loads(text).items() if k in ("path", "origin_us")}
    db.close()
    return start, segments


def day_seconds(segment_index, start_us, segments, columns):
    """{column: float32 [86400], NaN where missing} for the wanted columns, plus the set of all column names seen.

    A column name ending in '*' matches every column that starts with the prefix (e.g. 'PPV*')."""
    out, names, seen = {}, set(), set()
    for i in np.unique(segment_index):
        if i < 0 or int(i) not in segments:
            continue
        seg = segments[int(i)]
        record = os.path.dirname(seg["path"])
        if record in seen:
            continue
        seen.add(record)
        path = Path(record) / "numerics.csv.gz"
        if not path.is_file():
            continue
        try:
            f = pd.read_csv(path)
        except Exception:  # a few prerelease files are truncated
            continue
        f.columns = [c.strip('"') for c in f.columns]
        names.update(f.columns)
        record_start = int(seg["origin_us"]) - int(os.path.basename(seg["path"])) * 1000
        sec = ((record_start + f["time"].astype(np.int64) * 1000 - start_us) // 1_000_000).to_numpy()
        keep = (sec >= 0) & (sec < DAY_S)
        for want in columns:
            cols = [c for c in f.columns if c.startswith(want[:-1])] if want.endswith("*") else [want] * (want in f)
            for col in cols:
                v = f[col].to_numpy(dtype=float)
                ok = keep & np.isfinite(v)
                arr = out.setdefault(want, np.full(DAY_S, np.nan, np.float32))
                arr[sec[ok]] = v[ok]
    return out, names
