"""Signal quality for every pair (clip t and t+1), used to set the fast/slow weight to 0 when quality is not good
in both clips (decided 11-24: artifacts are handled by a signal-quality index, option a).

ECG and PPG: Orphanidou et al. 2015 (IEEE JBHI 19:832), on each 10-s window (the paper's unit):
  feasibility rules  HR from the beat count in 40-180 bpm; no gap > 3 s between successive beats;
                     max / min beat-to-beat interval < 2.2
  template matching  window = median beat-to-beat interval centred on each beat (beats whose window leaves the
                     10 s are dropped), template = mean beat, quality = mean Pearson correlation of each beat with
                     the template; good if >= 0.66 (ECG) or >= 0.86 (PPG)
  beat detectors     ECG: wfdb XQRS (the paper used Hamilton-Tompkins); PPG: Elgendi et al. 2013 (PLoS One 8:e76585)
                     two moving averages: Butterworth 0.5-8 Hz (order 2, zero phase), negative part clipped, squared,
                     MA_peak 111 ms, MA_beat 667 ms, offset 0.02 x mean of the squared signal, blocks >= 111 ms,
                     peak = maximum of the filtered signal in each block
Resp: Charlton et al. 2021 (Biomed Signal Process Control 65:102339) impedance-pneumography SQI on each 30-s block
  (3 adjacent windows; the paper uses 32 s): Tukey taper 2 s, low-pass 1 Hz (Butterworth order 4, zero phase),
  downsample to 5 Hz, standardize, invert, detrend; relevant peaks > 0.2 x 75th percentile of peak values,
  relevant troughs < 0.2 x 25th percentile of trough values, one peak (the largest) kept between two troughs; a
  breath = two relevant peaks with a relevant trough between them; good if SD / mean of breath durations < 0.25,
  < 15 % of durations outside 0.5-1.5 x median, valid breaths cover > 60 % of the block, and the mean correlation of
  breaths (mean-interval window centred on each peak, normalized) with their mean template > 0.75.
Each window gets a good flag per modality (a Resp block's flag is copied to its 3 windows). The fast/slow statistic
then uses good windows only (fast_slow/weights.py); ok = every window of both clips good is reported for reference.
Output: private/quality.npz (good [N,36,3] bool for the 18 windows of clip t then of clip t+1, ok [N,3]),
results/quality.json.
Usage: python fast_slow/quality.py   (after `source env.sh` at the repository root)
"""
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import butter, detrend, filtfilt, sosfiltfilt
from scipy.signal.windows import tukey

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_l1c import MODALITIES, PRIVATE, RESULTS, SLOTS_PER_CLIP, load_pairs, read_meta, read_slots  # noqa: E402

FS = 250
PPG_BAND = butter(2, [.5, 8], btype="band", fs=FS, output="sos")
RESP_LOW = butter(4, 1.0, btype="low", fs=FS, output="sos")


def ecg_beats(x):
    import wfdb.processing as wp
    return np.asarray(wp.xqrs_detect(x.astype(np.float64), fs=FS, verbose=False), dtype=np.int64)


def moving_average(x, n):
    c = np.cumsum(np.concatenate(([0.], x)))
    half = n // 2
    idx = np.arange(len(x))
    lo, hi = np.clip(idx - half, 0, len(x)), np.clip(idx + n - half, 0, len(x))
    return (c[hi] - c[lo]) / np.maximum(hi - lo, 1)


def ppg_beats(x):
    f = sosfiltfilt(PPG_BAND, x.astype(np.float64))
    y = np.clip(f, 0, None) ** 2
    w1, w2 = int(round(.111 * FS)), int(round(.667 * FS))
    ma_peak, ma_beat = moving_average(y, w1), moving_average(y, w2)
    block = ma_peak > ma_beat + .02 * y.mean()
    edges = np.flatnonzero(np.diff(np.concatenate(([0], block.astype(np.int8), [0]))))
    peaks = [a + int(np.argmax(f[a:b])) for a, b in zip(edges[::2], edges[1::2]) if b - a >= w1]
    return np.asarray(peaks, dtype=np.int64)


def orphanidou(x, beats, threshold):
    if len(beats) < 2:
        return False
    hr = len(beats) * 60 / (len(x) / FS)
    rr = np.diff(beats)
    if not (40 <= hr <= 180) or rr.max() > 3 * FS or rr.max() / max(rr.min(), 1) >= 2.2:
        return False
    half = int(np.median(rr)) // 2
    keep = beats[(beats - half >= 0) & (beats + half < len(x))]
    if len(keep) < 2 or half < 2:
        return False
    seg = np.stack([x[b - half:b + half + 1] for b in keep]).astype(np.float64)
    template = seg.mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = [np.corrcoef(s, template)[0, 1] for s in seg]
    r = np.nan_to_num(np.asarray(r), nan=0.0)
    return bool(r.mean() >= threshold)


def charlton(x):
    fs_low = 5
    n = len(x)
    taper = tukey(n, alpha=2 * 2 * FS / n)
    s = sosfiltfilt(RESP_LOW, (x - x.mean()) * taper)
    s = s[::FS // fs_low]
    s = (s - s.mean()) / (s.std() + 1e-9)
    s = detrend(-s)
    inner = s[1:-1]
    peaks = np.flatnonzero((inner > s[:-2]) & (inner > s[2:])) + 1
    troughs = np.flatnonzero((inner < s[:-2]) & (inner < s[2:])) + 1
    if len(peaks) < 3 or len(troughs) < 2:
        return False
    peaks = peaks[s[peaks] > .2 * np.percentile(s[peaks], 75)]
    troughs = troughs[s[troughs] < .2 * np.percentile(s[troughs], 25)]
    if len(peaks) < 3 or len(troughs) < 2:
        return False
    kept = []                                            # largest relevant peak between consecutive relevant troughs
    bounds = np.concatenate(([-1], troughs, [len(s)]))
    for a, b in zip(bounds[:-1], bounds[1:]):
        inside = peaks[(peaks > a) & (peaks < b)]
        if len(inside):
            kept.append(inside[np.argmax(s[inside])])
    peaks = np.asarray(kept)
    if len(peaks) < 3:
        return False
    dur = []
    for p, q in zip(peaks[:-1], peaks[1:]):
        if ((troughs > p) & (troughs < q)).any():
            dur.append(q - p)
    dur = np.asarray(dur, dtype=np.float64)
    if len(dur) < 2:
        return False
    med = np.median(dur)
    if dur.std() / dur.mean() >= .25 or np.mean((dur > 1.5 * med) | (dur < .5 * med)) >= .15 or dur.sum() <= .6 * len(s):
        return False
    half = int(np.diff(peaks).mean()) // 2
    keep = peaks[(peaks - half >= 0) & (peaks + half < len(s))]
    if len(keep) < 2 or half < 1:
        return False
    seg = np.stack([s[p - half:p + half + 1] for p in keep])
    seg = seg / (np.linalg.norm(seg, axis=1, keepdims=True) + 1e-9)
    template = seg.mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.nan_to_num([np.corrcoef(v, template)[0, 1] for v in seg], nan=0.0)
    return bool(np.mean(r) > .75)


def clip_quality(signal):
    """signal [18,3,2500] -> good ECG [18], good PPG [18], good Resp [6] (30-s blocks)."""
    ecg = np.array([orphanidou(w, ecg_beats(w), .66) for w in signal[:, 0]])
    ppg = np.array([orphanidou(w, ppg_beats(w), .86) for w in signal[:, 1]])
    resp = np.array([charlton(signal[3 * b:3 * b + 3, 2].reshape(-1)) for b in range(6)])
    return ecg, ppg, resp


def day_job(job):
    stay, day, clips = job
    meta = read_meta(stay, day)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for c in clips:
            signal, _ = read_slots(stay, day, c * SLOTS_PER_CLIP + np.arange(SLOTS_PER_CLIP), meta)
            out[c] = clip_quality(np.asarray(signal))
    return out


def main():
    pairs = load_pairs()
    clip = pairs["clip"].to_numpy()
    groups = pairs.groupby(["stay_id", "day"]).indices
    jobs = [(int(s), int(d), sorted(set(clip[idx].tolist()) | set((clip[idx] + 1).tolist()))) for (s, d), idx in groups.items()]
    print(f"{len(pairs)} pairs, {sum(len(j[2]) for j in jobs)} clips on {len(jobs)} days", flush=True)
    good = np.zeros((len(pairs), 36, 3), bool)
    with ProcessPoolExecutor(60) as pool:
        for n, ((key, idx), res) in enumerate(zip(groups.items(), pool.map(day_job, jobs, chunksize=1))):
            for i in idx:
                for half, c in enumerate((int(clip[i]), int(clip[i]) + 1)):
                    ecg, ppg, resp = res[c]
                    good[i, 18 * half:18 * half + 18] = np.stack((ecg, ppg, np.repeat(resp, 3)), 1)
            if n % 300 == 0:
                print(f"{n}/{len(jobs)} days", flush=True)
    ok = good.all(1)
    np.savez(PRIVATE / "quality.npz", good=good, ok=ok)
    split = pairs.split.to_numpy()
    summary = {"pairs": len(pairs), "rules": "Orphanidou 2015 (ECG, PPG, 10-s windows); Charlton 2021 (Resp, 30-s blocks)"}
    for m, name in enumerate(MODALITIES):
        summary[name] = {"window_good_share": float(good[:, :, m].mean()),
                         "pair_ok_share": float(ok[:, m].mean()), "pair_ok_share_train": float(ok[split == "train", m].mean()),
                         "pair_ok_share_val": float(ok[split == "val", m].mean())}
    (RESULTS / "quality.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
