"""Shared pieces for the L1 compressor (README.md).

Data and the frozen CSFM (arm A) come from this repository: the cut ICU days (waveform/icu_cut), the anchor table
(labels) and the chosen encoder (finetune/arms), read through hierarchy/common.py; nothing there is modified.

Patient groups:
  pretrain  training patients: the L1 subset is drawn from them
  gate      10% of training patients, chosen by a hash of subject_id, reserved for the acceptance tests; never used
            in training
  val       validation patients (not used here)
  test      not read by any script here

Sample = a pair of adjacent clean clips (t, t+1) on one ICU day. A clean clip has all 18 ten-second slots usable
(valid_clips and all three channels in every slot).
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "hierarchy"), str(ROOT / "hierarchy/models")]
from common import (ALL_THREE, ANCHORS, CLIPS_PER_DAY, ENCODER, PPG, READY, RESP, ROW_BYTES,  # noqa: E402,F401
                    SLOTS_PER_CLIP, day_folder, load_arm, valid_clips)

PRIVATE = HERE / "private"          # patient-level outputs, never shared
RESULTS = HERE / "results"          # aggregates only
MODALITIES = ("ECG", "PPG", "Resp")
PAIRS = PRIVATE / "pairs.pkl"
DIM = 768


def patient_group(subject_id, split):
    if split != "train":
        return split
    digest = int(hashlib.sha256(f"gate:{int(subject_id)}".encode()).hexdigest(), 16)
    return "gate" if digest % 10 == 0 else "pretrain"


def load_days(splits=("train", "val")):
    """One row per cut ICU day, with its patient group. Test days are excluded unless asked."""
    days = pd.read_pickle(ANCHORS)[["stay_id", "day", "split", "subject_id"]]
    days = days[days.split.isin(splits)].sort_values(["stay_id", "day"]).reset_index(drop=True)
    days["group"] = [patient_group(s, sp) for s, sp in zip(days.subject_id, days.split)]
    return days


def read_meta(stay, day):
    with np.load(day_folder(stay, day) / f"day_{day:03d}_meta.npz", allow_pickle=False) as meta:
        return {k: meta[k] for k in ("status", "bits", "row", "lead", "segment_index")}


def good_slots(meta):
    return (meta["status"] == READY) & (meta["bits"] == ALL_THREE)


def read_slots(stay, day, slots, meta):
    """signal [n,3,2500] float32 and channel ids [n,3] (actual ECG lead, PPG=12, Resp=13) for the given slots."""
    path = day_folder(stay, day) / f"day_{day:03d}_signal.npy"
    signal = np.empty((len(slots), 3, 2500), dtype=np.float32)
    with path.open("rb") as stream:
        np.lib.format.read_magic(stream)
        np.lib.format.read_array_header_1_0(stream)
        base = stream.tell()
        for i, row in enumerate(meta["row"][slots]):
            stream.seek(base + int(row) * ROW_BYTES)
            signal[i] = np.frombuffer(stream.read(ROW_BYTES), dtype="<f4").reshape(3, 2500)
    leads = np.maximum(meta["lead"][slots].astype(np.int64), 0)
    ids = np.stack([leads, np.full_like(leads, PPG), np.full_like(leads, RESP)], axis=1)
    return signal, ids


def clean_clips(meta):
    """Boolean [480]: clip has all 18 slots usable."""
    return valid_clips(meta["status"], meta["bits"], meta["segment_index"], meta["lead"]) & \
        good_slots(meta).reshape(CLIPS_PER_DAY, SLOTS_PER_CLIP).all(1)


def h_path(stay, day):
    return PRIVATE / "h" / f"{stay}_{day:03d}.npz"


class ModalityEncoder(torch.nn.Module):
    """Frozen CSFM on one 10-second window, the readout kept per modality: h = mean of each channel's 100 patch
    outputs -> [n, 3, 768]. The mean over the three equals the hierarchy's L0 readout (mean of all 300 patches)."""

    def __init__(self):
        super().__init__()
        self.encoder = load_arm().eval()
        self.encoder.requires_grad_(False)

    @torch.no_grad()
    def forward(self, signal, ids):
        enc = self.encoder
        wave = enc.ts_to_patch_embedding(signal)                      # [n, 3, 100, D]
        wave = wave + enc.channel_embeddings()[0, ids, None, :]
        wave = wave + enc.ts_pos_embedding[:, None, :, :]
        tokens = torch.cat((enc.cls_token.expand(len(wave), -1, -1), wave.flatten(1, 2)), dim=1)
        out = enc.transformer(tokens)[:, 1:]                          # [n, 300, D], channel-major
        return out.reshape(len(wave), 3, -1, out.shape[-1]).mean(2)


def load_pairs():
    return pd.read_pickle(PAIRS)


def load_h(pairs, windows=24):
    """Per-modality features for every pair: float16 [N, windows, 3, 768]; windows 0-17 = clip t, 18.. = clip t+1."""
    out = np.empty((len(pairs), windows, 3, DIM), dtype=np.float16)
    clip = pairs["clip"].to_numpy()
    for (stay, day), idx in pairs.groupby(["stay_id", "day"]).indices.items():
        with np.load(h_path(stay, day)) as z:
            pos = {c: i for i, c in enumerate(z["clips"])}
            h = z["h"]
        for i in idx:
            k = int(clip[i])
            both = np.concatenate((h[pos[k]], h[pos[k + 1]]), axis=0)  # [36, 3, D]
            out[i] = both[:windows]
    return out
