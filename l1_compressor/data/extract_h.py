"""Per-modality frozen CSFM features h for every clip used by a pair (README section 3).

For each day: the clips needed are t and t+1 of every sampled pair; all 18 slots of each are run through the frozen
CSFM one window at a time. Output private/h/<stay>_<day>.npz with clips [n] and h fp16 [n, 18, 3, 768].

Several processes share the days with --part i --parts n; finished days are skipped, so a stopped run resumes.
Usage: python data/extract_h.py --part 0 --parts 3 --device cuda:5
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_l1c import SLOTS_PER_CLIP, ModalityEncoder, h_path, load_pairs, read_meta, read_slots  # noqa: E402


class Days(Dataset):
    def __init__(self, jobs):
        self.jobs = jobs

    def __len__(self):
        return len(self.jobs)

    def __getitem__(self, i):
        stay, day, clips = self.jobs[i]
        meta = read_meta(stay, day)
        slots = (clips[:, None] * SLOTS_PER_CLIP + np.arange(SLOTS_PER_CLIP)).ravel()
        signal, ids = read_slots(stay, day, slots, meta)
        return stay, day, clips, slots, torch.from_numpy(signal), torch.from_numpy(ids)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--max-days", type=int, help="smoke test")
    args = ap.parse_args()
    os.umask(0o077)
    pairs = load_pairs()
    jobs = []
    for (stay, day), g in pairs.groupby(["stay_id", "day"]):
        clips = np.unique(np.concatenate((g["clip"].to_numpy(), g["clip"].to_numpy() + 1)))
        jobs.append((int(stay), int(day), clips))
    jobs = [j for j in jobs[args.part::args.parts] if not h_path(j[0], j[1]).is_file()]
    if args.max_days:
        jobs = jobs[:args.max_days]
    print(f"part {args.part}/{args.parts}: {len(jobs)} days to do", flush=True)
    device = torch.device(args.device)
    model = ModalityEncoder().to(device)
    loader = DataLoader(Days(jobs), batch_size=None, num_workers=args.workers,
                        prefetch_factor=2 if args.workers else None, pin_memory=True)
    t0, n, windows = time.time(), 0, 0
    for stay, day, clips, slots, signal, ids in loader:
        clips, slots = np.asarray(clips), np.asarray(slots)  # the loader turns arrays into tensors
        feats = []
        for a in range(0, len(signal), args.chunk):
            s = signal[a:a + args.chunk].to(device, non_blocking=True)
            c = ids[a:a + args.chunk].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                feats.append(model(s, c).float().cpu())
        h = torch.cat(feats).numpy()
        if not np.isfinite(h).all():
            raise RuntimeError(f"nonfinite features on day {stay}_{day}")
        path = h_path(stay, day)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + f".{os.getpid()}.tmp.npz")
        np.savez(tmp, clips=clips.astype(np.int16), h=h.reshape(len(clips), SLOTS_PER_CLIP, 3, -1).astype(np.float16))
        os.replace(tmp, path)
        n, windows = n + 1, windows + len(slots)
        if n % 50 == 0 or n == len(jobs):
            el = time.time() - t0
            print(f"part {args.part}: {n}/{len(jobs)} days, {windows / el:.0f} windows/s, {el / 60:.1f} min", flush=True)
    print(f"part {args.part}: done, {n} days, {windows} windows, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
