"""Clip features for the L1 compressor acceptance (README section 8).

For every clip of the acceptance sample (acceptance/labels.py) (18 windows of 10 s, 3 channels), frozen CSFM patch tokens
[18, 3, 100, 768] are computed once and give:
  z_mod   compressor z [30, 768] -> mean of each modality's 10 tokens, concatenated (3 x 768)   main readout
  z_all   all 30 tokens (30 x 768), stored as 256 principal components fitted on all sample clips (no labels used)
  h_mod   per-modality h-bar1: mean over the 18 windows of each modality's patch mean (3 x 768)
  h_last  per-modality mean of the last 6 windows (last minute, 3 x 768); mean + copy features = [h_mod, h_last]
  hbar    h-bar1 = mean of h_mod over the modalities (768), the current L1 fallback
  last    L0 of the last window (mean over modalities, 768)
Run one shard per GPU, then --merge.
Output (patient-level): private/acceptance/features_<name>.npz in sample order.
Usage: python acceptance/features.py --shard i --shards n --device cuda:0 ; python acceptance/features.py --merge
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "train"))
from common_l1c import PRIVATE, SLOTS_PER_CLIP, load_arm, read_meta, read_slots  # noqa: E402
from model_l1c import MOD, K, L1Compressor, csfm_tokens  # noqa: E402

SAMPLE = PRIVATE / "acceptance" / "labels.pkl"
OUT = PRIVATE / "acceptance"


class Clips(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        stay, day, clip = (int(x) for x in self.rows[i])
        meta = read_meta(stay, day)
        signal, ids = read_slots(stay, day, clip * SLOTS_PER_CLIP + np.arange(SLOTS_PER_CLIP), meta)
        return torch.from_numpy(np.asarray(signal)), torch.from_numpy(np.asarray(ids))


def extract(args):
    sample = pd.read_pickle(SAMPLE)
    rows = sample[["stay", "day", "clip"]].to_numpy(dtype=np.int64)
    part = np.array_split(np.arange(len(rows)), args.shards)[args.shard]
    device = torch.device(args.device)
    csfm = load_arm().to(device).eval()
    csfm.requires_grad_(False)
    ckpt = torch.load(PRIVATE / "runs" / args.run / "best.pt", map_location="cpu", weights_only=False)
    model = L1Compressor(target=ckpt["args"].get("target", "shared"))
    model.load_state_dict(ckpt["model"])
    enc = model.encoder.to(device).eval()
    stats = {k: v.to(device) for k, v in torch.load(PRIVATE / "x_stats.pt").items() if torch.is_tensor(v)}
    mean, sd = stats["mean"][0], stats["sd"][0]                                # [1,3,1,768]
    out = {k: [] for k in ("z_mod", "z_all", "h_mod", "h_last", "last")}
    loader = DataLoader(Clips(rows[part]), batch_size=args.batch, num_workers=6, pin_memory=True)
    with torch.no_grad():
        for n, (signal, ids) in enumerate(loader):
            b = signal.shape[0]
            s, c = signal.to(device).flatten(0, 1), ids.to(device).flatten(0, 1)
            with torch.autocast("cuda", dtype=torch.float16):
                tok = torch.cat([csfm_tokens(csfm, s[a:a + 288], c[a:a + 288]).half() for a in range(0, len(s), 288)])
            tok = tok.view(b, 18, MOD, 100, -1)
            h = tok.float().mean(3)                                            # [b,18,3,768] per-modality patch mean
            x = ((tok.float() - mean) / sd).half()
            with torch.autocast("cuda", dtype=torch.float16):
                z = enc(x).float()                                             # [b,30,768]
            out["z_mod"].append(z.view(b, MOD, K, -1).mean(2).flatten(1))
            out["z_all"].append(z.half())
            out["h_mod"].append(h.mean(1).flatten(1))
            out["h_last"].append(h[:, -6:].mean(1).flatten(1))
            out["last"].append(h[:, -1].mean(1))
            if n % 100 == 0:
                print(f"shard {args.shard}: {(n + 1) * b}/{len(part)}", flush=True)
    arrays = {k: torch.cat(v).cpu().numpy().astype(np.float16) for k, v in out.items()}
    np.savez(OUT / f"shard_{args.run}_{args.shard}.npz", index=part, **arrays)
    print(f"shard {args.shard} saved", {k: v.shape for k, v in arrays.items()}, flush=True)


def merge(args):
    n = len(pd.read_pickle(SAMPLE))
    parts = [np.load(OUT / f"shard_{args.run}_{i}.npz") for i in range(args.shards)]
    idx = np.concatenate([p["index"] for p in parts])
    assert (np.sort(idx) == np.arange(n)).all()
    order = np.argsort(idx)
    arrays = {k: np.concatenate([p[k] for p in parts])[order] for k in ("z_mod", "z_all", "h_mod", "h_last", "last")}
    z = torch.from_numpy(arrays.pop("z_all")).float().flatten(1).cuda()         # [n, 23040]
    z = (z - z.mean(0)) / (z.std(0) + 1e-6)
    _, _, v = torch.pca_lowrank(z, q=256, center=False, niter=6)
    arrays["z_all_pc"] = (z @ v).cpu().numpy().astype(np.float32)
    h_mod = arrays["h_mod"].astype(np.float32)
    arrays["hbar"] = h_mod.reshape(n, MOD, -1).mean(1).astype(np.float16)
    for k, a in arrays.items():
        if not np.isfinite(a.astype(np.float32)).all():
            raise RuntimeError(f"nonfinite {k}")
    np.savez(OUT / f"features_{args.run}.npz", **arrays)
    print("saved", {k: v.shape for k, v in arrays.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="l1c_a1")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    merge(args) if args.merge else extract(args)


if __name__ == "__main__":
    main()
