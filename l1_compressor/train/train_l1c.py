"""Train the L1 compressor on the 1,000-stay subset (README sections 2, 5-7), DDP over several GPUs.

Each step: raw signal of clip t and clip t+1 (36 windows) -> frozen CSFM, one window at a time (fp16, no grad) ->
patch tokens standardized per modality and dimension (statistics from 600 training pairs, private/x_stats.pt) ->
model_l1c.L1Compressor. Weights w: --weights w = Stage 1 lfdr weights (30-s blocks, private/w.npz, run l1c_a1);
--weights w2 = predictive-gain weights on good windows (private/w2.npz, fast_slow/weights.py). --target ema = EMA
teacher for z_{t+1} (momentum 0.996 -> 1 linearly, I-JEPA), no SIGReg, prediction floor 0.1 (model_l1c docstring).
--init-from <run> continues a finished run with a fresh warmup + cosine schedule (run l1c_ema_cont: 4 more epochs).

Validation after every epoch on a fixed 3,000-pair subset of the validation patients, and on all validation pairs
with the best checkpoint at the end (patient bootstrap CIs). Reported per modality and w band (w < 0.1, 0.1-0.5,
>= 0.5); baselines are what the compressor has to beat, never training targets:
  recon_full_vs_clipmean   1 - sum l_AE(z_t, full view) / sum error of the clip mean token per modality (mean-pool)
  recon_full_vs_winmean    same against the per-window mean token
  recon_masked_vs_visible  masked windows rebuilt from z~_t, against the mean of the visible windows
  jepa_vs_copy             1 - sum l_JEPA / sum ||z_t - z_{t+1}||^2 (copy in latent space)
  collapse                 per-dimension SD and effective rank of z

Outputs in private/runs/<name>/: last.pt (resume), best.pt, history.jsonl, train.log; results/train_<name>.json.
Usage (after `source env.sh` at the repository root):
  CUDA_VISIBLE_DEVICES=5,6,7 torchrun --nproc_per_node 3 train/train_l1c.py
"""
import argparse
import json
import math
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common_l1c import PRIVATE, RESULTS, load_arm, load_pairs, read_meta, read_slots  # noqa: E402
from model_l1c import FLOOR, LAMBDA, MOD, PRED_FLOOR, K, L1Compressor, block_mask, csfm_tokens  # noqa: E402

BANDS = (("w<0.1", 0, .1), ("0.1<=w<0.5", .1, .5), ("w>=0.5", .5, 1.01))


class Pairs(Dataset):
    def __init__(self, pairs, index, w, fixed_masks):
        self.stay = pairs.stay_id.to_numpy()
        self.day = pairs.day.to_numpy()
        self.clip = pairs["clip"].to_numpy()
        self.index, self.w, self.fixed = np.asarray(index), w, fixed_masks
        self.meta = {}

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i = int(self.index[k])
        key = (int(self.stay[i]), int(self.day[i]))
        if key not in self.meta:
            self.meta[key] = read_meta(*key)
        c = int(self.clip[i])
        slots = np.arange(c * 18, c * 18 + 36)
        signal, ids = read_slots(key[0], key[1], slots, self.meta[key])
        rng = np.random.default_rng(i if self.fixed else None)
        return (torch.from_numpy(signal), torch.from_numpy(ids), torch.from_numpy(block_mask(rng)),
                torch.from_numpy(self.w[i]), i)


def tokens(csfm, signal, ids, chunk):
    """[B,36,3,2500] -> fp16 patch tokens [B,36,3,100,768]."""
    b = signal.shape[0]
    s, c = signal.flatten(0, 1), ids.flatten(0, 1)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        out = torch.cat([csfm_tokens(csfm, s[a:a + chunk], c[a:a + chunk]).half() for a in range(0, len(s), chunk)])
    return out.view(b, 36, MOD, 100, -1)


def standardize(tok, stats):
    return ((tok.float() - stats["mean"]) / stats["sd"]).half()


def x_stats(csfm, pairs, train_idx, device, path, chunk, n=600):
    """Per modality and dimension mean / SD of clip-t patch tokens over n training pairs."""
    ds = Pairs(pairs, np.random.default_rng(6).choice(train_idx, n, replace=False), np.zeros((len(pairs), 3), np.float32), True)
    total = torch.zeros(MOD, 768, dtype=torch.float64, device=device)
    total_sq, count = torch.zeros_like(total), 0
    for signal, ids, _, _, _ in DataLoader(ds, batch_size=8, num_workers=6):
        tok = tokens(csfm, signal.to(device), ids.to(device), chunk)[:, :18].double()  # [b,18,3,100,D]
        total += tok.sum((0, 1, 3))
        total_sq += (tok ** 2).sum((0, 1, 3))
        count += tok.shape[0] * 18 * 100
    mean = total / count
    sd = (total_sq / count - mean ** 2).clamp_min(1e-8).sqrt()
    stats = {"mean": mean.float().cpu()[None, None, :, None, :], "sd": sd.float().cpu()[None, None, :, None, :], "pairs": n}
    torch.save(stats, path)


@torch.no_grad()
def evaluate(model, csfm, stats, loader, device, chunk, keep_z=512):
    """Per-sample terms [n, 3] for every metric, plus z of the first samples for collapse checks."""
    enc, dec, pred = model.encoder, model.decoder, model.predictor
    rows, zs = [], []
    for signal, ids, visible, w, idx in loader:
        tok = tokens(csfm, signal.to(device, non_blocking=True), ids.to(device, non_blocking=True), chunk)
        x, x1 = standardize(tok[:, :18], stats), standardize(tok[:, 18:], stats)
        vis = visible.to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            z, zm = enc(x), enc(x, vis)
            if model.target == "ema":   # target and copy both in the teacher space
                z1, zc = model.teacher_z(x1), model.teacher_z(x)
            else:
                z1, zc = enc(x1), z
            xf, xm, zh = dec(z).float(), dec(zm).float(), pred(z).float()
        x, z, z1, zc = x.float(), z.float(), z1.float(), zc.float()
        b = x.shape[0]
        err = lambda a, t: ((a - t) ** 2).mean(-1)                                # noqa: E731  [b,18,3,100]
        clip_mean = x.mean((1, 3), keepdim=True)
        win_mean = x.mean(3, keepdim=True)
        m = (~vis).float()[:, :, None, None]                                      # masked windows
        v = vis.float()[:, :, None, None, None]
        vis_mean = (x * v).sum((1, 3), keepdim=True) / (v.sum(1, keepdim=True) * 100)
        per = lambda e: e.mean((1, 3))                                            # noqa: E731  [b,3]
        masked = lambda e: (e * m).sum((1, 3)) / (m[:, :, 0, 0].sum(1, keepdim=True) * 100)  # noqa: E731
        row = {
            "idx": idx.numpy(), "w": w.numpy(),
            "ae_full": per(err(xf, x)), "base_clip": per(err(clip_mean, x)), "base_win": per(err(win_mean, x)),
            "ae_mview": per(err(xm, x)), "ae_masked": masked(err(xm, x)), "base_visible": masked(err(vis_mean, x)),
            "jepa": err(zh, z1).reshape(b, MOD, K).mean(-1), "jepa_copy": err(zc, z1).reshape(b, MOD, K).mean(-1),
        }
        rows.append({k: (val.cpu().numpy() if torch.is_tensor(val) else val) for k, val in row.items()})
        if sum(len(t) for t in zs) < keep_z:
            zs.append(z.cpu())
    out = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    return out, (torch.cat(zs)[:keep_z] if zs else None)


def gather(local):
    parts = [None] * dist.get_world_size()
    dist.all_gather_object(parts, local)
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    _, first = np.unique(out["idx"], return_index=True)                       # DistributedSampler pads with repeats
    return {k: v[first] for k, v in out.items()}


TARGET = "shared"


def skill(num, den):
    return float(1 - num.sum() / den.sum()) if den.sum() > 0 else None


def summarize(r, z=None, subjects=None, boot=0):
    w = r["w"]
    pred_w = np.maximum(w, PRED_FLOOR) if TARGET == "ema" else w
    task = (np.maximum(1 - w, FLOOR) * r["ae_mview"] + pred_w * r["jepa"]).sum(1)
    out = {"pairs": int(len(w)), "val_task_loss": float(task.mean()),
           "l_ae_full_mean": float(r["ae_full"].mean()), "l_jepa_mean": float(r["jepa"].mean())}
    metrics = {"recon_full_vs_clipmean": ("ae_full", "base_clip"), "recon_full_vs_winmean": ("ae_full", "base_win"),
               "recon_masked_vs_visible": ("ae_masked", "base_visible"), "jepa_vs_copy": ("jepa", "jepa_copy")}
    rng = np.random.default_rng(7)
    uniq = np.unique(subjects) if subjects is not None else None
    for name, (a, b) in metrics.items():
        out[name] = {}
        for m, mod in enumerate(("ECG", "PPG", "Resp")):
            out[name][mod] = {}
            for band, lo, hi in (("all", -1, 2),) + BANDS:
                sel = (w[:, m] >= lo) & (w[:, m] < hi)
                cell = {"pairs": int(sel.sum()), "skill": skill(r[a][sel, m], r[b][sel, m])}
                if boot and sel.sum() > 0:
                    pos = {s: np.flatnonzero(subjects[sel] == s) for s in np.unique(subjects[sel])}
                    keys = np.array(list(pos))
                    draws = []
                    for _ in range(boot):
                        take = np.concatenate([pos[s] for s in rng.choice(keys, len(keys))])
                        draws.append(skill(r[a][sel, m][take], r[b][sel, m][take]))
                    cell["ci95"] = [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]
                out[name][mod][band] = cell
    if z is not None:
        flat = z.reshape(-1, z.shape[-1]).double()
        sv = torch.linalg.svdvals(flat - flat.mean(0))
        p = sv / sv.sum()
        per_slot_sd = z.std(0)                                                  # [30, D]
        out["collapse"] = {"effective_rank": float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum())),
                           "sd_mean": float(per_slot_sd.mean()), "sd_min_slot": float(per_slot_sd.mean(1).min()),
                           "sd_dims_below_0.1": float((per_slot_sd < .1).float().mean())}
    _ = uniq
    return out


def lr_at(step, total, base, warmup):
    if step < warmup:
        return base * (step + 1) / warmup
    return base * .5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="l1c_a1")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32, help="per GPU")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=.05)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--val-pairs", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=288)
    ap.add_argument("--ckpt-every", type=int, default=300)
    ap.add_argument("--max-steps", type=int, help="smoke test: stop after this many steps")
    ap.add_argument("--fake-w", action="store_true", help="smoke test before Stage 1 exists: w = 0.5")
    ap.add_argument("--weights", choices=("w", "w2"), default="w", help="fast/slow weight file")
    ap.add_argument("--target", choices=("shared", "ema"), default="shared", help="where z_{t+1} comes from")
    ap.add_argument("--ema-start", type=float, default=.996, help="teacher momentum at step 0 (-> 1 at the end)")
    ap.add_argument("--init-from", help="start from best.pt of this run (model, teacher, optimizer, scaler); "
                                        "steps, epochs and the learning-rate schedule start again")
    args = ap.parse_args()
    os.umask(0o077)
    dist.init_process_group("gloo", timeout=timedelta(seconds=1800))  # NCCL hung on our machine; Gloo works
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    run = PRIVATE / "runs" / args.name
    if rank == 0:
        run.mkdir(mode=0o700, parents=True, exist_ok=True)
    log = (lambda msg: print(f"{time.strftime('%m-%d %H:%M:%S')} {msg}", flush=True)) if rank == 0 else (lambda msg: None)

    pairs = load_pairs()
    if args.fake_w:
        w_all = np.full((len(pairs), 3), .5, dtype=np.float32)
    elif args.weights == "w2":
        w_all = np.load(PRIVATE / "w2.npz")["w"].astype(np.float32).copy()                # [N, 3]
    else:
        wz = np.load(PRIVATE / "w.npz")
        w_all = wz["w"][list(wz["block_seconds"]).index(30)].T.astype(np.float32).copy()  # [N, 3]
    global TARGET
    TARGET = args.target
    split = pairs.split.to_numpy()
    train_idx, val_idx = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    val_sub = np.sort(np.random.default_rng(5).choice(val_idx, min(args.val_pairs, len(val_idx)), replace=False))

    csfm = load_arm().to(device).eval()
    csfm.requires_grad_(False)
    stats_path = PRIVATE / "x_stats.pt"
    if rank == 0 and not stats_path.is_file():
        log("computing token statistics")
        x_stats(csfm, pairs, train_idx, device, stats_path, args.chunk)
    dist.barrier()
    stats = {k: v.to(device) for k, v in torch.load(stats_path).items() if torch.is_tensor(v)}

    model = L1Compressor(target=args.target).to(device)
    ddp = DistributedDataParallel(model, device_ids=[local])
    no_decay = ("win", "mod", "queries", "patch", "slot")
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]   # the EMA teacher is not trained
    decay = [p for n, p in trainable if p.ndim >= 2 and not n.split(".")[-1] in no_decay]
    other = [p for n, p in trainable if not (p.ndim >= 2 and not n.split(".")[-1] in no_decay)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": other, "weight_decay": 0.0}],
                            lr=args.lr, betas=(.9, .95))
    scaler = torch.cuda.amp.GradScaler()
    steps_per_epoch = len(train_idx) // (args.batch * world)
    total = steps_per_epoch * args.epochs
    step, epoch, done_in_epoch, best = 0, 0, 0, float("inf")
    if (run / "last.pt").is_file():
        ck = torch.load(run / "last.pt", map_location="cpu")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step, epoch, done_in_epoch, best = ck["step"], ck["epoch"], ck["done_in_epoch"], ck["best"]
        log(f"resumed at step {step} (epoch {epoch}, batch {done_in_epoch})")
    elif args.init_from:
        ck = torch.load(PRIVATE / "runs" / args.init_from / "best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        log(f"initialized from {args.init_from}/best.pt (its step {ck['step']}, epoch {ck['epoch']})")
    log(f"{world} GPUs, batch {args.batch}/GPU, {steps_per_epoch} steps/epoch, {total} steps; "
        f"{len(train_idx)} train pairs, {len(val_sub)} validation pairs per epoch; "
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f}M trainable parameters")

    def save(path, extra=None):
        if rank == 0:
            state = {"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step,
                     "epoch": epoch, "done_in_epoch": done_in_epoch, "best": best, "args": vars(args)}
            state.update(extra or {})
            tmp = path.with_suffix(".tmp")
            torch.save(state, tmp)
            os.replace(tmp, path)

    def val_loader(index):
        part = index[rank::world]
        return DataLoader(Pairs(pairs, part, w_all, True), batch_size=args.batch, num_workers=args.workers)

    train_ds = Pairs(pairs, train_idx, w_all, False)
    stop = False
    while epoch < args.epochs and not stop:
        order = np.random.default_rng(1000 + epoch).permutation(len(train_idx))
        order = order[:steps_per_epoch * args.batch * world].reshape(steps_per_epoch, world, args.batch)[:, rank]
        sampler = order[done_in_epoch:].reshape(-1)
        loader = DataLoader(torch.utils.data.Subset(train_ds, sampler), batch_size=args.batch, num_workers=args.workers,
                            pin_memory=True, drop_last=True, prefetch_factor=4, persistent_workers=False)
        model.train()
        t0, seen, run_loss = time.time(), 0, []
        for signal, ids, visible, w, _ in loader:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, args.lr, args.warmup)
            tok = tokens(csfm, signal.to(device, non_blocking=True), ids.to(device, non_blocking=True), args.chunk)
            x, x1 = standardize(tok[:, :18], stats), standardize(tok[:, 18:], stats)
            del tok
            with torch.autocast("cuda", dtype=torch.float16):
                out = ddp(x, x1, visible.to(device), w.to(device), step)
            opt.zero_grad(set_to_none=True)
            scaler.scale(out["loss"]).backward()
            scaler.unscale_(opt)
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            if args.target == "ema":
                model.update_teacher(1 - (1 - args.ema_start) * max(0.0, 1 - step / total))
            step, done_in_epoch, seen = step + 1, done_in_epoch + 1, seen + len(signal) * world
            run_loss.append([out["loss"].item(), out["task"].item(), out["sigreg"].item(),
                             out["l_ae"].mean().item(), out["l_jepa"].mean().item(), float(grad)])
            if step % 50 == 0:
                a = np.mean(run_loss, 0)
                run_loss = []
                log(f"ep {epoch} step {step}/{total} loss {a[0]:.4f} task {a[1]:.4f} sigreg {a[2]:.4f} "
                    f"l_ae {a[3]:.4f} l_jepa {a[4]:.4f} grad {a[5]:.2f} lr {opt.param_groups[0]['lr']:.2e} "
                    f"{seen / (time.time() - t0):.1f} pairs/s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G")
            if step % args.ckpt_every == 0:
                save(run / "last.pt")
            if args.max_steps and step >= args.max_steps:
                stop = True
                break
        if not stop:
            epoch, done_in_epoch = epoch + 1, 0
        model.eval()
        local_rows, z = evaluate(model, csfm, stats, val_loader(val_sub), device, args.chunk)
        rows = gather(local_rows)
        if rank == 0:
            summary = summarize(rows, z)
            summary.update(epoch=epoch, step=step, time=time.strftime("%m-%d %H:%M"))
            with open(run / "history.jsonl", "a") as f:
                f.write(json.dumps(summary) + "\n")
            r = summary["recon_full_vs_clipmean"]
            log(f"VAL epoch {epoch}: task {summary['val_task_loss']:.4f}; recon skill vs clip mean "
                + " ".join(f"{mo} {r[mo]['all']['skill']:+.3f}" for mo in r)
                + f"; jepa vs copy " + " ".join(f"{mo} {summary['jepa_vs_copy'][mo]['all']['skill']:+.3f}" for mo in r)
                + f"; eff. rank {summary['collapse']['effective_rank']:.1f}")
            if summary["val_task_loss"] < best:
                best = summary["val_task_loss"]
                save(run / "best.pt", {"val": summary})
        save(run / "last.pt")
        dist.barrier()

    # final evaluation of the best checkpoint on every validation pair
    best_path = run / "best.pt"
    if best_path.is_file():
        model.load_state_dict(torch.load(best_path, map_location="cpu")["model"])
    model.eval()
    local_rows, z = evaluate(model, csfm, stats, val_loader(val_sub if args.max_steps else val_idx), device, args.chunk)
    rows = gather(local_rows)
    if rank == 0:
        subjects = pairs.subject_id.to_numpy()[rows["idx"]]
        final = summarize(rows, z, subjects, boot=0 if args.max_steps else 1000)
        final.update(name=args.name, steps=step, epochs_done=epoch, args=vars(args), lambda_sigreg=LAMBDA, floor=FLOOR)
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / f"train_{args.name}.json").write_text(json.dumps(final, indent=1))
        log("final evaluation written to " + str(RESULTS / f"train_{args.name}.json"))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
