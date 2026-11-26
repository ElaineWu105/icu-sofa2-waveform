"""Check 5 of README section 4.4 (version 1 weights): raw waveforms of the training pairs with the highest w, per modality (30-s blocks).

Each panel shows the 24 windows the test uses (clip t + first minute of t+1, 4 minutes) for ECG, PPG and Resp, a line
at the clip boundary, w, z and S, and the monitor HR/RR/MAP medians of t and t+1. After the 50 top pairs come 10
random pairs with w = 0 for comparison. Ties in w are broken by zs = (S - null mean) / null SD.

Output: private/top_waveforms_<modality>.pdf (patient-level, not shared). Usage: python fast_slow/v1/top_waveforms.py
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common_l1c import MODALITIES, PRIVATE, load_pairs, read_meta, read_slots  # noqa: E402

TOP, LOW, PER_PAGE = 50, 10, 2
COLORS = ("#B0413A", "#2C68AD", "#0E8577")


def draw(axes, pair, info):
    stay, day, k = int(pair["stay_id"]), int(pair["day"]), int(pair["clip"])
    slots = np.concatenate((np.arange(k * 18, k * 18 + 18), np.arange((k + 1) * 18, (k + 1) * 18 + 6)))
    signal, _ = read_slots(stay, day, slots, read_meta(stay, day))          # [24, 3, 2500]
    t = np.arange(24 * 2500) / 250
    for c, ax in enumerate(axes):
        y = signal[:, c].ravel()
        ax.plot(t, y, lw=.25, color=COLORS[c])
        ax.axvline(180, color="k", lw=.8, ls="--")
        lo, hi = np.percentile(y, [.5, 99.5])
        ax.set_ylim(lo - .1 * (hi - lo), hi + .1 * (hi - lo))
        ax.set_ylabel(MODALITIES[c], fontsize=7)
        ax.tick_params(labelsize=6)
        ax.set_xlim(0, 240)
    axes[0].set_title(info, fontsize=7, loc="left")
    axes[-1].set_xlabel("seconds (dashed line = start of clip t+1)", fontsize=7)


def main():
    pairs = load_pairs()
    w = np.load(PRIVATE / "w.npz")
    b = list(w["block_seconds"]).index(30)
    med = np.load(PRIVATE / "numerics_pairs.npz")["medians"]
    train = np.flatnonzero((pairs.split == "train").to_numpy())
    rng = np.random.default_rng(4)
    for m, name in enumerate(MODALITIES):
        ww, zs = w["w"][b, m][train], w["zs"][b, m][train]
        order = train[np.lexsort((-zs, -ww))][:TOP]
        zeros = train[ww == 0]
        low = rng.choice(zeros, size=min(LOW, len(zeros)), replace=False)
        picks = [(i, f"top {r + 1}") for r, i in enumerate(order)] + [(i, "w = 0 reference") for i in low]
        with PdfPages(PRIVATE / f"top_waveforms_{name}.pdf") as pdf:
            for a in range(0, len(picks), PER_PAGE):
                fig, axes = plt.subplots(3 * PER_PAGE, 1, figsize=(16, 3.2 * PER_PAGE * 1.5), sharex=False)
                for j, (i, tag) in enumerate(picks[a:a + PER_PAGE]):
                    p = pairs.iloc[i]
                    vit = " ".join(f"{v} {med[i, vi, 0]:.0f}->{med[i, vi, 1]:.0f}" for vi, v in enumerate(("HR", "RR", "MAP")))
                    info = (f"{name} {tag} | stay {p.stay_id} day {p.day} clip {p['clip']} | "
                            f"w {w['w'][b, m, i]:.2f} z {w['z'][b, m, i]:.2f} zs {w['zs'][b, m, i]:.1f} S {w['S'][b, m, i]:.2f} | "
                            f"w(ECG,PPG,Resp) {w['w'][b, 0, i]:.2f},{w['w'][b, 1, i]:.2f},{w['w'][b, 2, i]:.2f} | {vit}")
                    draw(axes[3 * j:3 * j + 3], p, info)
                for ax in axes[3 * len(picks[a:a + PER_PAGE]):]:
                    ax.axis("off")
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)
        print(f"{name}: {len(picks)} pairs -> top_waveforms_{name}.pdf", flush=True)


if __name__ == "__main__":
    main()
