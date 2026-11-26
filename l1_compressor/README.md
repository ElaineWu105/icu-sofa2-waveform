# L1 compressor: fast/slow-weighted autoencoder with an EMA-teacher predictor

Level 1 of the waveform hierarchy compresses one 3-minute clip of frozen CSFM patch tokens
(18 windows × 3 modalities × 100 patches × 768) into 30 tokens (3 modalities × 10 × 768).
Two training tasks shape the 30 tokens:

- **reconstruction**: a decoder rebuilds all 5,400 input tokens of the clip from the compressed tokens;
- **prediction**: a predictor forecasts the compressed tokens of the next 3-minute clip, whose target comes from an
  EMA copy of the encoder.

Each sample and modality weighs the two tasks by how much the latest state of the clip predicts the next clip better
than its average does: changing segments train prediction more, steady segments train reconstruction more.

The first L1 of the hierarchy (`hierarchy/level1_three_min`) did not beat a plain mean of the 18 windows (h-bar1)
on the acceptance tests, so the later levels use that mean. This folder is the redesign. **Status: it does not yet
replace h-bar1** (section 9).

## Quick start

All commands run from this folder after `source env.sh` at the repository root. The cut ICU days
(`waveform/icu_cut`), the anchor table (`labels`) and the chosen encoder (`finetune/arms/runs/arm_A/selected.pt`)
must exist, as built by the rest of the repository. Outputs go to `private/` (patient-level, ignored by git) and
`results/` (aggregates only).

```bash
bash run.sh test                                   # CPU unit tests
bash run.sh pairs                                  # 2.  1,000 stays, pairs of adjacent clips      (~2 min, CPU)
GPUS=5,6,7 bash run.sh h                           # 3.  per-modality CSFM features h              (~55 min on 3 GPUs)
bash run.sh quality                                # 4.1 signal quality per window                 (~40 min, 60 CPU processes)
GPUS=6 bash run.sh weights                         # 4.2 fast/slow weights w                       (~25 min)
GPUS=2,3,6,7 bash run.sh train --name l1c_ema --epochs 4 --batch 20 --weights w2 --target ema
GPUS=2,3,6,7 bash run.sh train --name l1c_ema_cont --init-from l1c_ema --epochs 4 --batch 20 \
    --weights w2 --target ema --lr 1e-4 --warmup 300 --ema-start 0.998   # 7. four more epochs, fresh schedule
bash run.sh labels                                 # 8.  acceptance labels and clip sample          (~10 min, CPU)
GPUS=2,3,6,7 bash run.sh features --run l1c_ema_cont                       # 8. clip features         (~5 min)
GPUS=2 bash run.sh probes --run l1c_ema_cont --pca 0                       # 8. probes                (~75 min)
```

One training epoch takes about 34 minutes on four free Quadro RTX 6000 cards. Version 1 of the weights and its
checks (section 4.4) run with `GPUS=6 bash run.sh v1`; the version 1 model trains with
`bash run.sh train --name l1c_a1 --epochs 4 --batch 20` (defaults `--weights w --target shared`).

## 1. Why a new L1

| Observation | Data |
|---|---|
| The first L1 lost to the mean | HR MAE on gate patients: h-bar1 1.41, first L1 2.42, last window alone 2.69 |
| Steady inside a clip | at the 10-s scale, copying the last window has 1.15× (next 10 s) and 1.42× (next 60 s) the error of the context mean |
| Changing between clips | at the 3-minute scale, copying the current clip has 0.52× the error of the mean for the next clip |
| Old structure | all 5,400 tokens passed jointly through the frozen CSFM; no loss asked to keep the current 3 minutes |

Mean and copy each win at a different scale, so the new L1 has to keep both the current state and its direction.
Principles: every 10-s window passes through the frozen CSFM on its own, as in L0; all 30 output tokens are learned
(the mean and the copy are baselines to beat, never written into the output or used as training targets); the task
weights come from each sample's own measurement, never from a ranking or a threshold.

## 2. Data and sampling

- **Patient groups.** Training patients are split by `SHA256("gate:" + subject_id) mod 10`: 10% form the *gate*
  group, reserved for the acceptance tests; the rest is *pretrain*. Validation and test patients are not used.
- **Clean clip.** An ICU day has 480 clips of 18 ten-second windows; a clip is clean when all 18 windows hold all
  three channels.
- **Sample.** A pair of adjacent clean clips (t, t+1) on the same ICU day.
- **Subset.** Whole pretrain patients in random order (seed 0) until 1,000 stays (866 patients, 3,373 days); 10% of
  these patients (seed 1) are the validation split. In each stay 10% of the pairs are drawn (seed 2): 123,850
  training and 11,838 validation pairs, out of 1,356,920.

## 3. Frozen CSFM features

CSFM arm A (ViT-B: 12 layers, width 768, 12 heads, patch length 25 samples), frozen. Each 10-s window
(3 × 2,500 samples at 250 Hz) is one sequence of 300 patch tokens plus CLS.

| Step | Shape (one pair) | Note |
|---|---|---|
| raw signal | [36, 3, 2500] | clip t and clip t+1, 18 windows each |
| patch, channel and position embedding | [36, 3, 100, 768] | as in L0; ECG uses its actual lead's channel embedding |
| 12 transformer layers, CLS removed | [36, 3, 100, 768] | patch tokens X; fp16, computed online during training |
| standardization | [36, 3, 100, 768] | per modality and dimension, from 600 training pairs; X_t, X_{t+1} |
| per-modality patch mean h | [36, 3, 768] | stored (`data/extract_h.py`); used for the weights, baselines and probes; the mean over modalities equals L0 |

## 4. Fast/slow weights (offline)

### 4.1 Signal quality

Artifacts must not count as change, so every window is first judged by published rules (`fast_slow/quality.py`):

- **ECG, PPG**: Orphanidou et al. 2015 (IEEE JBHI 19:832), defined on 10-s windows. Beats: ECG by wfdb XQRS (the
  paper used Hamilton–Tompkins), PPG by Elgendi et al. 2013 (two moving averages of 111 and 667 ms on the 0.5–8 Hz
  band-passed, clipped and squared signal, offset 0.02 × its mean). Rules: HR from the beat count in 40–180 bpm, no
  gap over 3 s, longest/shortest beat interval < 2.2; then the mean correlation of each beat with the mean beat
  (window = median beat interval) must reach 0.66 (ECG) or 0.86 (PPG).
- **Resp**: Charlton et al. 2021 (BSPC 65:102339) on 30-s blocks of 3 windows (the paper uses 32 s): 1 Hz low-pass,
  5 Hz, standardized, inverted, detrended; relevant peaks and troughs at 0.2 × the 75th / 25th percentile; good if
  breath-duration SD/mean < 0.25, < 15% of durations outside 0.5–1.5 × the median, valid breaths cover > 60%, and the
  mean breath-template correlation > 0.75.

Good windows: ECG 88%, PPG 78%, Resp 44%. Bad windows are left out of the weight (requiring all 36 windows to be good
would zero the weight of 74% of the PPG pairs).

### 4.2 Weight: predictive gain

For each pair and modality, on good windows only (`fast_slow/weights.py`):

```
a      = mean of h over clip t                     (average state)
c      = mean of h over the last minute of clip t  (latest state, windows 13-18)
E_x    = mean over the windows j of clip t+1 of |h_j - x|^2 / 768,   x in {a, c}
w      = max(0, 1 - E_c / E_a)
```

w is the share of the error of the average state that the latest state removes when forecasting the whole next clip
(the prediction target). A steady pair gets 0, a set of steady pairs gets 0 everywhere, and no threshold is involved.
w = 0 when the last minute or clip t+1 has no good window.

### 4.3 Distribution and an external check

| | ECG | PPG | Resp |
|---|---|---|---|
| mean w | 0.045 | 0.041 | 0.016 |
| w = 0 | 70% | 72% | 87% |
| w > 0.5 | 1.2% | 0.9% | 0.3% |

Monitor HR change between clip t and t+1 (mean absolute change / share above 5 bpm), ECG: w = 0: 1.2 bpm / 3%;
0.1–0.3: 2.5 / 11%; 0.3–0.5: 3.8 / 21%; ≥ 0.5: 4.9 / 31%. Numerics are used for checks only, never in a loss.

### 4.4 Version 1 (replaced)

Version 1 (`fast_slow/v1/`) tested S = log(E_a / E_c) on the first minute of the next clip against 2,000 shuffles of
30-s blocks and turned z-scores into weights with Efron's local false discovery rate. 16–18% of pairs had p < 0.05,
but the whole z distribution shifted and widened (empirical null mean ≈ 0.4, SD ≈ 1.2) instead of showing a separate
fast group, so the weight averaged 0.03 and never exceeded 0.5. HR change rose smoothly with S, with no break: fast
and slow form a continuum, and "significant or not" was the wrong question. The top-weighted PPG pairs were artifact
to clean transitions (`v1/top_waveforms.py`), which led to section 4.1.

## 5. Model (`train/model_l1c.py`)

| Step | Shape | Detail |
|---|---|---|
| **Student encoder** (used downstream) | | |
| input X_t | [B, 18, 3, 100, 768] | LayerNorm + learned window embedding [18, 768] |
| flatten per modality | [3B, 1800, 768] | keys and values; masked windows are padding in the masked view |
| queries | [3B, 10, 768] | 10 learned queries per modality + modality embedding |
| 2 cross-attention blocks | [3B, 10, 768] | pre-norm, 12 heads, FFN 3072, GELU; shared by the modalities |
| 2 self-attention layers (mixer) | [B, 30, 768] | 12 heads, FFN 3072, pre-norm, no dropout; tokens 1-10 ECG, 11-20 PPG, 21-30 Resp |
| LayerNorm + Linear | z [B, 30, 768] | |
| **Decoder** (training only) | | |
| queries | [B, 5400, 384] | window + modality + patch embeddings |
| 2 cross-attention blocks on z̃_t | [B, 5400, 384] | 6 heads, FFN 1536, no self-attention between queries |
| LayerNorm + Linear | X̂_t [B, 18, 3, 100, 768] | |
| **Predictor** (training only) | | |
| 30 slot queries, 2 cross-attention blocks on z_t | ẑ_{t+1} [B, 30, 768] | width 384 |
| **EMA teacher** (training only) | | |
| copy of the student encoder on X_{t+1}, then LayerNorm without parameters | z_{t+1} [B, 30, 768] | no gradient; θ_T ← τθ_T + (1−τ)θ_S, τ from 0.996 to 1 linearly |

Parameters: student encoder 29.0M, decoder 4.5M, predictor 4.5M (37.9M trained); teacher 29.0M (EMA only).

**Masking.** The reconstruction view hides 9 of 18 windows (all three modalities): one contiguous span of 9, or two
spans of 3–6 windows with at least one visible window between (each with probability 1/2). Neighbouring windows are
nearly identical, so single hidden windows could be copied from their neighbours (the reason V-JEPA hides tubes).
The prediction input and the downstream output use the full view.

**Why an EMA teacher.** With the target z_{t+1} from the same trainable encoder (version 1, LeJEPA style with
SIGReg), the easiest way to predict z_{t+1} from z_t is a z that does not change over time. Short tests with a larger
prediction weight collapsed within 300 steps (prediction error near 0, adjacent z nearly equal, SIGReg rising,
fp16 overflow). With the EMA teacher the targets keep a between-sample variance of 0.40 and adjacent clips differ by
11% of it (7.8% in version 1). SIGReg is not used with the teacher; it is only logged.

## 6. Loss

```
l_rec[b,m]  = mean over the 18 × 100 tokens of modality m of |X̂ - X|^2 / 768      (all windows, hidden or not)
l_pred[b,m] = mean over the 10 tokens of modality m of |ẑ_{t+1} - z_{t+1}|^2 / 768
L = mean_b sum_m [ max(1 - w[b,m], 0.1) · l_rec[b,m] + max(w[b,m], 0.1) · l_pred[b,m] ]
```

Both terms are plain MSE, not rescaled. Average weights: reconstruction 0.96, prediction 0.12. Because l_pred
(about 0.011) is about 60 times smaller than l_rec (about 0.67), the prediction term is only about 0.2% of the
loss; see section 9.

Monitored on validation pairs, by w band: reconstruction skill 1 − Σl_rec/Σl_base against mean-pool (the clip mean
in every token) and against window means (54 tokens); hidden windows against the mean of the visible ones;
prediction skill against the latent copy (the teacher's z_t used as z_{t+1}); effective rank and SD of z.

## 7. Training

AdamW (β 0.9, 0.95; weight decay 0.05 except embeddings, queries and 1-D parameters), peak learning rate 2e-4,
300 warmup steps, cosine to 0; gradient clipping 1.0; batch 20 per GPU on 4 GPUs; fp16 with GradScaler; DDP over
Gloo. Four epochs (6,192 steps), then four more from that checkpoint with a fresh warmup to 1e-4 and τ from 0.998
(`--init-from`). The checkpoint with the lowest validation task loss on 3,000 fixed pairs is kept and evaluated on
all 11,838 validation pairs with patient bootstrap intervals.

## 8. Acceptance tests (`acceptance/`)

- **Clips.** Gate patients only. For each of HR, RR and MAP, up to 60 clean clips per patient with that label
  (one shared random order, seed 0): 329 patients and 19,740 clips for HR and RR, 148 patients and 8,714 clips for MAP.
- **Labels** (monitor numerics, per second): clip means of HR, RR, MAP; SD of HR within the clip; HR trend (last
  60 s minus first 60 s); the mean over the next 1 min, the next 3 min, and the 3 min ending 15 min later; and each
  change (future minus current).
- **Features.** z read out as the mean of each modality's 10 tokens (3 × 768); h-bar1 (768, the current fallback);
  per-modality mean (3 × 768); mean + copy (per-modality clip mean and last-minute mean, 6 × 768); and, for future
  targets, copy (the current measured value).
- **Readout.** Ridge regression on all standardized dimensions (alpha by inner 3-fold patient search), 5
  patient-grouped folds; MAE, R² and within-patient R² (both prediction and label centred on each patient's mean);
  1,000 patient bootstrap draws. `--pca 64` gives the first protocol, which keeps 64 principal components and cuts
  most of what z carries (HR R² 0.95 instead of 0.99).
- **Rules** against h-bar1: HR, RR, MAP means non-inferior (lower bound of the R² and within-patient R² differences
  > −0.01); HR SD and HR trend superior (lower bound > 0).

## 9. Results

**Training** (11,838 validation pairs; ECG / PPG / Resp):

| | version 1 | version 2 (8 epochs) |
|---|---|---|
| reconstruction vs mean-pool | 0.266 / 0.305 / 0.230 | 0.274 / 0.317 / 0.245 |
| reconstruction vs window means | 0.254 / 0.289 / 0.211 | 0.263 / 0.301 / 0.226 |
| prediction vs copy, all pairs | (own latent space) | −0.048 / +0.016 / +0.201 |
| prediction vs copy, w ≥ 0.5 | | +0.251 / +0.382 / +0.074 |
| effective rank of z | 72 | 129 |

**Within the clip** (MAE / within-patient R²):

| Task | h-bar1 | version 1 | version 2 | per-modality mean | mean + copy | version 2 vs h-bar1 |
|---|---|---|---|---|---|---|
| HR mean (bpm) | 0.79 / 0.987 | 1.11 / 0.978 | 0.72 / 0.988 | 0.64 / 0.990 | 0.64 / 0.990 | non-inferior |
| RR mean (/min) | 1.82 / 0.598 | 1.79 / 0.603 | 1.65 / 0.639 | 1.63 / 0.645 | 1.63 / 0.644 | non-inferior, better |
| MAP mean (mmHg) | 9.02 / 0.176 | 9.15 / 0.155 | 8.96 / 0.195 | 8.95 / 0.193 | 8.97 / 0.187 | not shown (148 patients) |
| HR SD (bpm) | 0.94 / 0.314 | 0.92 / 0.383 | 0.65 / 0.634 | 0.95 / 0.312 | 0.95 / 0.312 | superior |
| HR trend (bpm) | 1.85 / 0.004 | 1.86 / 0.003 | 1.86 / 0.025 | 1.87 / 0.004 | 1.18 / 0.650 | superior by the rule, but near zero |

**Outside the clip** (MAE / within-patient R²):

| Task | copy | h-bar1 | version 2 | mean + copy |
|---|---|---|---|---|
| HR, next 3 min | 1.58 / 0.926 | 1.88 / 0.923 | 1.81 / 0.928 | 1.72 / 0.934 |
| HR, 15 min later | 2.99 / 0.753 | 3.26 / 0.759 | 3.23 / 0.763 | 3.21 / 0.763 |
| RR, next 3 min | 1.54 / 0.607 | 2.23 / 0.435 | 2.05 / 0.476 | 2.06 / 0.482 |
| MAP, next 3 min | 2.16 / 0.842 | 9.03 / 0.151 | 8.96 / 0.169 | 8.95 / 0.162 |
| HR change, next 3 min | 1.58 / 0.000 | 1.61 / 0.014 | 1.61 / 0.028 | 1.55 / 0.123 |

Copy uses the measured current value, which the waveform features must infer, so it is expected to lead here.

**Reading.** z keeps the current state as well as h-bar1 does for HR and RR and captures HR variability far better
(within-patient R² 0.63 against 0.31), but it does not keep the direction of change: the HR trend inside the clip
is almost unreadable from z (0.025), while two plain means (clip and last minute) reach 0.65, and no feature beats
copy on the future. The later levels therefore keep h-bar1.

**Open issue.** The prediction term is about 0.2% of the loss (section 6), so training is almost pure
reconstruction. Raising w alone cannot fix this (w = 1 everywhere would give about 14%). The next step under
discussion is to predict the next clip's frozen CSFM features instead of the teacher's tokens, which puts both terms
in the same standardized space, and to test copy + z against copy.

## Files

| Path | Role |
|---|---|
| `common_l1c.py` | patient groups, day and window reading, per-modality CSFM readout, pair loading |
| `data/build_pairs.py`, `data/extract_h.py` | sections 2 and 3 |
| `fast_slow/quality.py`, `fast_slow/weights.py` | sections 4.1 and 4.2 |
| `fast_slow/v1/` | version 1 weights and their checks (section 4.4) |
| `train/model_l1c.py`, `train/train_l1c.py` | sections 5-7; `--target shared` and `--weights w` give version 1 |
| `acceptance/numerics.py`, `labels.py`, `features.py`, `probes.py` | section 8 |
| `tests/test_l1_compressor.py` | masking, shapes, the teacher update, SIGReg, the weight, signal quality, probe metrics |
