# Occlusion gap sweep (Person C)

**Question.** When a track misses detections for g frames, does a learned motion model
predict where the person reappears better than OC-SORT's Kalman filter? And does that
depend on whether the motion is near-linear or strongly accelerating?

Code: `gru_motion/eval_gap_sweep.py` (evaluation), `tools/plot_gap_sweep.py` (figures),
`tests/test_gap_sweep.py`.

## Setup

- **Data.** The five holdout sequences of `configs/gru/dancetrack_split_v2.json`
  (DanceTrack train split; the GRUs never train on them, and the official val split is
  never touched). Ground truth comes from `tools/fetch_dancetrack_gt.py`.
- **Anchors.** An anchor is (seq, id, a), where the identity is annotated at every frame
  from a−9 through a+31.
  - History: the 10 boxes a−9 … a.
  - Gap g ∈ {0 … 30}: frames a+1 … a+g are hidden, as simulated missed detections.
  - Target: the ground-truth box at a+g+1, so the horizon is g+1 (OC-SORT's
    `time_since_update`).
  - **Every gap is scored on the same anchors**, so the curves differ only by horizon,
    not by which samples qualify.
- **History noise.** `--history_noise jitter_v1` perturbs the history boxes (never the
  targets) with the same detector-like jitter the noise-augmented GRUs were trained on.
  The noise is drawn once, with a fixed seed.

## Methods

| method | what it does |
|---|---|
| `last_obs` | Repeats the last box. |
| `const_vel` / `const_vel3` | Linear extrapolation, with velocity from the last 1 or 3 frames. |
| `kalman_win` | OC-SORT's `KalmanBoxTracker` (unmodified), fed the same 10 frames as the GRU, then predict-only across the gap. |
| `kalman_track` | The same filter run along the whole ground-truth track up to a: the state the real tracker would hold. It has more history than the GRU. |
| `<name>_direct` | One query per gap, with the last g window slots masked, exactly as `OCSortGRU` builds the window. Only defined on the checkpoint's supported gaps: g=0 for standard checkpoints, g≤3 for gap-aware ones. |
| `<name>_ar` | Autoregressive rollout: predict a+1, feed the prediction back as an observation, slide the window, repeat. Defined for every gap. |

How the Kalman extrapolation works:

- Across a gap, OC-SORT calls `predict()` and then `update(None)`. `update(None)` leaves
  the state unchanged, so the gap prediction is the guarded step `x ← F·x` repeated.
- `kf_extrapolate` does this vectorised across anchors.
- `tests/test_gap_sweep.py` checks it against the real tracker object, including the
  scale-velocity guard.

**Adding a model** (for example Person B's MLP): any checkpoint that `GRUBoxPredictor`
loads works as `--model NAME=PATH`. A different architecture only needs an object with
`predict_xyxy(boxes, mask)` and `support`.

## Metrics and groupings

**Metrics.** For each method and gap:
- mean and median IoU with the target;
- fraction with IoU < 0.3, the OC-SORT association threshold, so a miss here means the
  track cannot re-associate by IoU;
- centre error divided by target height;
- `prefers_other`: the prediction overlaps another ground-truth person more than its own
  target, which is an ID-switch risk.

**Groupings.**
- **`all`**: every anchor.
- **`sequence`**: per sequence. Windows overlap heavily, so the five sequences are the
  independent units. `paired.csv` has learned-minus-reference differences per sequence,
  with a sequence bootstrap.
- **`motion_hist`**: grouped using history only, so no future information. Tertiles of
  the mean constant-velocity residual over the history: `near_linear` / `mid` /
  `high_accel`. An anchor keeps the same label at every gap.
- **`motion_gap`** (*diagnostic*): uses the hidden ground truth. Tertiles, computed per
  gap, of the mean acceleration during the gap, i.e. how non-linear the motion really was
  while the object was unobserved.

## Commands

```
python tools/fetch_dancetrack_gt.py --out datasets_gru/dancetrack_gt
python -m gru_motion.eval_gap_sweep \
    --model gru_std=gru_runs/standard_v1/seed0_a40/best.pt \
    --model gru_noise=gru_runs/noise_augmented/standard_v1_seed0_a40/best.pt \
    --model gru_gap=gru_runs/gap_aware/noise_v1_seed0_a40/best.pt \
    --out_dir gru_runs/evaluations/gap_sweep_clean
python -m gru_motion.eval_gap_sweep ...same models... --history_noise jitter_v1 \
    --out_dir gru_runs/evaluations/gap_sweep_noisy
python tools/plot_gap_sweep.py gru_runs/evaluations/gap_sweep_clean
```

Each output dir holds:
- `curves.csv`: every grouping × method × gap;
- `paired.csv`;
- `summary.json`: checkpoint hashes, cut points, git state;
- `report.md`: tables at selected gaps;
- three PNGs.

A full sweep with no subsampling (29,688 anchors) takes about 30 s on CPU.

## Results on DanceTrack val, all models

The comparison that includes Mubashir's MLP and GRU runs on DanceTrack val (25 sequences,
185,129 anchors), because his models trained on all 40 train sequences, holdout included.
See [PERSON_C_RESULTS.md](PERSON_C_RESULTS.md).

```
python -m gru_motion.eval_gap_sweep --seq_dirs datasets/dancetrack/val/dancetrack* \
    --model gru_noise=gru_runs/noise_augmented/standard_v1_seed0_a40/best.pt \
    --model mlpB=ckpts/motion/mlp_occnoise_s0.pt ... --out_dir gru_runs/evaluations/gap_sweep_val_noisy \
    --history_noise jitter_v1
```

Gap-conditioned checkpoints (`motion_models.MotionPredictor`) are detected automatically
and reported as `<name>_gc`.

## Results on the holdout (Allison's checkpoints)

The three checkpoints in `gru_runs/MODELS.md` (SHA-256 verified):
- `gru_std`: standard;
- `gru_noise`: noise-augmented;
- `gru_gap`: gap-aware.

All 29,688 anchors (52 identities, 5 holdout sequences). Outputs are in
`gru_runs/evaluations/gap_sweep_{clean,noisy}/`.

**The noisy-history run is the realistic one**, because the tracker sees detections, not
ground truth. Below, "KF" means `kalman_win` (OC-SORT's filter fed the same 10 frames).

Mean IoU with the target, noisy history:

| method | g=0 | g=1 | g=3 | g=5 | g=10 | g=30 |
|---|---|---|---|---|---|---|
| last observation | 0.847 | 0.781 | 0.684 | 0.619 | 0.522 | 0.360 |
| KF | 0.798 | 0.733 | 0.626 | 0.544 | 0.399 | 0.164 |
| gru_std (rollout) | 0.838 | 0.767 | 0.669 | 0.606 | 0.507 | 0.331 |
| gru_noise (rollout) | **0.868** | **0.807** | **0.715** | **0.651** | **0.549** | **0.369** |
| gru_gap (direct for g ≤ 3, then rollout) | 0.865 | 0.804 | 0.711 | 0.640 | 0.533 | 0.340 |

High-acceleration history, noisy (the case the project targets):

| method | IoU g=0 | IoU g=3 | IoU g=10 | IoU<0.3 g=3 | IoU<0.3 g=10 |
|---|---|---|---|---|---|
| KF | 0.727 | 0.506 | 0.262 | 13.4% | 58.3% |
| gru_noise (rollout) | 0.830 | 0.633 | 0.458 | 2.1% | 24.5% |

Findings:

1. **Every GRU beats OC-SORT's Kalman filter at every gap from 0 to 30, in all 5
   sequences, in both the clean and the noisy run.**
   - gru_noise vs KF, noisy: +0.072 IoU at g=0, +0.089 at g=3, +0.144 at g=10. All 95%
     sequence-bootstrap CIs exclude 0.
   - It still holds against `kalman_track` (the full-track state the real tracker holds),
     clean: gru_std +0.085 at g=0, +0.052 at g=3, +0.049 at g=10, 5/5 sequences.
2. **The gain is largest for non-linear motion.**
   - In the high-acceleration tertile at g=3, the fraction of predictions that can no
     longer re-associate by IoU (IoU < 0.3) falls from 13.4% (KF) to 2.1%.
   - For near-linear history the gap is smaller: 0.808 vs 0.757 IoU at g=3.
3. **Noise augmentation is what makes the GRU robust to detector-like input.**
   - Clean histories: gru_std is the best model (0.906 at g=0).
   - Noisy histories: gru_std falls to 0.838, *below* repeating the last box (0.847).
     gru_noise holds 0.868.
   - This matches the tracking ranking: gru_noise has the best val HOTA, 52.49.
4. **Gap-aware training buys nothing over rolling out the noise-augmented GRU.**
   - At g=1–3, the gap-aware model's direct query scores 0.001–0.005 IoU *below* gru_noise
     rolled out autoregressively, in all 5 sequences (noisy).
   - Clean, the two are tied (mixed signs, |Δ| ≤ 0.005).
   - This is consistent with gap-aware tracking HOTA (51.96) being below gru_noise
     (52.49).
5. **At long gaps the GRU converges to "stay put", while the KF keeps extrapolating and
   drifts away.**
   - Beyond ~10 frames, gru_noise is only slightly above the last observation (0.369 vs
     0.360 at g=30).
   - The KF falls far below it (0.164 at g=30). It is below the last observation even at
     g=0 (0.812 vs 0.886 clean), which reproduces the "KF worse than CV" puzzle (Person B).
6. **Suggested tracker experiment (Person A).**
   - `OCSortGRU` currently falls back to the KF whenever the trailing gap exceeds the
     checkpoint's support, i.e. at every gap > 0 for gru_noise.
   - Rolling gru_noise out across the gap instead is better than the KF at every horizon
     tested here, and needs no retraining.

## Caveats

- `kalman_track` is skipped with `--history_noise`, because its whole-track history would
  be clean ground truth.
- These are prediction-quality results, not tracking results. In `OCSortGRU` the GRU is
  only queried for gaps ≤ 3 (gap-aware) or 0 (standard); larger gaps fall back to the
  Kalman filter. The long-gap `_ar` curves show what extending GRU use to long gaps would
  buy.
- The holdout has only 52 identities across 5 sequences. Read per-sequence consistency
  (`paired.csv`, `method_better_in`) before trusting small differences.
