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

## Caveats

- `kalman_track` is skipped with `--history_noise`, because its whole-track history would
  be clean ground truth.
- These are prediction-quality results, not tracking results. In `OCSortGRU` the GRU is
  only queried for gaps ≤ 3 (gap-aware) or 0 (standard); larger gaps fall back to the
  Kalman filter. The long-gap `_ar` curves show what extending GRU use to long gaps would
  buy.
- The holdout has only 52 identities across 5 sequences. Read per-sequence consistency
  (`paired.csv`, `method_better_in`) before trusting small differences.
