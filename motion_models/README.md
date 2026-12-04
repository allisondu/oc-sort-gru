# Motion models (Person B)

Learned motion predictors (MLP, GRU) and baselines for OC-SORT on DanceTrack.

## One interface for every predictor

```python
pred.predict(hist, dt, valid) -> (n, 4) boxes [cx, cy, w, h] at the target frame
```

| arg | shape | meaning |
|---|---|---|
| `hist`  | (n, K, 4) | last K **observed** boxes, oldest first, cxcywh |
| `dt`    | (n, K)    | frames before the target each box was seen (negative; `dt[:, -1] = -gap`) |
| `valid` | (n, K)    | False for padding (tracks with < K observations) |

This handles one-step prediction (gap 1), occlusion (gap g), detector dropouts
inside the history, and young tracks, with no autoregressive rollout. Implemented by
`ConstantPosition`, `ConstantVelocity`, `OCSortKF`, and `MotionPredictor` (trained nets).

`OCSortKF` is the tracker's exact filter run batched; `tools/motion/check_kf_matches_tracker.py`
verifies it against `trackers/ocsort_tracker` to < 1e-6 px.

## Using a trained model inside OC-SORT (Person A)

```python
from motion_models import MotionPredictor, predict_ocsort_trackers
predictor = MotionPredictor.load("ckpts/motion/gru_occnoise_s0.pt", device="cpu")

# in OCSort.update(), right after the loop that calls self.trackers[t].predict():
trks[:, :4] = predict_ocsort_trackers(predictor, self.trackers, trks[:, :4], min_obs=2)
```

* One batched forward pass for all tracks per frame (not one call per track).
* Tracks with fewer than `min_obs` observations keep the Kalman box.
* Only the association box changes; the KF still runs, and OCM/OCR/ORU are untouched.
* The tracker does not store a track's first detection in `trk.observations`,
  so histories are one box shorter than the track's age. That's harmless; don't
  change the tracker to fix it, because OCM reads that dict and baseline numbers would move.
* Use the `occnoise` checkpoints. They were trained on jittered, gappy histories like
  real detections; `clean` ones only replicate the original standalone test.

## Training configs (`tools/motion/run_all.sh`)

| name | flags | purpose |
|---|---|---|
| `clean`    | none | replicates the first standalone slide |
| `occ`      | `--occ-p 0.5 --max-gap 30 --drop-p 0.1 --trunc-p 0.2` | occlusion-aware training |
| `occnoise` | `occ` + `--noise 0.03` | detector-like jitter; **use this in the tracker** |
| `center`   | `occnoise` + `--mode center` | center-only ablation (w, h from last observation) |

× MLP/GRU × seeds 0, 1, 2 = 24 runs, about a few minutes each on a GPU.
Checkpoints are saved with their normalization stats and config (`.pt` + `.json`).

## Outputs

* `results/motion/one_step.csv`: one-step table (mean IoU, accel bins, IoU<0.3/0.5 %,
  5th-percentile IoU, center error in px and % of box diagonal, µs/pred), mean ± std over seeds
* `results/motion/gap_sweep.csv/.png`: IoU and IoU<0.3 rate vs. frames since last observation
* `results/motion/kf_diag.csv`: why the KF trails constant velocity (center/size swap,
  velocity process-noise sweep, warm-up length)

`--noise 0.03` is a guess at YOLOX box error. To calibrate it, match cached val detections
to GT (IoU > 0.5) and measure the std of (det − gt)/w, (det − gt)/h.
