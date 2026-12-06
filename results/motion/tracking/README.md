# Motion models inside OC-SORT: DanceTrack val tracking results

These are the checkpoints in `ckpts/motion/` (4 training configs × MLP/GRU × seeds 0–2), each run end to end inside OC-SORT on the 25 DanceTrack val sequences and scored with the official TrackEval (`baseline_results/scripts/run_trackeval.py`).

## Setup

- **Tracker:** OC-SORT with default settings, on the same cached YOLOX detections (`pretrained/ocsort_dance_model.pth.tar`) as every other run in the project.
- **Integration:** `predict_ocsort_trackers` from `motion_models/predictor.py`, used exactly as `motion_models/README.md` describes.
  - It is called right after the Kalman predict step, and replaces the first-association box for every track with at least 2 observations (`min_obs=2`), including tracks with a trailing gap.
  - The Kalman filter still runs for every track. OCM, OCR, ORU and the output boxes are unchanged.
- **Code:** the tracker wrapper (`trackers/ocsort_motion.py`, `--tracker ocsort_motion --motion_ckpt ...`) lives on branch `experiment/gru-direct`. It needs the `_predict_boxes` hook in `trackers/ocsort_tracker/ocsort.py` that was added there.
- **Checkpoints:** each run's `tracker_config.json` records the checkpoint path and SHA-256. All 36 match the files committed on this branch.
- **Baseline:** OC-SORT with its Kalman filter, on the same detections: HOTA 51.54, IDF1 50.85, IDSW 1902.

## Results (mean over 3 seeds)

| Model | HOTA (± sd) | AssA | IDF1 | IDSW | Seeds > OC-SORT | p vs OC-SORT |
|---|---|---|---|---|---|---|
| OC-SORT (Kalman) | 51.54 | 34.46 | 50.85 | 1902 | – | – |
| **mlp_center** | **52.87 ± 0.31** | **36.23** | **52.27** | 1917 | 3/3 | 0.018 |
| gru_center | 52.34 ± 0.17 | 35.48 | 51.78 | 1946 | 3/3 | 0.016 |
| mlp_occnoise | 52.01 ± 0.04 | 35.04 | 51.09 | 1907 | 3/3 | 0.002 |
| gru_occnoise | 51.42 ± 0.31 | 34.34 | 50.30 | 1954 | 1/3 | 0.573 |
| mlp_clean | 51.19 ± 0.47 | 33.89 | 49.47 | 1887 | 1/3 | 0.324 |
| gru_clean | 51.45 ± 0.26 | 34.30 | 50.23 | 1893 | 1/3 | 0.606 |
| mlp_occ | 50.88 ± 0.19 | 33.48 | 49.69 | 1994 | 0/3 | 0.026 (worse) |
| gru_occ | 51.05 ± 0.25 | 33.76 | 50.08 | 1994 | 0/3 | 0.075 |

The p-value is a two-sided one-sample t-test of the per-seed HOTA against 51.54. It has only 2 degrees of freedom, so read it as indicative.

### Gap ablation (`occnoise` checkpoints)

| Setting | MLP HOTA | GRU HOTA |
|---|---|---|
| Default: any track with ≥ 2 observations, any gap | **52.01 ± 0.04** | **51.42 ± 0.31** |
| `_nogap`: model only on tracks detected in the previous frame (`--motion_max_gap 1`) | 51.69 ± 0.18 | 50.94 ± 0.25 |
| `_full10`: previous frame *and* 10 stored observations (`--motion_max_gap 1 --motion_min_obs 10`) | 51.87 ± 0.23 | 51.25 ± 0.23 |

## Findings

1. **The centre-only MLP is the best tracker:** +1.33 HOTA and +1.42 IDF1 over OC-SORT, with all 3 seeds above the baseline.
2. **Predicting across gaps helps.** Restricting the model to tracks seen in the previous frame costs 0.3–0.5 HOTA.
3. **MLP ≥ GRU** in every configuration.
4. **Box noise during training is necessary.** Occlusion training without noise (`occ`) is *worse* than OC-SORT; adding noise (`occnoise`) makes it better.
5. **ID switches do not drop.** The gain is in association accuracy (AssA) and IDF1.
6. **Speed:** about 520–700 FPS tracker-only on an M2 CPU, against about 1450 FPS for OC-SORT. Both are far faster than the detector (about 4 FPS).

## Files

- `summary.csv`: the table above.
- `runs.csv`: one row per run.
- `runs/<model>_s<seed>[_nogap|_full10]/`:
  - `pedestrian_summary.txt`: TrackEval pooled metrics.
  - `pedestrian_detailed.csv`: TrackEval metrics per sequence.
  - `tracker_config.json`: tracker settings, checkpoint config and SHA-256.
- `11_motion_models_tracking.png`: HOTA, IDF1 and IDSW, one dot per seed.
- `12_motion_models_gap_ablation.png`: gap prediction on vs off.

The raw tracker outputs for the same 36 runs (per-frame boxes and track IDs, MOT format) are attached to the GitHub release [`motion-models-tracker-outputs-2026-12-06`](https://github.com/allisondu/oc-sort-gru/releases/tag/motion-models-tracker-outputs-2026-12-06) as `motion_models_tracker_outputs.zip` (86 MB).
