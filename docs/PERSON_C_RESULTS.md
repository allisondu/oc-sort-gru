# Occlusion evaluation: results (Person C)

**Question.** Does a learned motion model beat OC-SORT's Kalman filter (KF) when a person
is missed for some frames, and is the gain largest for non-linear motion?

**Short answer.**
- **Prediction: yes, at every gap.**
  - On DanceTrack val, every learned model beats the KF at every gap from 0 to 30 frames.
  - The gain is largest for high-acceleration motion.
- **Tracking: only partly.** The best configuration removes about 42 ID switches out of
  1,902 (−2.2%).
  - The removed switches are almost all after short gaps of 1–3 frames.
  - The GRU itself is never queried for a track with a gap. This configuration only uses
    it on tracks with 10 of 10 frames observed.

Methods are documented in [GAP_SWEEP.md](GAP_SWEEP.md) and [ID_SWITCHES.md](ID_SWITCHES.md).

## Data and models

**Data.**
- DanceTrack val: 25 sequences, 264 identities.
- Ground truth: `datasets/dancetrack/val/<seq>/gt/gt.txt`, fetched from the public archive.
- Tracker outputs: Allison's release `tracker-outputs-2026-12-06`.
- Per-sequence TrackEval results: `gru_runs/evaluations/per_run_trackeval/`.

**Models.** None of them trained on val.
- Allison's GRUs (`gru_runs/MODELS.md`):
  - standard (`gru_std`);
  - noise-augmented (`gru_noise`);
  - gap-aware (`gru_gap`).
- Mubashir's models (`ckpts/motion/`):
  - MLP `mlp_occnoise_s0` (`mlpB`);
  - GRU `gru_occnoise_s0` (`gruB`).
  - Both are gap-conditioned: they take the number of missed frames as an input and predict
    the reappearance frame in one step.

**Training data.** Mubashir's models trained on all 40 DanceTrack train sequences, which
include the 5-sequence holdout used in the earlier sweep. **That is why the comparison
across all models uses val.** Val was only used to monitor his training, not to choose
checkpoints.

## 1. Gap sweep on val

`gru_runs/evaluations/gap_sweep_val_{clean,noisy}/`. 185,129 anchors, gaps 0–30, every gap
scored on the same anchors.

Mean IoU with the reappearance box, noisy history (detector-like jitter):

| method | g=0 | g=1 | g=3 | g=5 | g=10 | g=30 |
|---|---|---|---|---|---|---|
| repeat last box | 0.868 | 0.818 | 0.739 | 0.682 | 0.587 | 0.413 |
| KF (OC-SORT) | 0.833 | 0.781 | 0.692 | 0.619 | 0.478 | 0.209 |
| gru_noise (rollout) | **0.888** | **0.841** | **0.765** | **0.709** | **0.610** | **0.421** |
| gru_gap (direct for g ≤ 3, then rollout) | 0.885 | 0.838 | 0.762 | 0.698 | 0.595 | 0.392 |
| mlpB (gap-conditioned) | 0.885 | 0.828 | 0.749 | 0.706 | 0.607 | 0.413 |
| gruB (gap-conditioned) | 0.883 | 0.825 | 0.737 | 0.697 | 0.599 | 0.405 |

High-acceleration third of anchors, noisy. "Fraction lost" is the fraction of predictions
with IoU < 0.3, the point at which OC-SORT can no longer re-link the person:

| method | IoU g=3 | IoU g=10 | fraction lost g=3 | fraction lost g=10 |
|---|---|---|---|---|
| KF | 0.591 | 0.346 | 6.7% | 42.3% |
| gru_noise (rollout) | 0.698 | 0.525 | 1.3% | 15.7% |
| mlpB | 0.687 | 0.525 | 1.4% | 14.9% |

Near-linear motion, by comparison, at g=3: KF 0.793 vs gru_noise 0.835.

### Findings

1. **Every learned model beats the KF at every gap from 0 to 30, in clean and noisy
   history.** Every 95% sequence-bootstrap CI excludes 0.
   - The noise-trained models win in 23–25 of 25 sequences at every gap.
   - On noisy history the standard GRU is the weakest learned model (17–20 / 25).
   - This repeats the holdout result on six times more data.
2. **The gain is largest for non-linear motion.** For high-acceleration motion at g=10, the
   KF loses the person 42% of the time and the learned models about 15%.
3. **The models are close to one another.**
   - At gaps 1–3, Allison's noise GRU fed its own predictions frame by frame is slightly
     ahead of Mubashir's MLP: 0.841 vs 0.828 at g=1.
   - From about g=5 on they are level.
   - Mubashir's MLP and GRU are within about 0.01 of each other, the MLP slightly ahead.
   - Gap-aware training again adds nothing over the frame-by-frame noise GRU.
4. **At long gaps every learned model converges to "stay put", while the KF keeps
   extrapolating and drifts away.**
   - At g=30 the learned models score 0.38–0.42, around repeating the last box (0.41).
   - The KF falls to 0.21.

### Mubashir's variants (val, noisy history)

`gru_runs/evaluations/gap_sweep_val_noisy_personB_variants/`: every MLP/GRU config at seed 0,
plus seeds 0–2 of `occnoise`. Mean IoU, all anchors:

| model | g=0 | g=3 | g=10 | g=30 | fraction lost g=10 |
|---|---|---|---|---|---|
| KF | 0.833 | 0.692 | 0.478 | 0.209 | 23.8% |
| MLP clean | 0.849 | 0.662 | 0.206 | 0.000 | 84.7% |
| MLP occ | 0.850 | 0.716 | 0.590 | 0.398 | 8.9% |
| MLP occnoise (seeds 0–2) | 0.885 | 0.749–0.752 | 0.607–0.608 | 0.411–0.415 | 8.7–8.8% |
| MLP center (occnoise, centre only) | 0.880 | 0.754 | 0.605 | 0.411 | 8.8% |
| GRU clean | 0.849 | 0.670 | 0.364 | 0.028 | 37.1% |
| GRU occnoise (seeds 0–2) | 0.883 | 0.737–0.741 | 0.599–0.602 | 0.404–0.409 | 8.6–8.7% |

- **Seeds barely matter.** Within each model the three seeds differ by at most 0.005 IoU
  at every reported gap.
- **Occlusion training is essential for gap-conditioned models.**
  - The `clean` checkpoints only ever saw one-frame-ahead targets.
  - Given longer gaps they fall apart: the clean MLP scores 0.000 IoU at g=30. **Never
    use them with gaps.**
  - Adding noise on top of occlusion training is worth about +0.035 at short gaps.
- **Predicting the box size adds almost nothing.** The centre-only models (box size
  carried over from the last frame) are within 0.005 of the full-box models.
- **MLP ≥ GRU** for Mubashir's architecture at every gap, by up to about 0.01.

### Allison's partial-history GRU (the headline tracker's model) across gaps

`gru_runs/evaluations/gap_sweep_val_{noisy,clean}_partial/`: the five
`gru_runs/seeds_mac/partial/seed{0-4}` checkpoints.
- They cannot be queried directly across a gap: their `max_trailing_gap` is 0.
- So they are fed their own predictions frame by frame (`_ar`). No retraining is needed.

Noisy history, mean IoU (± sd over the 5 seeds):

| model | g=0 | g=1 | g=3 | g=10 | g=30 | lost g=3 | lost g=10 |
|---|---|---|---|---|---|---|---|
| KF | 0.833 | 0.781 | 0.692 | 0.478 | 0.209 | 2.8% | 23.8% |
| partial GRU, frame by frame | 0.888 ± 0.000 | 0.840 ± 0.000 | 0.764 ± 0.001 | 0.607 ± 0.001 | 0.415 ± 0.002 | 0.5% | 9.7% |
| noise GRU, frame by frame | 0.888 | 0.841 | 0.765 | 0.610 | 0.421 | 0.5% | 9.5% |
| mlpB (gap-conditioned) | 0.885 | 0.828 | 0.749 | 0.607 | 0.413 | 0.6% | 8.7% |

- **It beats the KF at every gap**, in at least 23 of 25 sequences, with every bootstrap
  CI above 0. The same holds on clean history.
- **It is practically identical to the noise GRU** (within 0.006 IoU) and very stable
  across seeds (sd ≤ 0.002).
- **Choosing between the two ways to predict across a gap:**
  - Feeding the GRU its own predictions is about 0.01–0.015 IoU ahead of Mubashir's MLP
    at gaps of 1–3.
  - The MLP loses slightly fewer people at long gaps: 8.7% vs 9.7% at g=10.
  - Either is a reasonable choice. The tracker experiment should decide.

## 2. ID switches: baseline vs GRU tracker runs

`gru_runs/evaluations/idsw_ocsort_vs_k10_s0/` has the full report and 12 example strips
drawn on real frames. `gru_runs/evaluations/idsw_all/` has every seed and control.

**Check.** For all 19 runs, the switch counts equal the official TrackEval IDSW in every
sequence.

When OC-SORT's 1,902 switches happen, by how long the person had gone unmatched:

| | 0 frames | 1–3 frames | ≥ 4 frames |
|---|---|---|---|
| OC-SORT switches | 250 (13%) | 747 (39%) | 905 (48%) |
| k10 GRU, change (5 seeds) | −1.4 ± 2.1 | **−59.2 ± 7.2** | +18.4 ± 6.0 |
| noise GRU, change (5 seeds) | −2.8 ± 1.1 | **−58.8 ± 7.5** | +21.6 ± 3.6 |
| repeat-last-box control, change | +9 | −25 | +26 |

Change by cause after 1–3 unmatched frames, mean over 5 seeds:

| cause | k10 GRU | noise GRU |
|---|---|---|
| takeover | −42.6 ± 6.9 | −43.0 ± 5.8 |
| rebirth | −10.0 ± 1.6 | −10.4 ± 3.2 |
| stolen | −9.0 ± 2.1 | −7.2 ± 2.6 |

A takeover is an older track, previously on someone else, latching onto the returning
person.

### Findings

5. **87% of ID switches happen after the person went unmatched; the median gap is 3
   frames.** The switch problem is an occlusion problem.
6. **The GRU's net reduction is entirely after short gaps of 1–3 frames, and it comes
   mostly from fewer takeovers.**
   - The returning person's own track is not GRU-predicted there: it has a trailing gap,
     so the tracker falls back to the KF.
   - The likely mechanism is that neighbouring tracks, which do have full histories and use
     the GRU, predict tighter boxes and no longer grab the returning person's detection.
   - Repeating the last box gets part of this (−30 takeovers after 1–3 frames), so some of
     the gain is simply "not using the KF's extrapolation".
7. **Switches after long gaps of 4 or more frames rise slightly in every GRU variant
   (+15 to +22).** They make up the largest group (905), and the tracker never uses the
   GRU there.
8. **The GRU's net change is small.**
   - k10, 5-seed mean: 320 switches fixed vs 278 introduced.
   - Switches per 1,000 ground-truth boxes, near-linear / mid / high-acceleration:
     4.6 / 8.3 / 11.3 for OC-SORT.
   - Change with k10: +3, −19, −26. The reduction is concentrated in non-linear motion.

## 3. Per-sequence ΔHOTA vs scene conditions

`gru_runs/evaluations/sequence_conditions/` (`tools/sequence_conditions.py`). ΔHOTA is the
seed-mean HOTA minus OC-SORT, per sequence. The means match Allison's seed report.

| method | mean ΔHOTA | sequences better / worse | Spearman ρ with acceleration | with crowding | with people per frame |
|---|---|---|---|---|---|
| k10 GRU (5 seeds) | +0.45 | 15 / 10 | −0.13 (p 0.54) | −0.30 (p 0.15) | −0.20 (p 0.34) |
| noise GRU (5 seeds) | +0.13 | 11 / 14 | −0.16 (p 0.45) | −0.16 (p 0.44) | −0.03 (p 0.89) |
| repeat-last-box control | −1.30 | | | | |
| constant-velocity control | −1.87 | | | | |

### Findings

9. **Per-sequence ΔHOTA is dominated by seed noise.**
   - The same configuration with a different seed moves a single sequence by up to 7 HOTA
     points (seed sd 6–7 on dancetrack0004, 0005 and 0097).
   - One early identity decision changes everything after it in that sequence.
   - Single-seed per-sequence differences should not be read as "the GRU helps on this
     sequence".
10. **No scene condition predicts where the GRU helps.** With 25 sequences only a strong
    relation would show. The (non-significant) signs point slightly the other way:
    smaller gains in crowded, high-acceleration sequences.
11. **The GRU beats both no-model controls by about 1.8–2.3 HOTA.** Replacing the KF box
    with a simple rule hurts tracking; the learned model's box helps.

## What this means for the project

- **Prediction.** The claim that a learned motion model predicts non-linear motion better
  than the KF holds clearly.
- **Tracking.** The tracking gain is small because the GRU is used where it matters least:
  - It replaces the KF only on gap-free tracks.
  - 87% of switches follow a gap.
  - Switches after gaps of 4 or more frames, the largest group, never get a learned
    prediction.
- **Next experiment (Person A).** Let the tracker use a learned prediction across the gap.
  Either is better than the KF at every gap from 1 to 30:
  - feed gru_noise its own predictions frame by frame; or
  - use Mubashir's MLP, which takes the gap as an input.

  Then rerun this ID-switch analysis on the result. The ≥ 4-frame bucket is where any gain
  should show up.
