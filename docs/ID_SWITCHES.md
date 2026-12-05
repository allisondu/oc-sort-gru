# ID-switch analysis: baseline vs GRU tracker (Person C)

`tools/find_id_switches.py` takes the tracker outputs of two runs, for example baseline
OC-SORT and OC-SORT+GRU on DanceTrack val. It finds every ID switch, labels its cause,
pairs switches across the two runs, and draws before/after strips for a few switches the
GRU fixed and a few it introduced. Tests are in `tests/test_find_id_switches.py`.

```
python tools/find_id_switches.py --gt_root datasets/dancetrack/val \
    --run_a YOLOX_outputs/baseline/baseline_val --name_a ocsort \
    --run_b <GRU run>/<expn>_val --name_b gru \
    --out gru_runs/evaluations/idsw_ocsort_vs_gru \
    --trackeval_a baseline_results/trackeval/val_all/pedestrian_detailed.csv \
    [--trackeval_b <GRU run's pedestrian_detailed.csv>] [--img_root datasets/dancetrack/val]
```

Inputs:
- The run folders are the `<seq>.txt` files that `tools/run_ocsort_dance_local.py` writes.
- `--img_root` is optional. Without it, the strips are drawn on a blank canvas.

## What counts as a switch

The tool replays TrackEval's CLEAR matching (`trackeval/metrics/clear.py`):

- **Matching.** Each frame, ground-truth (GT) boxes are paired with track boxes by
  Hungarian assignment at IoU ≥ 0.5. Keeping last frame's pairing gets a bonus.
- **Switch.** A GT person's matched track ID differs from the last ID it was matched to.
- **Check.** The test suite confirms the counts equal the repo's TrackEval `CLEAR` on
  random scenes.
- **On real runs.** `--trackeval_a/b` compares the per-sequence totals with TrackEval's
  `pedestrian_detailed.csv`, and `report.md` shows "matches" or "MISMATCH".

## What each switch records

| field | meaning |
|---|---|
| `frames_unmatched` | Frames the person went unmatched before the switch (0 = consecutive frames). |
| `cause` | `swap`: two people exchanged tracks.<br>`stolen`: the person's old track is now on a neighbour.<br>`rebirth`: the old track was lost and a brand-new track started.<br>`takeover`: an older track that was on someone else, or was a false positive, latched on. |
| `max_overlap`, `closest_gt` | The strongest overlap with another GT person between the last match and the switch. |
| `motion` | Near-linear / mid / high-acceleration motion before the person was lost. Same measure as the gap sweep. The tertile cut points come from all GT boxes, so `report.md` gives switches per 1000 GT boxes in each motion class. |
| `status` | Switches on the same GT person within `--match_tol` (10) frames are paired across the runs. Unpaired run-A switches are `fixed` by run B; unpaired run-B switches are `introduced`. |

## Outputs

- `events.csv`: one row per switch.
- `summary.json`: per-run totals by cause, motion and status, and per-sequence fixed /
  introduced counts.
- `report.md`: the same as tables, plus links to the example figures.
- `examples/*.png`: run A above run B, at frames t0−3, t0 (last match), mid-gap, the
  switch, and switch+3.

Per-sequence ΔHOTA comes from Allison's `tools/compare_tracking_runs.py`. This tool adds
the switch-level "why", with figures.

## Smoke test (simulated, not a result)

The tool has not been run on real detections yet. As a check, detections were simulated
from the holdout ground truth: training-style jitter, 5% random misses, and 70% misses
for people standing behind someone they overlap. OC-SORT and OC-SORT+GRU (a stand-in
noise-trained checkpoint) were run on them:

- ID switches: 165 vs 156.
- 25 switches fixed and 16 introduced by the GRU tracker.
- Switch rate rises from near-linear to high-acceleration motion for both trackers.

These are not DanceTrack val numbers.
