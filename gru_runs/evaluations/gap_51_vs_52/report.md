# Why our OC-SORT baseline gives 51.54 HOTA on DanceTrack val instead of the published 52.1

## Summary

- **Detection quality matches, association differs.** Our detection metrics match the published ones (DetA 77.35 vs 77.2, MOTA 87.29 vs 87.3). The gap is entirely in association (AssA 34.46 vs 35.3, IDF1 50.85 vs 51.6).
- **Interpolation is ruled out.** It is the usual post-processing step that adds about 0.5 HOTA, but applying it pushes DetA and MOTA well above the published values.
- **Sub-pixel detection noise is the likely cause.** Shifting our detections by sub-pixel amounts (FP16 rounding, or 0.25 px jitter), which is the kind of difference FP16-on-CUDA vs FP32-on-Apple-MPS inference produces, moves OC-SORT between 51.15 and 51.54 HOTA (sd 0.15). Detection metrics stay unchanged.
- **Conclusion:** the 0.56 gap is consistent with numerical differences in the detector run being amplified by association. We found no configuration difference. We cannot reproduce the authors' exact detections, so this is the most likely explanation rather than a proof.
- **The GRU result is robust to this.** On every perturbed detection set, the best GRU configuration beats OC-SORT on the same detections: 10 of 10 pairs, +0.82 HOTA on average, at least +0.28. Our original OC-SORT number (51.54) is the highest of the five baseline variants, so the headline comparison is, if anything, conservative.

## 1. What matches and what does not

| | HOTA | DetA | MOTA | AssA | IDF1 |
|---|---|---|---|---|---|
| Published (`docs/MODEL_ZOO.md`) | 52.1 | 77.2 | 87.3 | 35.3 | 51.6 |
| Ours (FP32, Apple MPS) | 51.54 | 77.35 | 87.29 | 34.46 | 50.85 |

**Settings checked against the official runner** (`tools/run_ocsort_dance.py` → `yolox/evaluators/mot_evaluator_dance.py::evaluate_ocsort`):
- The same `OCSort(...)` arguments, from the same `utils/args.py` defaults.
- The same `min_box_area` filter, with no aspect-ratio filter for DanceTrack.
- A new tracker created on each sequence's first frame.
- The same TrackEval scoring.

**Remaining differences:**
- The official detections were produced with FP16 on CUDA (`--fp16`); ours used FP32 on Apple MPS.
- The official code can also load its own cached detection files (`dance_detections1/*.pkl`), which aren't distributed.

## 2. Interpolation is not the explanation

We applied OC-SORT's own linear interpolation (`tools/interpolation.py`, copied as `tools/interpolate_tracks.py`, n_min=30, n_dti=20) to our baseline output:

| | HOTA | DetA | MOTA | AssA | IDF1 | IDSW |
|---|---|---|---|---|---|---|
| Ours + interpolation | 52.24 | 78.69 | 89.71 | 34.82 | 51.36 | 1579 |

HOTA lands near 52.1, but DetA (+1.5) and MOTA (+2.4) overshoot the published values, which our non-interpolated run matches. So the published val number is not interpolated. (The published **test** number, 55.1, is the interpolated one; 54.6 without.)

## 3. Sensitivity of association to sub-pixel detection changes

These runs use the same cached detections, slightly perturbed. FP16 rounding moves box coordinates by at most 0.24 px at network-input scale.

| Detection variant | OC-SORT HOTA | DetA | AssA | IDF1 | MOTA | Best GRU (K=10), seed 0 / seed 1 |
|---|---|---|---|---|---|---|
| Original (FP32) | 51.54 | 77.35 | 34.46 | 50.85 | 87.29 | 51.97 / 51.81 |
| FP16-rounded boxes | 51.15 | 77.40 | 33.92 | 50.30 | 87.27 | 52.22 / 52.28 |
| Jitter σ=0.25 px, seed 0 | 51.37 | 77.33 | 34.25 | 50.65 | 87.32 | 52.36 / 52.19 |
| Jitter σ=0.25 px, seed 1 | 51.48 | 77.26 | 34.42 | 50.86 | 87.30 | 52.39 / 52.14 |
| Jitter σ=0.25 px, seed 2 | 51.40 | 77.36 | 34.26 | 50.60 | 87.27 | 52.68 / 51.99 |

- **OC-SORT across the five variants:** mean 51.39, sd 0.15, range 51.15–51.54. Detection metrics stay within ±0.1.
- **GRU minus OC-SORT on the same detections:** +0.43, +0.28, +1.07, +1.14, +0.99, +0.82, +0.90, +0.66, +1.29, +0.60. That's mean +0.82, and all 10 are positive.

## Files

- `interp_baseline/` holds the interpolated baseline outputs and TrackEval results.
- `det_cache_{fp16,jit0,jit1,jit2}/` hold the perturbed detection caches.
- `trackeval_{variant}/` and `trackeval_gruk10_s{0,1}_{variant}/` hold the TrackEval outputs.
- Tracker outputs are in `YOLOX_outputs/gap_baseline_*` and `YOLOX_outputs/gap_gruk10_*`.
