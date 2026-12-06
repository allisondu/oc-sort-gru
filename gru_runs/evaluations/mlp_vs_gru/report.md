# MLP vs GRU motion models inside OC-SORT (DanceTrack val)

**Both models plug into the same place.** Each replaces the Kalman box in OC-SORT's first association step for eligible tracks, batched across tracks, with the Kalman filter as the fallback (short histories, or a track missed in the previous frame). Everything else is shared:
- the same input features: a 10-slot window with observed mask
- the same targets, normalisation and training data
- the same noise augmentation and selection rule
- the same checkpoint format and tracker code

The only difference is the sequence model:
- **GRU:** 1 layer, 64 hidden units.
- **MLP:** the flattened window into 2×96 ReLU layers.

Each model was trained with 5 seeds on Great Lakes (A40) and tracked on the Mac with the cached YOLOX detections, using OC-SORT defaults and the official TrackEval.

| Model | Params | HOTA | AssA | IDF1 | IDSW | Seeds > OC-SORT | Tracker FPS (8 thr / 1 thr) | ms/frame | Offline IoU clean / noisy |
|---|---|---|---|---|---|---|---|---|---|
| OC-SORT (Kalman) | – | 51.54 | 34.46 | 50.85 | 1902 | – | 1448 / 1445 | 0.69 | Kalman: 0.8118 / 0.7977 |
| GRU, noise-augmented | 13,892 | 51.89 ± 0.50 | 34.91 | 50.91 | 1862 | 4/5 | 865 / 872 | 1.16 | 0.8873 / 0.8662 |
| MLP, noise-augmented | 14,596 | 52.31 ± 0.23 | 35.44 | 51.48 | 1874 | 5/5 | 1058 / 1042 | 0.95 | 0.8879 / 0.8661 |
| GRU, partial-trained, full-history tracks (K=10) | 13,892 | 52.12 ± 0.40 | 35.20 | 51.29 | 1860 | 5/5 | 869 / 872 | 1.15 | 0.8872 / 0.8660 |
| MLP, partial-trained, full-history tracks (K=10) | 14,596 | 52.49 ± 0.21 | 35.69 | 51.56 | 1869 | 5/5 | 1048 / 1032 | 0.95 | 0.8875 / 0.8659 |
| GRU, partial-history (K=3) | 13,892 | 52.13 ± 0.45 | 35.12 | 50.66 | 1902 | 5/5 | not measured | – | 0.8872 / 0.8660 |
| MLP, partial-history (K=3) | 14,596 | 52.62 ± 0.33 | 35.82 | 51.07 | 1901 | 5/5 | not measured | – | 0.8875 / 0.8659 |

The table shows means over 5 seeds; ± is the sample standard deviation.
- **FPS** is tracker-only, without detection: the mean of 3 runs on an M2 Pro CPU, from `bench.json` (8 threads) and `bench_1thread.json`. Absolute FPS varies with machine state; compare within a run. With detection (about 220 ms per frame) every tracker runs at about 4.4 FPS end to end.
- **Offline IoU** is next-box IoU on the 5 held-out train sequences (34,048 windows), clean and fixed-noisy histories, from `offline.json`.

## Paired by seed (same seed, same settings; pooled HOTA)

| Comparison | Mean ΔHOTA ± sd | Seeds where the MLP is better | Paired t-test p |
|---|---|---|---|
| MLP − GRU, noise-augmented | +0.43 ± 0.55 | 4/5 | 0.16 |
| MLP − GRU, partial-history (K=3) | +0.49 ± 0.44 | 4/5 | 0.07 |
| MLP − GRU, partial-trained, full-history tracks (K=10) | +0.37 ± 0.56 | 4/5 | 0.21 |

## Findings

1. **The two models are equally accurate as predictors.** Offline next-box IoU differs only in the fourth decimal (0.887 clean, 0.866 noisy, against the Kalman filter's 0.812 and 0.798). A recurrent layer gives no measurable accuracy advantage on 10-frame windows.
2. **In tracking, the MLP is as good as the GRU or slightly better.**
   - Every MLP configuration has a higher mean HOTA than its GRU counterpart (+0.37 to +0.49), better in 4 of 5 paired seeds each time.
   - Each paired difference alone is not significant.
   - The MLP's results also vary less between seeds (sd 0.21–0.33 vs 0.40–0.50).
3. **The MLP beats OC-SORT reliably.** All 15 MLP runs beat OC-SORT on HOTA, and the seed-level t-tests give p ≤ 0.002 for all three MLP configurations.
4. **The best configuration found** is the partial-trained MLP on full-history tracks: HOTA 52.49 ± 0.21, IDF1 51.56 ± 0.27, IDSW 1869.
5. **Speed: the predictor is not slow.**
   - Tracker-only overhead over OC-SORT is about 0.47 ms per frame for the GRU and about 0.26 ms for the MLP, so the MLP tracker is about 20% faster.
   - Both are negligible next to detection (about 220 ms per frame).
6. **The eligibility trade-off holds for both models.** Using the model on young tracks (K=3) raises HOTA slightly but brings ID switches back to OC-SORT's level (about 1900). Full-history-only (K=10) keeps the ID-switch reduction.

**Caveats:**
- These numbers are on the validation set only.
- Detection-level numerical noise alone moves OC-SORT by about ±0.2 HOTA (see `../gap_51_vs_52/report.md`), which is comparable to the MLP-vs-GRU differences.
- The MLP's small edge over the GRU should be read as "at least as good", not "proven better".
