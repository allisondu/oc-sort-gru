# Seed replication: DanceTrack val tracking

Each GRU variant trained with 5 seeds (identical settings otherwise), tracked on all 25 DanceTrack val sequences with the same cached YOLOX detections and OC-SORT settings, scored with the same TrackEval script. Seed-0 models reproduce the original Great Lakes checkpoints' tracking results exactly.

| method | seeds | HOTA mean ± sd | min–max | seeds > OC-SORT | AssA | IDF1 | IDSW | t-test vs OC-SORT (p) |
|---|---|---|---|---|---|---|---|---|
| OC-SORT | – | 51.54 | – | – | 34.46 | 50.85 | 1902 | – |
| Noise-augmented GRU | 5 | 51.89 ± 0.50 | 51.13–52.49 | 4/5 | 34.91 ± 0.67 | 50.91 ± 0.63 | 1862 ± 5 | 0.196 |
| Partial-history GRU (noise) | 5 | 52.13 ± 0.45 | 51.72–52.86 | 5/5 | 35.12 ± 0.60 | 50.66 ± 0.46 | 1902 ± 16 | 0.042 |
| Partial-trained GRU, full-history tracks only (K=10) | 5 | 52.12 ± 0.40 | 51.81–52.78 | 5/5 | 35.20 ± 0.54 | 51.29 ± 0.41 | 1860 ± 10 | 0.031 |
| Standard GRU | 5 | 51.66 ± 0.11 | 51.56–51.84 | 5/5 | 34.58 ± 0.19 | 50.79 ± 0.12 | 1864 ± 10 | 0.074 |

**Per sequence, seed-averaged** (HOTA averaged over seeds for each sequence, minus OC-SORT):

| method | mean ΔHOTA | sequences better / worse | sign-flip p |
|---|---|---|---|
| Noise-augmented GRU | +0.13 | 11 / 14 | 0.849 |
| Partial-history GRU (noise) | +0.35 | 12 / 13 | 0.682 |
| Partial-trained GRU, full-history tracks only (K=10) | +0.45 | 15 / 10 | 0.533 |
| Standard GRU | -0.50 | 14 / 11 | 0.554 |

**Paired by seed** (same seed, pooled HOTA difference):

| comparison | mean ΔHOTA ± sd | seeds positive | paired t-test p |
|---|---|---|---|
| noise − standard | +0.23 ± 0.57 | 4/5 | 0.425 |
| partial − noise | +0.24 ± 0.54 | 4/5 | 0.373 |
| partial − standard | +0.47 ± 0.52 | 4/5 | 0.117 |
| partial_k10 − noise | +0.24 ± 0.62 | 2/5 | 0.446 |
| partial_k10 − partial | -0.00 ± 0.34 | 2/5 | 0.977 |

Per-seed values: `seeds.csv`; everything: `summary.json`.
