# DanceTrack: where this project sits

**Important:** published numbers are on the DanceTrack **test** set (evaluated by the benchmark server), with each paper's own detector and settings. Our numbers are on the **val** set, using OC-SORT's released YOLOX detections. The two columns are not directly comparable. On val, the OC-SORT authors report HOTA 52.1, and our local reproduction gives 51.54.

| Tracker | Motion model | HOTA (test) | Source |
|---|---|---|---|
| DeepSORT | Kalman + appearance | 45.6 | OC-SORT paper |
| ByteTrack | Kalman | 47.3 | OC-SORT paper |
| SORT | Kalman | 47.9 | PD-SORT paper |
| OC-SORT | Kalman + observation-centric fixes | 54.6 (55.1 with interpolation) | OC-SORT paper |
| MambaTrack+ / MambaMOT | Learned (state-space model) | 56.1 | MambaMOT paper |
| ByteTrack + TrackSSM | Learned (state-space model) | 57.7 | TrackSSM paper |
| Deep OC-SORT | Kalman + appearance | 61.3 | Deep OC-SORT paper |
| DiffMOT | Learned (diffusion) | 62.3 | DiffMOT paper |

| This project (DanceTrack **val**, 5 training seeds) | HOTA (val) |
|---|---|
| OC-SORT (reproduction, Kalman) | 51.54 |
| + standard GRU | 51.66 ± 0.11 |
| + noise-augmented GRU | 51.89 ± 0.50 |
| + partial-history GRU | **52.13 ± 0.45** |

## Takeaways for the poster

- **The idea is not new.** Learned motion models (state-space models, diffusion) are an active direction on DanceTrack, because dancers' non-linear motion is where the Kalman filter's constant-velocity assumption breaks.
- **What this project adds is a controlled measurement.** It holds detections and association fixed and swaps only the box predictor. It also replicates across training seeds and analyses why prediction gains are small. Published systems change several components at once.

## Sources

- OC-SORT, Cao et al. 2023: https://arxiv.org/abs/2203.14360
- PD-SORT: https://arxiv.org/abs/2501.11288
- Deep OC-SORT, Maggiolino et al. 2023: https://arxiv.org/abs/2302.11813
- DiffMOT, Lv et al., CVPR 2024: https://arxiv.org/abs/2403.02075 (official repo: https://github.com/Kroery/DiffMOT)
- MambaMOT / MambaTrack+: https://arxiv.org/abs/2403.10826
- TrackSSM: https://arxiv.org/abs/2409.00487

These numbers come from the papers' own tables; different papers sometimes report slightly different values for the same baseline. Check each against the original paper before printing.
