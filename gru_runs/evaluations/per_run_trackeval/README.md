# Per-run TrackEval results (DanceTrack val, 25 sequences)

Each folder is one tracker run.
- `pedestrian_summary.txt` has the pooled metrics over all 25 sequences: HOTA, DetA, AssA, MOTA, IDF1, IDSW, Frag and so on.
- `pedestrian_detailed.csv` has the same metrics per sequence, plus a `COMBINED` row.

All runs use the same cached YOLOX detections (`pretrained/ocsort_dance_model.pth.tar`), OC-SORT default settings (`utils/args.py`) and the official DanceTrack TrackEval through `baseline_results/scripts/run_trackeval.py`. Folder names match the tracker's `--expn`. The raw tracker outputs (per-frame boxes and track IDs) for the same runs are attached to the GitHub release `tracker-outputs-2026-12-06`.

| Run | What it is | Checkpoint | GRU eligibility |
|---|---|---|---|
| `eval_baseline_ocsort` | OC-SORT baseline (Kalman filter) | – | – |
| `eval_gru_standard_v1` | Standard GRU, original run (identical to `seed_standard_s0`) | `gru_runs/standard_v1/seed0_a40/best.pt` | full 10-frame history |
| `eval_gru_noise_v1` | Noise-augmented GRU, original run (identical to `seed_noise_s0`) | `gru_runs/noise_augmented/standard_v1_seed0_a40/best.pt` | full 10-frame history |
| `eval_gru_gap_v1` | Gap-aware GRU, predicting across 0–3 missed frames | `gru_runs/gap_aware/noise_v1_seed0_a40/best.pt` | full prefix, gap ≤ 3 |
| `eval_gru_gap_v1_gap0only` | Gap-aware weights, gap prediction off | same | full 10-frame history |
| `diag_direct_const_vel` | Control: constant-velocity box in the GRU's place | – | full 10-frame history |
| `diag_direct_last_obs` | Control: repeat the last observed box in the GRU's place | – | full 10-frame history |
| `seed_standard_s{0-4}` | Standard GRU, seeds 0–4 | `gru_runs/seeds_mac/standard/seed{N}/best.pt` | full 10-frame history |
| `seed_noise_s{0-4}` | Noise-augmented GRU, seeds 0–4 | `gru_runs/seeds_mac/noise/seed{N}/best.pt` | full 10-frame history |
| `seed_partial_s{0-4}` | Partial-history GRU, seeds 0–4 | `gru_runs/seeds_mac/partial/seed{N}/best.pt` | ≥ 3 of 10 observed (as trained) |
| `sweep_partial_k{5,7,10}_s{0-4}` | Partial-history checkpoints with a stricter threshold (`--gru_min_obs K`) | same as `seed_partial_s{N}` | ≥ K of 10 observed |

The headline configuration (partial-trained GRU on full-history tracks only) is `sweep_partial_k10_s{0-4}`. The aggregated statistics are in `../seed_replication/report.md`, and the sweep summary is in `../eligibility_sweep/summary.json`.
