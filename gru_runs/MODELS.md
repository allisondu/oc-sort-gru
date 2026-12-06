# Trained GRU checkpoints

GRU motion models for OC-SORT. They were trained on DanceTrack train ground truth with split v2: 35 training sequences and 5 holdout sequences. All three share the same architecture: 1-layer GRU, hidden size 64, 10-frame history. Each was trained with seed 0 on one A40.

| Model | Checkpoint | Trained at commit | SHA-256 (best.pt) | DanceTrack val HOTA |
|---|---|---|---|---|
| Standard GRU (clean histories) | `standard_v1/seed0_a40/best.pt` | `5fae5e6` | `9f062a5d4cbd672260dec15d24dd04c6c83b45945063ac2a0d500dc4687af43c` | 51.69 |
| Noise-augmented GRU (`jitter_v1`, std 0.025) | `noise_augmented/standard_v1_seed0_a40/best.pt` | `82bedda` | `af0ae943fc47f97e32f0d702b48e5518cc098dff27afcf2f3a3b5d75b99bb628` | **52.49** |
| Gap-aware GRU (noise + gaps 0–3) | `gap_aware/noise_v1_seed0_a40/best.pt` | `eeb52cf` | `522e96232863b4fdb72ccf6cf847ca9c35930d3bed76e93fce6644c77009037e` | 51.96 |

The OC-SORT baseline with the same detections scores HOTA 51.54.

- **Which epoch is saved:** `best.pt` holds the epoch-28 weights, the lowest holdout loss over 30 epochs.
- **Training details:** each `summary.json` records the full configuration, the normalization statistics and the loss for every epoch.
- **Checkpoint contents:** each checkpoint also stores its own inference policy (history length and which gaps it supports), so the tracker applies the correct policy automatically.

## Use

To track with cached detections:

```
python tools/run_ocsort_dance_local.py -f exps/example/mot/yolox_dancetrack_val.py \
    -c pretrained/ocsort_dance_model.pth.tar --fuse --track_only \
    --expn eval_gru_noise_v1 --tracker ocsort_gru \
    --gru_ckpt gru_runs/noise_augmented/standard_v1_seed0_a40/best.pt
```

To check a download, run `shasum -a 256 <checkpoint>` and compare the output with the table above.

## Seed replication checkpoints (5 seeds per model)

These are the same training settings as above, with seeds 0–4. They were trained on the Mac (CPU) or on Great Lakes (A40); both machines reproduce each other exactly (seed 0 matches the checkpoints above). Each folder holds `best.pt`, `summary.json` and `train.log`.

| Model | Folder | Val HOTA (mean ± sd, 5 seeds) |
|---|---|---|
| Standard GRU | `seeds_mac/standard/seed{0-4}/` | 51.66 ± 0.11 |
| Noise-augmented GRU | `seeds_mac/noise/seed{0-4}/` | 51.89 ± 0.50 |
| Partial-history GRU (≥3 obs, `jitter_v1`) | `seeds_mac/partial/seed{0-4}/` | 52.13 ± 0.45 |
| Same partial checkpoints, run with `--gru_min_obs 10` | (same files) | **52.12 ± 0.40**, IDF1 51.29, IDSW 1860 |

The full statistics are in `gru_runs/evaluations/seed_replication/report.md` and `gru_runs/evaluations/eligibility_sweep/summary.json`. Partial-history models were trained with:

```
python -m gru_motion.train --split_config configs/gru/dancetrack_split_v2.json --training_mode partial \
    --min_valid_obs 3 --box_noise jitter_v1 --history_len 10 --hidden_size 64 --num_layers 1 --epochs 30 \
    --batch_size 512 --lr 1e-3 --smooth_l1_beta 1.0 --seed <seed> --out_dir <dir>
```
