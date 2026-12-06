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
