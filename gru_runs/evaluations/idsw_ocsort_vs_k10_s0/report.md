# ID switches: ocsort vs gru_k10

CLEAR ID switches (TrackEval rule) on 25 sequences. Events on the same GT id within 10 frames are paired; `fixed` = only in ocsort, `introduced` = only in gru_k10.

| | ocsort | gru_k10 |
|---|---|---|
| ID switches | 1902 | 1858 |
| TrackEval check | matches | matches |
| after >= 1 unmatched frame | 0.8686 | 0.8649 |
| median frames unmatched | 3.0 | 3.0 |
| cause: swap | 118 | 128 |
| cause: stolen | 475 | 463 |
| cause: rebirth | 374 | 372 |
| cause: takeover | 935 | 895 |
| fixed by gru_k10 / introduced by gru_k10 / in both | 317 | 273 / 1585 |

## Rate by motion before the loss (per 1000 GT boxes; tertile cut points [0.0125, 0.023])

| motion | GT boxes | ocsort | gru_k10 |
|---|---|---|---|
| near_linear | 70731 | 4.581 (324) | 4.708 (333) |
| mid | 70731 | 8.299 (587) | 7.931 (561) |
| high_accel | 70732 | 11.254 (796) | 10.9 (771) |
| short_history | 12954 | 15.053 (195) | 14.899 (193) |

## Per sequence

| sequence | ocsort | gru_k10 | fixed | introduced | both |
|---|---|---|---|---|---|
| dancetrack0004 | 38 | 26 | 13 | 1 | 25 |
| dancetrack0005 | 13 | 11 | 4 | 2 | 9 |
| dancetrack0007 | 28 | 24 | 7 | 3 | 21 |
| dancetrack0010 | 17 | 14 | 3 | 0 | 14 |
| dancetrack0014 | 114 | 108 | 18 | 12 | 96 |
| dancetrack0018 | 5 | 4 | 1 | 0 | 4 |
| dancetrack0019 | 134 | 138 | 28 | 32 | 106 |
| dancetrack0025 | 75 | 79 | 11 | 15 | 64 |
| dancetrack0026 | 102 | 88 | 24 | 10 | 78 |
| dancetrack0030 | 13 | 13 | 2 | 2 | 11 |
| dancetrack0034 | 109 | 107 | 24 | 22 | 85 |
| dancetrack0035 | 82 | 77 | 12 | 7 | 70 |
| dancetrack0041 | 253 | 259 | 46 | 52 | 207 |
| dancetrack0043 | 27 | 31 | 0 | 4 | 27 |
| dancetrack0047 | 115 | 113 | 12 | 10 | 103 |
| dancetrack0058 | 33 | 25 | 11 | 3 | 22 |
| dancetrack0063 | 186 | 183 | 31 | 28 | 155 |
| dancetrack0065 | 17 | 17 | 4 | 4 | 13 |
| dancetrack0073 | 45 | 44 | 3 | 2 | 42 |
| dancetrack0077 | 33 | 31 | 2 | 0 | 31 |
| dancetrack0079 | 55 | 55 | 8 | 8 | 47 |
| dancetrack0081 | 143 | 148 | 15 | 20 | 128 |
| dancetrack0090 | 99 | 95 | 15 | 11 | 84 |
| dancetrack0094 | 149 | 152 | 21 | 24 | 128 |
| dancetrack0097 | 17 | 16 | 2 | 1 | 15 |

## Examples

- [fixed](examples/fixed_dancetrack0063_gt5_f962_swap.png): dancetrack0063 GT 5 frame 962, swap (11 frames unmatched, overlap 0.71, mid)
- [fixed](examples/fixed_dancetrack0065_gt2_f438_swap.png): dancetrack0065 GT 2 frame 438, swap (3 frames unmatched, overlap 0.66, high_accel)
- [fixed](examples/fixed_dancetrack0047_gt1_f1032_swap.png): dancetrack0047 GT 1 frame 1032, swap (1 frames unmatched, overlap 0.60, high_accel)
- [fixed](examples/fixed_dancetrack0019_gt0_f2023_swap.png): dancetrack0019 GT 0 frame 2023, swap (1 frames unmatched, overlap 0.59, high_accel)
- [fixed](examples/fixed_dancetrack0034_gt0_f335_swap.png): dancetrack0034 GT 0 frame 335, swap (0 frames unmatched, overlap 0.54, high_accel)
- [fixed](examples/fixed_dancetrack0010_gt2_f518_swap.png): dancetrack0010 GT 2 frame 518, swap (0 frames unmatched, overlap 0.52, mid)
- [introduced](examples/introduced_dancetrack0058_gt3_f639_swap.png): dancetrack0058 GT 3 frame 639, swap (6 frames unmatched, overlap 0.84, high_accel)
- [introduced](examples/introduced_dancetrack0026_gt9_f156_swap.png): dancetrack0026 GT 9 frame 156, swap (5 frames unmatched, overlap 0.83, high_accel)
- [introduced](examples/introduced_dancetrack0019_gt4_f1413_swap.png): dancetrack0019 GT 4 frame 1413, swap (3 frames unmatched, overlap 0.69, near_linear)
- [introduced](examples/introduced_dancetrack0041_gt17_f895_swap.png): dancetrack0041 GT 17 frame 895, swap (7 frames unmatched, overlap 0.69, mid)
- [introduced](examples/introduced_dancetrack0065_gt4_f152_swap.png): dancetrack0065 GT 4 frame 152, swap (3 frames unmatched, overlap 0.67, high_accel)
- [introduced](examples/introduced_dancetrack0035_gt4_f637_swap.png): dancetrack0035 GT 4 frame 637, swap (1 frames unmatched, overlap 0.60, high_accel)
