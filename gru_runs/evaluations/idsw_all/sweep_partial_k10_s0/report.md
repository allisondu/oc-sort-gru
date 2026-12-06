# ID switches: ocsort vs sweep_partial_k10_s0

CLEAR ID switches (TrackEval rule) on 25 sequences. Events on the same GT id within 10 frames are paired; `fixed` = only in ocsort, `introduced` = only in sweep_partial_k10_s0.

| | ocsort | sweep_partial_k10_s0 |
|---|---|---|
| ID switches | 1902 | 1858 |
| TrackEval check | n/a | matches |
| after >= 1 unmatched frame | 0.8686 | 0.8649 |
| median frames unmatched | 3.0 | 3.0 |
| cause: swap | 118 | 128 |
| cause: stolen | 475 | 463 |
| cause: rebirth | 374 | 372 |
| cause: takeover | 935 | 895 |
| fixed by sweep_partial_k10_s0 / introduced by sweep_partial_k10_s0 / in both | 317 | 273 / 1585 |

## Rate by motion before the loss (per 1000 GT boxes; tertile cut points [0.0125, 0.023])

| motion | GT boxes | ocsort | sweep_partial_k10_s0 |
|---|---|---|---|
| near_linear | 70731 | 4.581 (324) | 4.708 (333) |
| mid | 70731 | 8.299 (587) | 7.931 (561) |
| high_accel | 70732 | 11.254 (796) | 10.9 (771) |
| short_history | 12954 | 15.053 (195) | 14.899 (193) |

## Per sequence

| sequence | ocsort | sweep_partial_k10_s0 | fixed | introduced | both |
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
