# ID switches: ocsort vs sweep_partial_k10_s3

CLEAR ID switches (TrackEval rule) on 25 sequences. Events on the same GT id within 10 frames are paired; `fixed` = only in ocsort, `introduced` = only in sweep_partial_k10_s3.

| | ocsort | sweep_partial_k10_s3 |
|---|---|---|
| ID switches | 1902 | 1875 |
| TrackEval check | n/a | matches |
| after >= 1 unmatched frame | 0.8686 | 0.8688 |
| median frames unmatched | 3.0 | 3.0 |
| cause: swap | 118 | 116 |
| cause: stolen | 475 | 469 |
| cause: rebirth | 374 | 371 |
| cause: takeover | 935 | 919 |
| fixed by sweep_partial_k10_s3 / introduced by sweep_partial_k10_s3 / in both | 320 | 293 / 1582 |

## Rate by motion before the loss (per 1000 GT boxes; tertile cut points [0.0125, 0.023])

| motion | GT boxes | ocsort | sweep_partial_k10_s3 |
|---|---|---|---|
| near_linear | 70731 | 4.581 (324) | 4.68 (331) |
| mid | 70731 | 8.299 (587) | 8.172 (578) |
| high_accel | 70732 | 11.254 (796) | 10.943 (774) |
| short_history | 12954 | 15.053 (195) | 14.822 (192) |

## Per sequence

| sequence | ocsort | sweep_partial_k10_s3 | fixed | introduced | both |
|---|---|---|---|---|---|
| dancetrack0004 | 38 | 25 | 14 | 1 | 24 |
| dancetrack0005 | 13 | 11 | 4 | 2 | 9 |
| dancetrack0007 | 28 | 25 | 8 | 5 | 20 |
| dancetrack0010 | 17 | 14 | 3 | 0 | 14 |
| dancetrack0014 | 114 | 108 | 18 | 12 | 96 |
| dancetrack0018 | 5 | 4 | 1 | 0 | 4 |
| dancetrack0019 | 134 | 138 | 29 | 33 | 105 |
| dancetrack0025 | 75 | 79 | 11 | 15 | 64 |
| dancetrack0026 | 102 | 89 | 26 | 13 | 76 |
| dancetrack0030 | 13 | 11 | 4 | 2 | 9 |
| dancetrack0034 | 109 | 104 | 22 | 17 | 87 |
| dancetrack0035 | 82 | 74 | 14 | 6 | 68 |
| dancetrack0041 | 253 | 273 | 42 | 62 | 211 |
| dancetrack0043 | 27 | 31 | 0 | 4 | 27 |
| dancetrack0047 | 115 | 110 | 14 | 9 | 101 |
| dancetrack0058 | 33 | 25 | 13 | 5 | 20 |
| dancetrack0063 | 186 | 194 | 29 | 37 | 157 |
| dancetrack0065 | 17 | 17 | 4 | 4 | 13 |
| dancetrack0073 | 45 | 47 | 2 | 4 | 43 |
| dancetrack0077 | 33 | 31 | 2 | 0 | 31 |
| dancetrack0079 | 55 | 55 | 8 | 8 | 47 |
| dancetrack0081 | 143 | 148 | 14 | 19 | 129 |
| dancetrack0090 | 99 | 90 | 17 | 8 | 82 |
| dancetrack0094 | 149 | 156 | 19 | 26 | 130 |
| dancetrack0097 | 17 | 16 | 2 | 1 | 15 |
