# ID switches: ocsort vs sweep_partial_k10_s1

CLEAR ID switches (TrackEval rule) on 25 sequences. Events on the same GT id within 10 frames are paired; `fixed` = only in ocsort, `introduced` = only in sweep_partial_k10_s1.

| | ocsort | sweep_partial_k10_s1 |
|---|---|---|
| ID switches | 1902 | 1863 |
| TrackEval check | n/a | matches |
| after >= 1 unmatched frame | 0.8686 | 0.8658 |
| median frames unmatched | 3.0 | 3.0 |
| cause: swap | 118 | 124 |
| cause: stolen | 475 | 469 |
| cause: rebirth | 374 | 365 |
| cause: takeover | 935 | 905 |
| fixed by sweep_partial_k10_s1 / introduced by sweep_partial_k10_s1 / in both | 313 | 274 / 1589 |

## Rate by motion before the loss (per 1000 GT boxes; tertile cut points [0.0125, 0.023])

| motion | GT boxes | ocsort | sweep_partial_k10_s1 |
|---|---|---|---|
| near_linear | 70731 | 4.581 (324) | 4.595 (325) |
| mid | 70731 | 8.299 (587) | 8.158 (577) |
| high_accel | 70732 | 11.254 (796) | 10.815 (765) |
| short_history | 12954 | 15.053 (195) | 15.13 (196) |

## Per sequence

| sequence | ocsort | sweep_partial_k10_s1 | fixed | introduced | both |
|---|---|---|---|---|---|
| dancetrack0004 | 38 | 25 | 14 | 1 | 24 |
| dancetrack0005 | 13 | 11 | 4 | 2 | 9 |
| dancetrack0007 | 28 | 27 | 6 | 5 | 22 |
| dancetrack0010 | 17 | 14 | 3 | 0 | 14 |
| dancetrack0014 | 114 | 112 | 16 | 14 | 98 |
| dancetrack0018 | 5 | 3 | 2 | 0 | 3 |
| dancetrack0019 | 134 | 137 | 28 | 31 | 106 |
| dancetrack0025 | 75 | 77 | 11 | 13 | 64 |
| dancetrack0026 | 102 | 88 | 24 | 10 | 78 |
| dancetrack0030 | 13 | 13 | 2 | 2 | 11 |
| dancetrack0034 | 109 | 108 | 21 | 20 | 88 |
| dancetrack0035 | 82 | 79 | 11 | 8 | 71 |
| dancetrack0041 | 253 | 265 | 41 | 53 | 212 |
| dancetrack0043 | 27 | 31 | 0 | 4 | 27 |
| dancetrack0047 | 115 | 114 | 14 | 13 | 101 |
| dancetrack0058 | 33 | 23 | 13 | 3 | 20 |
| dancetrack0063 | 186 | 186 | 33 | 33 | 153 |
| dancetrack0065 | 17 | 17 | 4 | 4 | 13 |
| dancetrack0073 | 45 | 45 | 2 | 2 | 43 |
| dancetrack0077 | 33 | 31 | 2 | 0 | 31 |
| dancetrack0079 | 55 | 55 | 8 | 8 | 47 |
| dancetrack0081 | 143 | 148 | 14 | 19 | 129 |
| dancetrack0090 | 99 | 92 | 17 | 10 | 82 |
| dancetrack0094 | 149 | 146 | 22 | 19 | 127 |
| dancetrack0097 | 17 | 16 | 1 | 0 | 16 |
