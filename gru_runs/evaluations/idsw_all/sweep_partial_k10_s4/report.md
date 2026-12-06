# ID switches: ocsort vs sweep_partial_k10_s4

CLEAR ID switches (TrackEval rule) on 25 sequences. Events on the same GT id within 10 frames are paired; `fixed` = only in ocsort, `introduced` = only in sweep_partial_k10_s4.

| | ocsort | sweep_partial_k10_s4 |
|---|---|---|
| ID switches | 1902 | 1852 |
| TrackEval check | n/a | matches |
| after >= 1 unmatched frame | 0.8686 | 0.8666 |
| median frames unmatched | 3.0 | 4.0 |
| cause: swap | 118 | 122 |
| cause: stolen | 475 | 455 |
| cause: rebirth | 374 | 370 |
| cause: takeover | 935 | 905 |
| fixed by sweep_partial_k10_s4 / introduced by sweep_partial_k10_s4 / in both | 325 | 275 / 1577 |

## Rate by motion before the loss (per 1000 GT boxes; tertile cut points [0.0125, 0.023])

| motion | GT boxes | ocsort | sweep_partial_k10_s4 |
|---|---|---|---|
| near_linear | 70731 | 4.581 (324) | 4.538 (321) |
| mid | 70731 | 8.299 (587) | 7.931 (561) |
| high_accel | 70732 | 11.254 (796) | 10.9 (771) |
| short_history | 12954 | 15.053 (195) | 15.362 (199) |

## Per sequence

| sequence | ocsort | sweep_partial_k10_s4 | fixed | introduced | both |
|---|---|---|---|---|---|
| dancetrack0004 | 38 | 25 | 14 | 1 | 24 |
| dancetrack0005 | 13 | 13 | 4 | 4 | 9 |
| dancetrack0007 | 28 | 23 | 8 | 3 | 20 |
| dancetrack0010 | 17 | 14 | 3 | 0 | 14 |
| dancetrack0014 | 114 | 109 | 18 | 13 | 96 |
| dancetrack0018 | 5 | 4 | 1 | 0 | 4 |
| dancetrack0019 | 134 | 139 | 28 | 33 | 106 |
| dancetrack0025 | 75 | 77 | 11 | 13 | 64 |
| dancetrack0026 | 102 | 92 | 22 | 12 | 80 |
| dancetrack0030 | 13 | 13 | 2 | 2 | 11 |
| dancetrack0034 | 109 | 103 | 24 | 18 | 85 |
| dancetrack0035 | 82 | 79 | 9 | 6 | 73 |
| dancetrack0041 | 253 | 262 | 42 | 51 | 211 |
| dancetrack0043 | 27 | 31 | 0 | 4 | 27 |
| dancetrack0047 | 115 | 109 | 15 | 9 | 100 |
| dancetrack0058 | 33 | 23 | 13 | 3 | 20 |
| dancetrack0063 | 186 | 186 | 34 | 34 | 152 |
| dancetrack0065 | 17 | 16 | 5 | 4 | 12 |
| dancetrack0073 | 45 | 45 | 2 | 2 | 43 |
| dancetrack0077 | 33 | 31 | 2 | 0 | 31 |
| dancetrack0079 | 55 | 53 | 10 | 8 | 45 |
| dancetrack0081 | 143 | 151 | 14 | 22 | 129 |
| dancetrack0090 | 99 | 89 | 19 | 9 | 80 |
| dancetrack0094 | 149 | 153 | 20 | 24 | 129 |
| dancetrack0097 | 17 | 12 | 5 | 0 | 12 |
