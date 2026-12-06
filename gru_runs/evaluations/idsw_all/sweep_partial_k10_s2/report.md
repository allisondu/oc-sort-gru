# ID switches: ocsort vs sweep_partial_k10_s2

CLEAR ID switches (TrackEval rule) on 25 sequences. Events on the same GT id within 10 frames are paired; `fixed` = only in ocsort, `introduced` = only in sweep_partial_k10_s2.

| | ocsort | sweep_partial_k10_s2 |
|---|---|---|
| ID switches | 1902 | 1851 |
| TrackEval check | n/a | matches |
| after >= 1 unmatched frame | 0.8686 | 0.8655 |
| median frames unmatched | 3.0 | 3.0 |
| cause: swap | 118 | 116 |
| cause: stolen | 475 | 458 |
| cause: rebirth | 374 | 362 |
| cause: takeover | 935 | 915 |
| fixed by sweep_partial_k10_s2 / introduced by sweep_partial_k10_s2 / in both | 324 | 273 / 1578 |

## Rate by motion before the loss (per 1000 GT boxes; tertile cut points [0.0125, 0.023])

| motion | GT boxes | ocsort | sweep_partial_k10_s2 |
|---|---|---|---|
| near_linear | 70731 | 4.581 (324) | 4.623 (327) |
| mid | 70731 | 8.299 (587) | 7.931 (561) |
| high_accel | 70732 | 11.254 (796) | 10.844 (767) |
| short_history | 12954 | 15.053 (195) | 15.13 (196) |

## Per sequence

| sequence | ocsort | sweep_partial_k10_s2 | fixed | introduced | both |
|---|---|---|---|---|---|
| dancetrack0004 | 38 | 24 | 14 | 0 | 24 |
| dancetrack0005 | 13 | 11 | 4 | 2 | 9 |
| dancetrack0007 | 28 | 24 | 9 | 5 | 19 |
| dancetrack0010 | 17 | 14 | 3 | 0 | 14 |
| dancetrack0014 | 114 | 110 | 17 | 13 | 97 |
| dancetrack0018 | 5 | 4 | 1 | 0 | 4 |
| dancetrack0019 | 134 | 137 | 27 | 30 | 107 |
| dancetrack0025 | 75 | 77 | 13 | 15 | 62 |
| dancetrack0026 | 102 | 92 | 22 | 12 | 80 |
| dancetrack0030 | 13 | 12 | 2 | 1 | 11 |
| dancetrack0034 | 109 | 102 | 24 | 17 | 85 |
| dancetrack0035 | 82 | 81 | 10 | 9 | 72 |
| dancetrack0041 | 253 | 261 | 46 | 54 | 207 |
| dancetrack0043 | 27 | 31 | 0 | 4 | 27 |
| dancetrack0047 | 115 | 113 | 12 | 10 | 103 |
| dancetrack0058 | 33 | 23 | 13 | 3 | 20 |
| dancetrack0063 | 186 | 188 | 33 | 35 | 153 |
| dancetrack0065 | 17 | 16 | 5 | 4 | 12 |
| dancetrack0073 | 45 | 44 | 2 | 1 | 43 |
| dancetrack0077 | 33 | 31 | 2 | 0 | 31 |
| dancetrack0079 | 55 | 53 | 10 | 8 | 45 |
| dancetrack0081 | 143 | 147 | 14 | 18 | 129 |
| dancetrack0090 | 99 | 93 | 15 | 9 | 84 |
| dancetrack0094 | 149 | 151 | 21 | 23 | 128 |
| dancetrack0097 | 17 | 12 | 5 | 0 | 12 |
