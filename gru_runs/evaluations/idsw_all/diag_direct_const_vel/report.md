# ID switches: ocsort vs diag_direct_const_vel

CLEAR ID switches (TrackEval rule) on 25 sequences. Events on the same GT id within 10 frames are paired; `fixed` = only in ocsort, `introduced` = only in diag_direct_const_vel.

| | ocsort | diag_direct_const_vel |
|---|---|---|
| ID switches | 1902 | 2126 |
| TrackEval check | n/a | matches |
| after >= 1 unmatched frame | 0.8686 | 0.8617 |
| median frames unmatched | 3.0 | 3.0 |
| cause: swap | 118 | 120 |
| cause: stolen | 475 | 507 |
| cause: rebirth | 374 | 379 |
| cause: takeover | 935 | 1120 |
| fixed by diag_direct_const_vel / introduced by diag_direct_const_vel / in both | 383 | 607 / 1519 |

## Rate by motion before the loss (per 1000 GT boxes; tertile cut points [0.0125, 0.023])

| motion | GT boxes | ocsort | diag_direct_const_vel |
|---|---|---|---|
| near_linear | 70731 | 4.581 (324) | 5.415 (383) |
| mid | 70731 | 8.299 (587) | 9.331 (660) |
| high_accel | 70732 | 11.254 (796) | 12.625 (893) |
| short_history | 12954 | 15.053 (195) | 14.667 (190) |

## Per sequence

| sequence | ocsort | diag_direct_const_vel | fixed | introduced | both |
|---|---|---|---|---|---|
| dancetrack0004 | 38 | 30 | 12 | 4 | 26 |
| dancetrack0005 | 13 | 12 | 4 | 3 | 9 |
| dancetrack0007 | 28 | 32 | 4 | 8 | 24 |
| dancetrack0010 | 17 | 19 | 1 | 3 | 16 |
| dancetrack0014 | 114 | 125 | 21 | 32 | 93 |
| dancetrack0018 | 5 | 6 | 1 | 2 | 4 |
| dancetrack0019 | 134 | 145 | 39 | 50 | 95 |
| dancetrack0025 | 75 | 90 | 14 | 29 | 61 |
| dancetrack0026 | 102 | 88 | 23 | 9 | 79 |
| dancetrack0030 | 13 | 14 | 6 | 7 | 7 |
| dancetrack0034 | 109 | 121 | 22 | 34 | 87 |
| dancetrack0035 | 82 | 89 | 14 | 21 | 68 |
| dancetrack0041 | 253 | 281 | 57 | 85 | 196 |
| dancetrack0043 | 27 | 34 | 7 | 14 | 20 |
| dancetrack0047 | 115 | 126 | 18 | 29 | 97 |
| dancetrack0058 | 33 | 36 | 12 | 15 | 21 |
| dancetrack0063 | 186 | 241 | 29 | 84 | 157 |
| dancetrack0065 | 17 | 27 | 7 | 17 | 10 |
| dancetrack0073 | 45 | 52 | 3 | 10 | 42 |
| dancetrack0077 | 33 | 38 | 3 | 8 | 30 |
| dancetrack0079 | 55 | 54 | 18 | 17 | 37 |
| dancetrack0081 | 143 | 166 | 26 | 49 | 117 |
| dancetrack0090 | 99 | 107 | 17 | 25 | 82 |
| dancetrack0094 | 149 | 176 | 22 | 49 | 127 |
| dancetrack0097 | 17 | 17 | 3 | 3 | 14 |
