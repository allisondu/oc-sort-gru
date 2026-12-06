# ID switches: ocsort vs diag_direct_last_obs

CLEAR ID switches (TrackEval rule) on 25 sequences. Events on the same GT id within 10 frames are paired; `fixed` = only in ocsort, `introduced` = only in diag_direct_last_obs.

| | ocsort | diag_direct_last_obs |
|---|---|---|
| ID switches | 1902 | 1912 |
| TrackEval check | n/a | matches |
| after >= 1 unmatched frame | 0.8686 | 0.8645 |
| median frames unmatched | 3.0 | 3.0 |
| cause: swap | 118 | 128 |
| cause: stolen | 475 | 496 |
| cause: rebirth | 374 | 361 |
| cause: takeover | 935 | 927 |
| fixed by diag_direct_last_obs / introduced by diag_direct_last_obs / in both | 310 | 320 / 1592 |

## Rate by motion before the loss (per 1000 GT boxes; tertile cut points [0.0125, 0.023])

| motion | GT boxes | ocsort | diag_direct_last_obs |
|---|---|---|---|
| near_linear | 70731 | 4.581 (324) | 4.651 (329) |
| mid | 70731 | 8.299 (587) | 8.511 (602) |
| high_accel | 70732 | 11.254 (796) | 11.211 (793) |
| short_history | 12954 | 15.053 (195) | 14.513 (188) |

## Per sequence

| sequence | ocsort | diag_direct_last_obs | fixed | introduced | both |
|---|---|---|---|---|---|
| dancetrack0004 | 38 | 26 | 14 | 2 | 24 |
| dancetrack0005 | 13 | 14 | 4 | 5 | 9 |
| dancetrack0007 | 28 | 29 | 6 | 7 | 22 |
| dancetrack0010 | 17 | 18 | 3 | 4 | 14 |
| dancetrack0014 | 114 | 107 | 20 | 13 | 94 |
| dancetrack0018 | 5 | 4 | 1 | 0 | 4 |
| dancetrack0019 | 134 | 141 | 27 | 34 | 107 |
| dancetrack0025 | 75 | 75 | 10 | 10 | 65 |
| dancetrack0026 | 102 | 96 | 21 | 15 | 81 |
| dancetrack0030 | 13 | 10 | 4 | 1 | 9 |
| dancetrack0034 | 109 | 103 | 24 | 18 | 85 |
| dancetrack0035 | 82 | 76 | 11 | 5 | 71 |
| dancetrack0041 | 253 | 272 | 47 | 66 | 206 |
| dancetrack0043 | 27 | 30 | 0 | 3 | 27 |
| dancetrack0047 | 115 | 116 | 14 | 15 | 101 |
| dancetrack0058 | 33 | 29 | 8 | 4 | 25 |
| dancetrack0063 | 186 | 207 | 24 | 45 | 162 |
| dancetrack0065 | 17 | 15 | 2 | 0 | 15 |
| dancetrack0073 | 45 | 45 | 3 | 3 | 42 |
| dancetrack0077 | 33 | 31 | 2 | 0 | 31 |
| dancetrack0079 | 55 | 56 | 8 | 9 | 47 |
| dancetrack0081 | 143 | 147 | 14 | 18 | 129 |
| dancetrack0090 | 99 | 89 | 20 | 10 | 79 |
| dancetrack0094 | 149 | 157 | 21 | 29 | 128 |
| dancetrack0097 | 17 | 19 | 2 | 4 | 15 |
