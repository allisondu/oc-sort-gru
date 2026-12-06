# ID switches: ocsort vs seed_standard_s0

CLEAR ID switches (TrackEval rule) on 25 sequences. Events on the same GT id within 10 frames are paired; `fixed` = only in ocsort, `introduced` = only in seed_standard_s0.

| | ocsort | seed_standard_s0 |
|---|---|---|
| ID switches | 1902 | 1868 |
| TrackEval check | n/a | matches |
| after >= 1 unmatched frame | 0.8686 | 0.8651 |
| median frames unmatched | 3.0 | 3.0 |
| cause: swap | 118 | 114 |
| cause: stolen | 475 | 479 |
| cause: rebirth | 374 | 356 |
| cause: takeover | 935 | 919 |
| fixed by seed_standard_s0 / introduced by seed_standard_s0 / in both | 378 | 344 / 1524 |

## Rate by motion before the loss (per 1000 GT boxes; tertile cut points [0.0125, 0.023])

| motion | GT boxes | ocsort | seed_standard_s0 |
|---|---|---|---|
| near_linear | 70731 | 4.581 (324) | 4.779 (338) |
| mid | 70731 | 8.299 (587) | 8.03 (568) |
| high_accel | 70732 | 11.254 (796) | 10.943 (774) |
| short_history | 12954 | 15.053 (195) | 14.513 (188) |

## Per sequence

| sequence | ocsort | seed_standard_s0 | fixed | introduced | both |
|---|---|---|---|---|---|
| dancetrack0004 | 38 | 25 | 13 | 0 | 25 |
| dancetrack0005 | 13 | 13 | 4 | 4 | 9 |
| dancetrack0007 | 28 | 25 | 8 | 5 | 20 |
| dancetrack0010 | 17 | 16 | 3 | 2 | 14 |
| dancetrack0014 | 114 | 116 | 20 | 22 | 94 |
| dancetrack0018 | 5 | 3 | 2 | 0 | 3 |
| dancetrack0019 | 134 | 142 | 37 | 45 | 97 |
| dancetrack0025 | 75 | 70 | 18 | 13 | 57 |
| dancetrack0026 | 102 | 94 | 25 | 17 | 77 |
| dancetrack0030 | 13 | 13 | 2 | 2 | 11 |
| dancetrack0034 | 109 | 101 | 25 | 17 | 84 |
| dancetrack0035 | 82 | 79 | 12 | 9 | 70 |
| dancetrack0041 | 253 | 264 | 47 | 58 | 206 |
| dancetrack0043 | 27 | 30 | 3 | 6 | 24 |
| dancetrack0047 | 115 | 114 | 16 | 15 | 99 |
| dancetrack0058 | 33 | 23 | 15 | 5 | 18 |
| dancetrack0063 | 186 | 192 | 32 | 38 | 154 |
| dancetrack0065 | 17 | 14 | 5 | 2 | 12 |
| dancetrack0073 | 45 | 46 | 4 | 5 | 41 |
| dancetrack0077 | 33 | 32 | 2 | 1 | 31 |
| dancetrack0079 | 55 | 46 | 16 | 7 | 39 |
| dancetrack0081 | 143 | 150 | 18 | 25 | 125 |
| dancetrack0090 | 99 | 92 | 24 | 17 | 75 |
| dancetrack0094 | 149 | 152 | 23 | 26 | 126 |
| dancetrack0097 | 17 | 16 | 4 | 3 | 13 |
