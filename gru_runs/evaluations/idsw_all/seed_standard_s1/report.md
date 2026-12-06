# ID switches: ocsort vs seed_standard_s1

CLEAR ID switches (TrackEval rule) on 25 sequences. Events on the same GT id within 10 frames are paired; `fixed` = only in ocsort, `introduced` = only in seed_standard_s1.

| | ocsort | seed_standard_s1 |
|---|---|---|
| ID switches | 1902 | 1862 |
| TrackEval check | n/a | matches |
| after >= 1 unmatched frame | 0.8686 | 0.862 |
| median frames unmatched | 3.0 | 3.0 |
| cause: swap | 118 | 122 |
| cause: stolen | 475 | 473 |
| cause: rebirth | 374 | 349 |
| cause: takeover | 935 | 918 |
| fixed by seed_standard_s1 / introduced by seed_standard_s1 / in both | 377 | 337 / 1525 |

## Rate by motion before the loss (per 1000 GT boxes; tertile cut points [0.0125, 0.023])

| motion | GT boxes | ocsort | seed_standard_s1 |
|---|---|---|---|
| near_linear | 70731 | 4.581 (324) | 4.708 (333) |
| mid | 70731 | 8.299 (587) | 7.974 (564) |
| high_accel | 70732 | 11.254 (796) | 10.985 (777) |
| short_history | 12954 | 15.053 (195) | 14.513 (188) |

## Per sequence

| sequence | ocsort | seed_standard_s1 | fixed | introduced | both |
|---|---|---|---|---|---|
| dancetrack0004 | 38 | 25 | 13 | 0 | 25 |
| dancetrack0005 | 13 | 12 | 4 | 3 | 9 |
| dancetrack0007 | 28 | 24 | 9 | 5 | 19 |
| dancetrack0010 | 17 | 16 | 1 | 0 | 16 |
| dancetrack0014 | 114 | 115 | 21 | 22 | 93 |
| dancetrack0018 | 5 | 3 | 2 | 0 | 3 |
| dancetrack0019 | 134 | 146 | 32 | 44 | 102 |
| dancetrack0025 | 75 | 73 | 17 | 15 | 58 |
| dancetrack0026 | 102 | 88 | 28 | 14 | 74 |
| dancetrack0030 | 13 | 13 | 2 | 2 | 11 |
| dancetrack0034 | 109 | 104 | 30 | 25 | 79 |
| dancetrack0035 | 82 | 78 | 13 | 9 | 69 |
| dancetrack0041 | 253 | 255 | 48 | 50 | 205 |
| dancetrack0043 | 27 | 30 | 3 | 6 | 24 |
| dancetrack0047 | 115 | 113 | 16 | 14 | 99 |
| dancetrack0058 | 33 | 23 | 14 | 4 | 19 |
| dancetrack0063 | 186 | 189 | 35 | 38 | 151 |
| dancetrack0065 | 17 | 16 | 3 | 2 | 14 |
| dancetrack0073 | 45 | 46 | 4 | 5 | 41 |
| dancetrack0077 | 33 | 32 | 2 | 1 | 31 |
| dancetrack0079 | 55 | 50 | 13 | 8 | 42 |
| dancetrack0081 | 143 | 148 | 17 | 22 | 126 |
| dancetrack0090 | 99 | 94 | 22 | 17 | 77 |
| dancetrack0094 | 149 | 153 | 25 | 29 | 124 |
| dancetrack0097 | 17 | 16 | 3 | 2 | 14 |
