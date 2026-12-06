# ID switches: ocsort vs seed_standard_s3

CLEAR ID switches (TrackEval rule) on 25 sequences. Events on the same GT id within 10 frames are paired; `fixed` = only in ocsort, `introduced` = only in seed_standard_s3.

| | ocsort | seed_standard_s3 |
|---|---|---|
| ID switches | 1902 | 1880 |
| TrackEval check | n/a | matches |
| after >= 1 unmatched frame | 0.8686 | 0.8601 |
| median frames unmatched | 3.0 | 3.0 |
| cause: swap | 118 | 124 |
| cause: stolen | 475 | 485 |
| cause: rebirth | 374 | 350 |
| cause: takeover | 935 | 921 |
| fixed by seed_standard_s3 / introduced by seed_standard_s3 / in both | 371 | 349 / 1531 |

## Rate by motion before the loss (per 1000 GT boxes; tertile cut points [0.0125, 0.023])

| motion | GT boxes | ocsort | seed_standard_s3 |
|---|---|---|---|
| near_linear | 70731 | 4.581 (324) | 4.708 (333) |
| mid | 70731 | 8.299 (587) | 8.172 (578) |
| high_accel | 70732 | 11.254 (796) | 10.985 (777) |
| short_history | 12954 | 15.053 (195) | 14.822 (192) |

## Per sequence

| sequence | ocsort | seed_standard_s3 | fixed | introduced | both |
|---|---|---|---|---|---|
| dancetrack0004 | 38 | 28 | 13 | 3 | 25 |
| dancetrack0005 | 13 | 12 | 4 | 3 | 9 |
| dancetrack0007 | 28 | 25 | 8 | 5 | 20 |
| dancetrack0010 | 17 | 16 | 1 | 0 | 16 |
| dancetrack0014 | 114 | 116 | 21 | 23 | 93 |
| dancetrack0018 | 5 | 3 | 2 | 0 | 3 |
| dancetrack0019 | 134 | 141 | 36 | 43 | 98 |
| dancetrack0025 | 75 | 72 | 18 | 15 | 57 |
| dancetrack0026 | 102 | 91 | 24 | 13 | 78 |
| dancetrack0030 | 13 | 13 | 2 | 2 | 11 |
| dancetrack0034 | 109 | 109 | 23 | 23 | 86 |
| dancetrack0035 | 82 | 77 | 15 | 10 | 67 |
| dancetrack0041 | 253 | 260 | 49 | 56 | 204 |
| dancetrack0043 | 27 | 30 | 3 | 6 | 24 |
| dancetrack0047 | 115 | 112 | 15 | 12 | 100 |
| dancetrack0058 | 33 | 26 | 13 | 6 | 20 |
| dancetrack0063 | 186 | 194 | 35 | 43 | 151 |
| dancetrack0065 | 17 | 16 | 3 | 2 | 14 |
| dancetrack0073 | 45 | 46 | 4 | 5 | 41 |
| dancetrack0077 | 33 | 31 | 2 | 0 | 31 |
| dancetrack0079 | 55 | 50 | 13 | 8 | 42 |
| dancetrack0081 | 143 | 149 | 17 | 23 | 126 |
| dancetrack0090 | 99 | 96 | 22 | 19 | 77 |
| dancetrack0094 | 149 | 151 | 24 | 26 | 125 |
| dancetrack0097 | 17 | 16 | 4 | 3 | 13 |
