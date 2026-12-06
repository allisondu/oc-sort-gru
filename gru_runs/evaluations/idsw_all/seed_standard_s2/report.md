# ID switches: ocsort vs seed_standard_s2

CLEAR ID switches (TrackEval rule) on 25 sequences. Events on the same GT id within 10 frames are paired; `fixed` = only in ocsort, `introduced` = only in seed_standard_s2.

| | ocsort | seed_standard_s2 |
|---|---|---|
| ID switches | 1902 | 1857 |
| TrackEval check | n/a | matches |
| after >= 1 unmatched frame | 0.8686 | 0.8621 |
| median frames unmatched | 3.0 | 3.0 |
| cause: swap | 118 | 122 |
| cause: stolen | 475 | 474 |
| cause: rebirth | 374 | 353 |
| cause: takeover | 935 | 908 |
| fixed by seed_standard_s2 / introduced by seed_standard_s2 / in both | 378 | 333 / 1524 |

## Rate by motion before the loss (per 1000 GT boxes; tertile cut points [0.0125, 0.023])

| motion | GT boxes | ocsort | seed_standard_s2 |
|---|---|---|---|
| near_linear | 70731 | 4.581 (324) | 4.75 (336) |
| mid | 70731 | 8.299 (587) | 8.101 (573) |
| high_accel | 70732 | 11.254 (796) | 10.731 (759) |
| short_history | 12954 | 15.053 (195) | 14.59 (189) |

## Per sequence

| sequence | ocsort | seed_standard_s2 | fixed | introduced | both |
|---|---|---|---|---|---|
| dancetrack0004 | 38 | 28 | 13 | 3 | 25 |
| dancetrack0005 | 13 | 12 | 4 | 3 | 9 |
| dancetrack0007 | 28 | 25 | 8 | 5 | 20 |
| dancetrack0010 | 17 | 18 | 1 | 2 | 16 |
| dancetrack0014 | 114 | 113 | 22 | 21 | 92 |
| dancetrack0018 | 5 | 3 | 2 | 0 | 3 |
| dancetrack0019 | 134 | 139 | 34 | 39 | 100 |
| dancetrack0025 | 75 | 69 | 18 | 12 | 57 |
| dancetrack0026 | 102 | 88 | 28 | 14 | 74 |
| dancetrack0030 | 13 | 13 | 2 | 2 | 11 |
| dancetrack0034 | 109 | 106 | 28 | 25 | 81 |
| dancetrack0035 | 82 | 79 | 11 | 8 | 71 |
| dancetrack0041 | 253 | 252 | 49 | 48 | 204 |
| dancetrack0043 | 27 | 29 | 3 | 5 | 24 |
| dancetrack0047 | 115 | 112 | 17 | 14 | 98 |
| dancetrack0058 | 33 | 25 | 13 | 5 | 20 |
| dancetrack0063 | 186 | 194 | 31 | 39 | 155 |
| dancetrack0065 | 17 | 14 | 5 | 2 | 12 |
| dancetrack0073 | 45 | 48 | 2 | 5 | 43 |
| dancetrack0077 | 33 | 32 | 2 | 1 | 31 |
| dancetrack0079 | 55 | 48 | 14 | 7 | 41 |
| dancetrack0081 | 143 | 149 | 19 | 25 | 124 |
| dancetrack0090 | 99 | 94 | 23 | 18 | 76 |
| dancetrack0094 | 149 | 151 | 25 | 27 | 124 |
| dancetrack0097 | 17 | 16 | 4 | 3 | 13 |
