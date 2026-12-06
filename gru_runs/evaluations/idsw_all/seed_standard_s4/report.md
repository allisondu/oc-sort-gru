# ID switches: ocsort vs seed_standard_s4

CLEAR ID switches (TrackEval rule) on 25 sequences. Events on the same GT id within 10 frames are paired; `fixed` = only in ocsort, `introduced` = only in seed_standard_s4.

| | ocsort | seed_standard_s4 |
|---|---|---|
| ID switches | 1902 | 1854 |
| TrackEval check | n/a | matches |
| after >= 1 unmatched frame | 0.8686 | 0.8646 |
| median frames unmatched | 3.0 | 4.0 |
| cause: swap | 118 | 120 |
| cause: stolen | 475 | 479 |
| cause: rebirth | 374 | 350 |
| cause: takeover | 935 | 905 |
| fixed by seed_standard_s4 / introduced by seed_standard_s4 / in both | 388 | 340 / 1514 |

## Rate by motion before the loss (per 1000 GT boxes; tertile cut points [0.0125, 0.023])

| motion | GT boxes | ocsort | seed_standard_s4 |
|---|---|---|---|
| near_linear | 70731 | 4.581 (324) | 4.651 (329) |
| mid | 70731 | 8.299 (587) | 8.073 (571) |
| high_accel | 70732 | 11.254 (796) | 10.773 (762) |
| short_history | 12954 | 15.053 (195) | 14.822 (192) |

## Per sequence

| sequence | ocsort | seed_standard_s4 | fixed | introduced | both |
|---|---|---|---|---|---|
| dancetrack0004 | 38 | 26 | 15 | 3 | 23 |
| dancetrack0005 | 13 | 12 | 4 | 3 | 9 |
| dancetrack0007 | 28 | 25 | 8 | 5 | 20 |
| dancetrack0010 | 17 | 14 | 3 | 0 | 14 |
| dancetrack0014 | 114 | 117 | 21 | 24 | 93 |
| dancetrack0018 | 5 | 3 | 2 | 0 | 3 |
| dancetrack0019 | 134 | 139 | 37 | 42 | 97 |
| dancetrack0025 | 75 | 70 | 18 | 13 | 57 |
| dancetrack0026 | 102 | 88 | 29 | 15 | 73 |
| dancetrack0030 | 13 | 13 | 2 | 2 | 11 |
| dancetrack0034 | 109 | 107 | 28 | 26 | 81 |
| dancetrack0035 | 82 | 78 | 13 | 9 | 69 |
| dancetrack0041 | 253 | 251 | 49 | 47 | 204 |
| dancetrack0043 | 27 | 30 | 3 | 6 | 24 |
| dancetrack0047 | 115 | 112 | 15 | 12 | 100 |
| dancetrack0058 | 33 | 25 | 13 | 5 | 20 |
| dancetrack0063 | 186 | 194 | 31 | 39 | 155 |
| dancetrack0065 | 17 | 16 | 5 | 4 | 12 |
| dancetrack0073 | 45 | 46 | 4 | 5 | 41 |
| dancetrack0077 | 33 | 32 | 2 | 1 | 31 |
| dancetrack0079 | 55 | 48 | 13 | 6 | 42 |
| dancetrack0081 | 143 | 151 | 16 | 24 | 127 |
| dancetrack0090 | 99 | 92 | 25 | 18 | 74 |
| dancetrack0094 | 149 | 149 | 29 | 29 | 120 |
| dancetrack0097 | 17 | 16 | 3 | 2 | 14 |
