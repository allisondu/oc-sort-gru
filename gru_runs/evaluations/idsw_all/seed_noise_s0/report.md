# ID switches: ocsort vs seed_noise_s0

CLEAR ID switches (TrackEval rule) on 25 sequences. Events on the same GT id within 10 frames are paired; `fixed` = only in ocsort, `introduced` = only in seed_noise_s0.

| | ocsort | seed_noise_s0 |
|---|---|---|
| ID switches | 1902 | 1855 |
| TrackEval check | n/a | matches |
| after >= 1 unmatched frame | 0.8686 | 0.8668 |
| median frames unmatched | 3.0 | 4.0 |
| cause: swap | 118 | 120 |
| cause: stolen | 475 | 460 |
| cause: rebirth | 374 | 366 |
| cause: takeover | 935 | 909 |
| fixed by seed_noise_s0 / introduced by seed_noise_s0 / in both | 328 | 281 / 1574 |

## Rate by motion before the loss (per 1000 GT boxes; tertile cut points [0.0125, 0.023])

| motion | GT boxes | ocsort | seed_noise_s0 |
|---|---|---|---|
| near_linear | 70731 | 4.581 (324) | 4.722 (334) |
| mid | 70731 | 8.299 (587) | 7.988 (565) |
| high_accel | 70732 | 11.254 (796) | 10.83 (766) |
| short_history | 12954 | 15.053 (195) | 14.667 (190) |

## Per sequence

| sequence | ocsort | seed_noise_s0 | fixed | introduced | both |
|---|---|---|---|---|---|
| dancetrack0004 | 38 | 26 | 13 | 1 | 25 |
| dancetrack0005 | 13 | 11 | 4 | 2 | 9 |
| dancetrack0007 | 28 | 25 | 8 | 5 | 20 |
| dancetrack0010 | 17 | 14 | 3 | 0 | 14 |
| dancetrack0014 | 114 | 109 | 19 | 14 | 95 |
| dancetrack0018 | 5 | 3 | 2 | 0 | 3 |
| dancetrack0019 | 134 | 136 | 31 | 33 | 103 |
| dancetrack0025 | 75 | 79 | 11 | 15 | 64 |
| dancetrack0026 | 102 | 89 | 26 | 13 | 76 |
| dancetrack0030 | 13 | 13 | 2 | 2 | 11 |
| dancetrack0034 | 109 | 109 | 22 | 22 | 87 |
| dancetrack0035 | 82 | 73 | 14 | 5 | 68 |
| dancetrack0041 | 253 | 265 | 44 | 56 | 209 |
| dancetrack0043 | 27 | 31 | 0 | 4 | 27 |
| dancetrack0047 | 115 | 110 | 14 | 9 | 101 |
| dancetrack0058 | 33 | 23 | 13 | 3 | 20 |
| dancetrack0063 | 186 | 183 | 34 | 31 | 152 |
| dancetrack0065 | 17 | 17 | 4 | 4 | 13 |
| dancetrack0073 | 45 | 45 | 2 | 2 | 43 |
| dancetrack0077 | 33 | 31 | 2 | 0 | 31 |
| dancetrack0079 | 55 | 55 | 8 | 8 | 47 |
| dancetrack0081 | 143 | 146 | 14 | 17 | 129 |
| dancetrack0090 | 99 | 95 | 15 | 11 | 84 |
| dancetrack0094 | 149 | 151 | 21 | 23 | 128 |
| dancetrack0097 | 17 | 16 | 2 | 1 | 15 |
