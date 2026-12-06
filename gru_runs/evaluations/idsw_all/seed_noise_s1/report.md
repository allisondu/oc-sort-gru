# ID switches: ocsort vs seed_noise_s1

CLEAR ID switches (TrackEval rule) on 25 sequences. Events on the same GT id within 10 frames are paired; `fixed` = only in ocsort, `introduced` = only in seed_noise_s1.

| | ocsort | seed_noise_s1 |
|---|---|---|
| ID switches | 1902 | 1863 |
| TrackEval check | n/a | matches |
| after >= 1 unmatched frame | 0.8686 | 0.8674 |
| median frames unmatched | 3.0 | 3.0 |
| cause: swap | 118 | 124 |
| cause: stolen | 475 | 459 |
| cause: rebirth | 374 | 369 |
| cause: takeover | 935 | 911 |
| fixed by seed_noise_s1 / introduced by seed_noise_s1 / in both | 312 | 273 / 1590 |

## Rate by motion before the loss (per 1000 GT boxes; tertile cut points [0.0125, 0.023])

| motion | GT boxes | ocsort | seed_noise_s1 |
|---|---|---|---|
| near_linear | 70731 | 4.581 (324) | 4.581 (324) |
| mid | 70731 | 8.299 (587) | 8.045 (569) |
| high_accel | 70732 | 11.254 (796) | 10.943 (774) |
| short_history | 12954 | 15.053 (195) | 15.13 (196) |

## Per sequence

| sequence | ocsort | seed_noise_s1 | fixed | introduced | both |
|---|---|---|---|---|---|
| dancetrack0004 | 38 | 25 | 14 | 1 | 24 |
| dancetrack0005 | 13 | 11 | 4 | 2 | 9 |
| dancetrack0007 | 28 | 27 | 6 | 5 | 22 |
| dancetrack0010 | 17 | 14 | 3 | 0 | 14 |
| dancetrack0014 | 114 | 110 | 16 | 12 | 98 |
| dancetrack0018 | 5 | 3 | 2 | 0 | 3 |
| dancetrack0019 | 134 | 136 | 27 | 29 | 107 |
| dancetrack0025 | 75 | 77 | 11 | 13 | 64 |
| dancetrack0026 | 102 | 93 | 19 | 10 | 83 |
| dancetrack0030 | 13 | 12 | 2 | 1 | 11 |
| dancetrack0034 | 109 | 107 | 22 | 20 | 87 |
| dancetrack0035 | 82 | 79 | 11 | 8 | 71 |
| dancetrack0041 | 253 | 263 | 45 | 55 | 208 |
| dancetrack0043 | 27 | 31 | 0 | 4 | 27 |
| dancetrack0047 | 115 | 112 | 12 | 9 | 103 |
| dancetrack0058 | 33 | 27 | 12 | 6 | 21 |
| dancetrack0063 | 186 | 189 | 30 | 33 | 156 |
| dancetrack0065 | 17 | 17 | 4 | 4 | 13 |
| dancetrack0073 | 45 | 44 | 2 | 1 | 43 |
| dancetrack0077 | 33 | 32 | 2 | 1 | 31 |
| dancetrack0079 | 55 | 53 | 10 | 8 | 45 |
| dancetrack0081 | 143 | 148 | 15 | 20 | 128 |
| dancetrack0090 | 99 | 93 | 17 | 11 | 82 |
| dancetrack0094 | 149 | 148 | 21 | 20 | 128 |
| dancetrack0097 | 17 | 12 | 5 | 0 | 12 |
