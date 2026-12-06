# ID switches: ocsort vs seed_noise_s4

CLEAR ID switches (TrackEval rule) on 25 sequences. Events on the same GT id within 10 frames are paired; `fixed` = only in ocsort, `introduced` = only in seed_noise_s4.

| | ocsort | seed_noise_s4 |
|---|---|---|
| ID switches | 1902 | 1866 |
| TrackEval check | n/a | matches |
| after >= 1 unmatched frame | 0.8686 | 0.8666 |
| median frames unmatched | 3.0 | 3.0 |
| cause: swap | 118 | 122 |
| cause: stolen | 475 | 461 |
| cause: rebirth | 374 | 370 |
| cause: takeover | 935 | 913 |
| fixed by seed_noise_s4 / introduced by seed_noise_s4 / in both | 321 | 285 / 1581 |

## Rate by motion before the loss (per 1000 GT boxes; tertile cut points [0.0125, 0.023])

| motion | GT boxes | ocsort | seed_noise_s4 |
|---|---|---|---|
| near_linear | 70731 | 4.581 (324) | 4.722 (334) |
| mid | 70731 | 8.299 (587) | 7.96 (563) |
| high_accel | 70732 | 11.254 (796) | 10.929 (773) |
| short_history | 12954 | 15.053 (195) | 15.13 (196) |

## Per sequence

| sequence | ocsort | seed_noise_s4 | fixed | introduced | both |
|---|---|---|---|---|---|
| dancetrack0004 | 38 | 26 | 13 | 1 | 25 |
| dancetrack0005 | 13 | 13 | 4 | 4 | 9 |
| dancetrack0007 | 28 | 27 | 6 | 5 | 22 |
| dancetrack0010 | 17 | 14 | 3 | 0 | 14 |
| dancetrack0014 | 114 | 110 | 17 | 13 | 97 |
| dancetrack0018 | 5 | 4 | 1 | 0 | 4 |
| dancetrack0019 | 134 | 135 | 28 | 29 | 106 |
| dancetrack0025 | 75 | 79 | 9 | 13 | 66 |
| dancetrack0026 | 102 | 95 | 21 | 14 | 81 |
| dancetrack0030 | 13 | 12 | 3 | 2 | 10 |
| dancetrack0034 | 109 | 107 | 22 | 20 | 87 |
| dancetrack0035 | 82 | 79 | 11 | 8 | 71 |
| dancetrack0041 | 253 | 260 | 46 | 53 | 207 |
| dancetrack0043 | 27 | 31 | 0 | 4 | 27 |
| dancetrack0047 | 115 | 113 | 12 | 10 | 103 |
| dancetrack0058 | 33 | 24 | 13 | 4 | 20 |
| dancetrack0063 | 186 | 185 | 32 | 31 | 154 |
| dancetrack0065 | 17 | 17 | 4 | 4 | 13 |
| dancetrack0073 | 45 | 45 | 2 | 2 | 43 |
| dancetrack0077 | 33 | 31 | 2 | 0 | 31 |
| dancetrack0079 | 55 | 53 | 10 | 8 | 45 |
| dancetrack0081 | 143 | 148 | 15 | 20 | 128 |
| dancetrack0090 | 99 | 89 | 24 | 14 | 75 |
| dancetrack0094 | 149 | 153 | 21 | 25 | 128 |
| dancetrack0097 | 17 | 16 | 2 | 1 | 15 |
