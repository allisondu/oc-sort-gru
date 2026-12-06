# ID switches: ocsort vs seed_noise_s2

CLEAR ID switches (TrackEval rule) on 25 sequences. Events on the same GT id within 10 frames are paired; `fixed` = only in ocsort, `introduced` = only in seed_noise_s2.

| | ocsort | seed_noise_s2 |
|---|---|---|
| ID switches | 1902 | 1867 |
| TrackEval check | n/a | matches |
| after >= 1 unmatched frame | 0.8686 | 0.8682 |
| median frames unmatched | 3.0 | 3.0 |
| cause: swap | 118 | 118 |
| cause: stolen | 475 | 464 |
| cause: rebirth | 374 | 368 |
| cause: takeover | 935 | 917 |
| fixed by seed_noise_s2 / introduced by seed_noise_s2 / in both | 318 | 283 / 1584 |

## Rate by motion before the loss (per 1000 GT boxes; tertile cut points [0.0125, 0.023])

| motion | GT boxes | ocsort | seed_noise_s2 |
|---|---|---|---|
| near_linear | 70731 | 4.581 (324) | 4.666 (330) |
| mid | 70731 | 8.299 (587) | 8.144 (576) |
| high_accel | 70732 | 11.254 (796) | 10.844 (767) |
| short_history | 12954 | 15.053 (195) | 14.976 (194) |

## Per sequence

| sequence | ocsort | seed_noise_s2 | fixed | introduced | both |
|---|---|---|---|---|---|
| dancetrack0004 | 38 | 26 | 13 | 1 | 25 |
| dancetrack0005 | 13 | 11 | 4 | 2 | 9 |
| dancetrack0007 | 28 | 25 | 8 | 5 | 20 |
| dancetrack0010 | 17 | 14 | 3 | 0 | 14 |
| dancetrack0014 | 114 | 111 | 16 | 13 | 98 |
| dancetrack0018 | 5 | 3 | 2 | 0 | 3 |
| dancetrack0019 | 134 | 140 | 27 | 33 | 107 |
| dancetrack0025 | 75 | 79 | 11 | 15 | 64 |
| dancetrack0026 | 102 | 92 | 22 | 12 | 80 |
| dancetrack0030 | 13 | 12 | 2 | 1 | 11 |
| dancetrack0034 | 109 | 102 | 24 | 17 | 85 |
| dancetrack0035 | 82 | 74 | 14 | 6 | 68 |
| dancetrack0041 | 253 | 261 | 45 | 53 | 208 |
| dancetrack0043 | 27 | 31 | 0 | 4 | 27 |
| dancetrack0047 | 115 | 113 | 12 | 10 | 103 |
| dancetrack0058 | 33 | 26 | 11 | 4 | 22 |
| dancetrack0063 | 186 | 189 | 32 | 35 | 154 |
| dancetrack0065 | 17 | 17 | 4 | 4 | 13 |
| dancetrack0073 | 45 | 47 | 2 | 4 | 43 |
| dancetrack0077 | 33 | 31 | 2 | 0 | 31 |
| dancetrack0079 | 55 | 53 | 10 | 8 | 45 |
| dancetrack0081 | 143 | 148 | 15 | 20 | 128 |
| dancetrack0090 | 99 | 93 | 17 | 11 | 82 |
| dancetrack0094 | 149 | 153 | 21 | 25 | 128 |
| dancetrack0097 | 17 | 16 | 1 | 0 | 16 |
