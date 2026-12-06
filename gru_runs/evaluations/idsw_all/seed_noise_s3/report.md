# ID switches: ocsort vs seed_noise_s3

CLEAR ID switches (TrackEval rule) on 25 sequences. Events on the same GT id within 10 frames are paired; `fixed` = only in ocsort, `introduced` = only in seed_noise_s3.

| | ocsort | seed_noise_s3 |
|---|---|---|
| ID switches | 1902 | 1859 |
| TrackEval check | n/a | matches |
| after >= 1 unmatched frame | 0.8686 | 0.8671 |
| median frames unmatched | 3.0 | 3.0 |
| cause: swap | 118 | 120 |
| cause: stolen | 475 | 466 |
| cause: rebirth | 374 | 365 |
| cause: takeover | 935 | 908 |
| fixed by seed_noise_s3 / introduced by seed_noise_s3 / in both | 321 | 278 / 1581 |

## Rate by motion before the loss (per 1000 GT boxes; tertile cut points [0.0125, 0.023])

| motion | GT boxes | ocsort | seed_noise_s3 |
|---|---|---|---|
| near_linear | 70731 | 4.581 (324) | 4.666 (330) |
| mid | 70731 | 8.299 (587) | 7.988 (565) |
| high_accel | 70732 | 11.254 (796) | 10.886 (770) |
| short_history | 12954 | 15.053 (195) | 14.976 (194) |

## Per sequence

| sequence | ocsort | seed_noise_s3 | fixed | introduced | both |
|---|---|---|---|---|---|
| dancetrack0004 | 38 | 26 | 13 | 1 | 25 |
| dancetrack0005 | 13 | 11 | 4 | 2 | 9 |
| dancetrack0007 | 28 | 27 | 6 | 5 | 22 |
| dancetrack0010 | 17 | 14 | 3 | 0 | 14 |
| dancetrack0014 | 114 | 108 | 18 | 12 | 96 |
| dancetrack0018 | 5 | 4 | 1 | 0 | 4 |
| dancetrack0019 | 134 | 133 | 29 | 28 | 105 |
| dancetrack0025 | 75 | 78 | 12 | 15 | 63 |
| dancetrack0026 | 102 | 88 | 25 | 11 | 77 |
| dancetrack0030 | 13 | 12 | 3 | 2 | 10 |
| dancetrack0034 | 109 | 108 | 21 | 20 | 88 |
| dancetrack0035 | 82 | 79 | 10 | 7 | 72 |
| dancetrack0041 | 253 | 260 | 45 | 52 | 208 |
| dancetrack0043 | 27 | 31 | 0 | 4 | 27 |
| dancetrack0047 | 115 | 112 | 13 | 10 | 102 |
| dancetrack0058 | 33 | 25 | 13 | 5 | 20 |
| dancetrack0063 | 186 | 187 | 35 | 36 | 151 |
| dancetrack0065 | 17 | 17 | 4 | 4 | 13 |
| dancetrack0073 | 45 | 44 | 2 | 1 | 43 |
| dancetrack0077 | 33 | 31 | 2 | 0 | 31 |
| dancetrack0079 | 55 | 55 | 8 | 8 | 47 |
| dancetrack0081 | 143 | 147 | 14 | 18 | 129 |
| dancetrack0090 | 99 | 94 | 17 | 12 | 82 |
| dancetrack0094 | 149 | 152 | 21 | 24 | 128 |
| dancetrack0097 | 17 | 16 | 2 | 1 | 15 |
