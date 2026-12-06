# ID switches: ocsort vs eval_gru_gap_v1

CLEAR ID switches (TrackEval rule) on 25 sequences. Events on the same GT id within 10 frames are paired; `fixed` = only in ocsort, `introduced` = only in eval_gru_gap_v1.

| | ocsort | eval_gru_gap_v1 |
|---|---|---|
| ID switches | 1902 | 1874 |
| TrackEval check | n/a | matches |
| after >= 1 unmatched frame | 0.8686 | 0.8634 |
| median frames unmatched | 3.0 | 3.0 |
| cause: swap | 118 | 120 |
| cause: stolen | 475 | 466 |
| cause: rebirth | 374 | 359 |
| cause: takeover | 935 | 929 |
| fixed by eval_gru_gap_v1 / introduced by eval_gru_gap_v1 / in both | 392 | 364 / 1510 |

## Rate by motion before the loss (per 1000 GT boxes; tertile cut points [0.0125, 0.023])

| motion | GT boxes | ocsort | eval_gru_gap_v1 |
|---|---|---|---|
| near_linear | 70731 | 4.581 (324) | 4.68 (331) |
| mid | 70731 | 8.299 (587) | 8.228 (582) |
| high_accel | 70732 | 11.254 (796) | 10.957 (775) |
| short_history | 12954 | 15.053 (195) | 14.358 (186) |

## Per sequence

| sequence | ocsort | eval_gru_gap_v1 | fixed | introduced | both |
|---|---|---|---|---|---|
| dancetrack0004 | 38 | 28 | 11 | 1 | 27 |
| dancetrack0005 | 13 | 9 | 6 | 2 | 7 |
| dancetrack0007 | 28 | 24 | 8 | 4 | 20 |
| dancetrack0010 | 17 | 12 | 5 | 0 | 12 |
| dancetrack0014 | 114 | 109 | 24 | 19 | 90 |
| dancetrack0018 | 5 | 5 | 1 | 1 | 4 |
| dancetrack0019 | 134 | 137 | 33 | 36 | 101 |
| dancetrack0025 | 75 | 73 | 14 | 12 | 61 |
| dancetrack0026 | 102 | 92 | 23 | 13 | 79 |
| dancetrack0030 | 13 | 11 | 4 | 2 | 9 |
| dancetrack0034 | 109 | 106 | 24 | 21 | 85 |
| dancetrack0035 | 82 | 78 | 12 | 8 | 70 |
| dancetrack0041 | 253 | 269 | 47 | 63 | 206 |
| dancetrack0043 | 27 | 31 | 0 | 4 | 27 |
| dancetrack0047 | 115 | 111 | 19 | 15 | 96 |
| dancetrack0058 | 33 | 27 | 14 | 8 | 19 |
| dancetrack0063 | 186 | 200 | 42 | 56 | 144 |
| dancetrack0065 | 17 | 16 | 5 | 4 | 12 |
| dancetrack0073 | 45 | 47 | 3 | 5 | 42 |
| dancetrack0077 | 33 | 28 | 6 | 1 | 27 |
| dancetrack0079 | 55 | 54 | 10 | 9 | 45 |
| dancetrack0081 | 143 | 147 | 30 | 34 | 113 |
| dancetrack0090 | 99 | 95 | 18 | 14 | 81 |
| dancetrack0094 | 149 | 153 | 27 | 31 | 122 |
| dancetrack0097 | 17 | 12 | 6 | 1 | 11 |
