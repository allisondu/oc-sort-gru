"""
Compare the gap-aware GRU tracking run with OC-SORT, the standard GRU and the
noise-augmented GRU on DanceTrack val (analysis only; nothing is tuned).

    python tools/compare_gap_tracking.py --out gru_runs/evaluations/gap_aware_v1_tracking

Reuses the TrackEval outputs of the earlier evaluations (whose tracker outputs
were reproduced byte-identically at the current code). Sequences are the units:
paired per-sequence differences, sign-flip permutation test (100k), sequence
bootstrap CI. GRU usage (by horizon) comes from the --gru_log_decisions CSVs.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from compare_tracking_runs import load_detailed      # noqa: E402
from compare_noise_tracking import paired            # noqa: E402

TM = ["HOTA", "AssA", "DetA", "IDF1", "MOTA", "IDSW", "Frag"]
LOWER = {"IDSW", "Frag"}
EV = "gru_runs/evaluations"
RUNS = {"ocsort": EV + "/tracking_standard_v1_val/trackeval_eval_baseline_ocsort",
        "gru_std": EV + "/tracking_standard_v1_val/trackeval_eval_gru_standard_v1",
        "gru_noise": EV + "/noise_augmented_v1_comparison/trackeval_eval_gru_noise_v1",
        "gru_gap": EV + "/gap_aware_v1_tracking/trackeval_eval_gru_gap_v1"}
DECISIONS = {"gru_std": "eval_gru_standard_v1", "gru_noise": "eval_gru_noise_v1", "gru_gap": "eval_gru_gap_v1"}
TIMING = {"ocsort": "timing_baseline_rep2", "gru_noise": "timing_gru_noise_nolog_rep", "gru_gap": "timing_gru_gap_nolog"}


def usage(name):
    by_dec, by_h = {}, {}
    for f in glob.glob(os.path.join(ROOT, "YOLOX_outputs", name, "gru_decisions", "*.csv")):
        for r in csv.DictReader(open(f)):
            d, h = r["decision"], int(r["frames_since_last_obs"])
            by_dec[d] = by_dec.get(d, 0) + 1
            k = str(h) if h <= 5 else ">5"
            by_h.setdefault(k, {}).setdefault(d, 0)
            by_h[k][d] += 1
    tot = sum(by_dec.values())
    return {"total": tot, "by_decision": by_dec, "gru_used_frac": by_dec.get("gru_used", 0) / tot,
            "by_horizon": dict(sorted(by_h.items()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=EV + "/gap_aware_v1_tracking")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    te = {k: load_detailed(os.path.join(ROOT, v, "pedestrian_detailed.csv")) for k, v in RUNS.items()}
    seqs = sorted(s for s in te["ocsort"] if s != "COMBINED")
    comb = {k: te[k]["COMBINED"] for k in te}
    stats = {}
    for a_, b_ in (("gru_gap", "gru_noise"), ("gru_gap", "ocsort"), ("gru_gap", "gru_std"), ("gru_noise", "ocsort")):
        key = a_ + "_minus_" + b_
        stats[key] = {}
        for m in TM:
            v = [te[a_][s][m] - te[b_][s][m] for s in seqs]
            stats[key][m] = dict(paired(v, rng, lower_better=m in LOWER), pooled_delta=comb[a_][m] - comb[b_][m])
        v = np.array([te[a_][s]["HOTA"] - te[b_][s]["HOTA"] for s in seqs])
        i5 = [i for i, s in enumerate(seqs) if s != "dancetrack0005"]
        stats[key]["HOTA_excl_0005"] = paired(v[i5], rng)
    fps = {}
    for k, n in TIMING.items():
        t = json.load(open(os.path.join(ROOT, "YOLOX_outputs", n, "timing.json")))["_total"]
        fps[k] = {"run": n, "tracker_only_fps": t["track_fps"], "det_plus_track_fps": t["det_plus_track_fps"]}
    use = {k: usage(v) for k, v in DECISIONS.items()}
    with open(os.path.join(a.out, "tracking_comparison.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method"] + TM + ["tracker_only_fps", "gru_used_frac"])
        for k in RUNS:
            w.writerow([k] + [comb[k][m] for m in TM] + [fps.get(k, {}).get("tracker_only_fps", ""),
                                                         use.get(k, {}).get("gru_used_frac", "")])
    with open(os.path.join(a.out, "tracking_per_sequence.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sequence"] + ["{}_{}".format(k, m) for k in RUNS for m in TM] +
                   ["d_gap_noise_" + m for m in TM] + ["d_gap_ocsort_" + m for m in TM])
        for s in seqs:
            w.writerow([s] + [te[k][s][m] for k in RUNS for m in TM] +
                       [te["gru_gap"][s][m] - te["gru_noise"][s][m] for m in TM] +
                       [te["gru_gap"][s][m] - te["ocsort"][s][m] for m in TM])
    S = {"combined": comb, "paired_sequence_stats": stats, "fps": fps, "gru_usage": use,
         "note": "fps from no-logging runs executed back to back in this session (Mac, no other load)"}
    json.dump(S, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    for k in RUNS:
        print("{:10s}".format(k), " ".join("{} {:.3f}".format(m, comb[k][m]) for m in TM))
    for key, d in stats.items():
        print(key, {m: (round(d[m]["pooled_delta"], 3), round(d[m]["macro_mean"], 3), "{}/{}".format(d[m]["improved"], d[m]["worse"]),
                        round(d[m]["sign_flip_p"], 3)) for m in ("HOTA", "AssA", "IDF1", "IDSW")},
              "exclude 0005 HOTA", round(d["HOTA_excl_0005"]["macro_mean"], 3), round(d["HOTA_excl_0005"]["sign_flip_p"], 3))
    print("fps", {k: round(v["tracker_only_fps"], 1) for k, v in fps.items()})
    print(json.dumps({k: {"gru_used_frac": round(u["gru_used_frac"], 4), "by_decision": u["by_decision"],
                          "by_horizon": u["by_horizon"]} for k, u in use.items()}, indent=1))


if __name__ == "__main__":
    main()
