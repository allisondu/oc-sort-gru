"""
Aggregate the noise-augmented vs standard GRU tracking comparison (DanceTrack
val, analysis only: nothing is selected or tuned from these numbers).

Inputs: TrackEval detailed CSVs (baseline + standard GRU reused from
tracking_standard_v1_val after byte-identical reproduction; noise GRU new),
timing.json of the no-logging runs, GRU decision logs, the frozen-state
association diagnostics (tools/diag_gru_pair_association.py) and the offline
comparison summary.

Statistics: sequences are the units. Paired per-sequence differences ->
macro mean, median, improved/worse counts, sign-flip permutation test
(100k random sign assignments, two-sided) and a sequence bootstrap 95% CI of the
mean. Frames/rows are never treated as independent.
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
from compare_tracking_runs import METRICS, load_detailed, spearman   # noqa: E402

OUTCOMES = ("correct", "wrong_det", "missed", "unmatched_ok")
TM = ["HOTA", "AssA", "DetA", "IDF1", "MOTA", "IDSW", "Frag"]
LOWER_BETTER = {"IDSW", "Frag", "IDs"}


def paired(v, rng, n_perm=100000, n_boot=10000, lower_better=False):
    v = np.asarray(v, float)
    obs = v.mean()
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(v)))
    p = float((np.abs((signs * v).mean(1)) >= abs(obs) - 1e-12).mean())
    boots = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(1)
    better = (v < 0) if lower_better else (v > 0)
    worse = (v > 0) if lower_better else (v < 0)
    return {"macro_mean": float(obs), "median": float(np.median(v)), "improved": int(better.sum()),
            "worse": int(worse.sum()), "tied": int((v == 0).sum()), "sign_flip_p": p,
            "seq_bootstrap_95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "mean_abs": float(np.abs(v).mean())}


def usage(dec_dir):
    c = {}
    for f in glob.glob(os.path.join(dec_dir, "*.csv")):
        for r in csv.DictReader(open(f)):
            c[r["decision"]] = c.get(r["decision"], 0) + 1
    return c


def load_rows(d):
    z = np.load(os.path.join(d, "rows.npz"))
    cols = list(z["columns"])
    return {c: z["rows"][:, i] for i, c in enumerate(cols)}, list(z["sequences"])


def pair_stats(R, a, b, mask=None):
    """Disagreements between proposals a and b (decision differs), with GT outcome classes."""
    m = R["dec_" + a] != R["dec_" + b]
    if mask is not None:
        m &= mask
    known = R["track_gt"] >= 0
    ca, cb = R["out_" + a] == 0, R["out_" + b] == 0
    da, db = R["dec_" + a], R["dec_" + b]
    s = {"rows": int(mask.sum()) if mask is not None else int(len(m)), "disagreements": int(m.sum()),
         "on_eligible_rows": int((m & (R["eligible"] == 1)).sum()),
         "on_kalman_rows_knock_on": int((m & (R["eligible"] == 0)).sum()),
         "{}_matched_{}_unmatched".format(a, b): int((m & (da >= 0) & (db < 0)).sum()),
         "{}_matched_{}_unmatched".format(b, a): int((m & (db >= 0) & (da < 0)).sum()),
         "different_detection": int((m & (da >= 0) & (db >= 0)).sum()),
         "track_gt_unknown": int((m & ~known).sum()),
         "{}_correct_{}_not".format(a, b): int((m & known & ca & ~cb).sum()),
         "{}_correct_{}_not".format(b, a): int((m & known & cb & ~ca).sum()),
         "neither_correct": int((m & known & ~ca & ~cb).sum()),
         "both_correct": int((m & known & ca & cb).sum())}
    s["net_{}_minus_{}".format(a, b)] = s["{}_correct_{}_not".format(a, b)] - s["{}_correct_{}_not".format(b, a)]
    return s


def first_stage_accuracy(R, mask):
    known = mask & (R["track_gt"] >= 0)
    out = {"rows_known_gt": int(known.sum())}
    for k in ("kalman", "std", "noise"):
        o = R["out_" + k][known]
        out[k] = {n: float((o == i).mean()) for i, n in enumerate(OUTCOMES)}
        out[k]["counts"] = {n: int((o == i).sum()) for i, n in enumerate(OUTCOMES)}
    return out


def bins(R, cuts):
    e = R["eligible"] == 1
    lab = {}
    lab["track_age"] = np.select([R["track_age"] < 30, R["track_age"] < 100, R["track_age"] < 300],
                                 ["10-29", "30-99", "100-299"], ">=300")
    for k in ("box_h", "det_score", "speed", "instability"):
        q = cuts[k]
        lab[k] = np.where(R[k] < q[0], "low", np.where(R[k] < q[1], "mid", "high"))
    lab["num_dets"] = np.select([R["num_dets"] <= 5, R["num_dets"] <= 10], ["<=5", "6-10"], ">10")
    lab["ambiguity"] = np.select([R["ambiguity"] == 0, R["ambiguity"] == 1], ["0 cand", "1 cand"], ">=2 cand")
    lab["turn_deg"] = np.select([R["turn_deg"] < 0, R["turn_deg"] < 20, R["turn_deg"] < 60],
                                ["near_static", "straight", "moderate"], "sharp")
    for k in lab:
        lab[k] = np.where(e, lab[k], "")
    return lab


def factor_table(R, seqnames, lab, drive):
    rows = []
    e = R["eligible"] == 1
    for g, L in lab.items():
        for cat in sorted(set(L[e])):
            m = e & (L == cat)
            ps = pair_stats(R, "noise", "std", m)
            fs = first_stage_accuracy(R, m)
            per = []
            for si in range(len(seqnames)):
                ms = m & (R["seq"] == si)
                q = pair_stats(R, "noise", "std", ms)
                if q["noise_correct_std_not"] + q["std_correct_noise_not"] >= 5:
                    per.append(q["net_noise_minus_std"])
            rows.append({"drive": drive, "factor": g, "category": cat, "rows": int(m.sum()),
                         "sequences": int(len(set(R["seq"][m].astype(int)))),
                         "disagreements_noise_vs_std": ps["disagreements"],
                         "noise_correct_std_not": ps["noise_correct_std_not"],
                         "std_correct_noise_not": ps["std_correct_noise_not"],
                         "neither": ps["neither_correct"], "net_noise_minus_std": ps["net_noise_minus_std"],
                         "net_per_10k_rows": 1e4 * ps["net_noise_minus_std"] / max(m.sum(), 1),
                         "seqs_noise_net_positive": "{}/{}".format(sum(v > 0 for v in per), len(per)),
                         "first_stage_correct_kalman": fs["kalman"]["correct"],
                         "first_stage_correct_std": fs["std"]["correct"],
                         "first_stage_correct_noise": fs["noise"]["correct"]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="gru_runs/evaluations/noise_augmented_v1_comparison")
    ap.add_argument("--prev", default="gru_runs/evaluations/tracking_standard_v1_val")
    args = ap.parse_args()
    O, P = args.out, args.prev
    rng = np.random.default_rng(0)
    runs = {"ocsort": os.path.join(P, "trackeval_eval_baseline_ocsort"),
            "gru_std": os.path.join(P, "trackeval_eval_gru_standard_v1"),
            "gru_noise": os.path.join(O, "trackeval_eval_gru_noise_v1")}
    te = {k: load_detailed(os.path.join(v, "pedestrian_detailed.csv")) for k, v in runs.items()}
    seqs = sorted(s for s in te["ocsort"] if s != "COMBINED")
    timing_runs = {"ocsort": "timing_baseline_82bedda", "gru_std": "timing_gru_standard_nolog_82bedda",
                   "gru_noise": "timing_gru_noise_nolog"}
    fps = {}
    for k, n in timing_runs.items():
        t = json.load(open(os.path.join(ROOT, "YOLOX_outputs", n, "timing.json")))["_total"]
        fps[k] = {"run": n, "tracker_only_fps": t["track_fps"], "det_plus_track_fps": t["det_plus_track_fps"],
                  "frames": t["frames"]}

    combined = {k: te[k]["COMBINED"] for k in te}
    comps = {"gru_noise_minus_gru_std": ("gru_noise", "gru_std"), "gru_noise_minus_ocsort": ("gru_noise", "ocsort"),
             "gru_std_minus_ocsort": ("gru_std", "ocsort")}
    stats = {}
    for cname, (a, b) in comps.items():
        stats[cname] = {}
        for m in TM:
            v = [te[a][s][m] - te[b][s][m] for s in seqs]
            stats[cname][m] = paired(v, rng, lower_better=m in LOWER_BETTER)
            stats[cname][m]["pooled_delta"] = combined[a][m] - combined[b][m]

    # non-learned substitution controls (context for sensitivity, not stochastic variance)
    controls = {}
    for name in ("const_vel", "last_obs"):
        p = os.path.join(P, "diag_controls", "trackeval_diag_direct_" + name, "pedestrian_detailed.csv")
        if os.path.isfile(p):
            c = load_detailed(p)
            controls[name] = {"COMBINED": c["COMBINED"],
                              "mean_abs_dHOTA_vs_ocsort": float(np.mean([abs(c[s]["HOTA"] - te["ocsort"][s]["HOTA"]) for s in seqs]))}
    controls["gru_std"] = {"mean_abs_dHOTA_vs_ocsort": stats["gru_std_minus_ocsort"]["HOTA"]["mean_abs"]}
    controls["gru_noise"] = {"mean_abs_dHOTA_vs_ocsort": stats["gru_noise_minus_ocsort"]["HOTA"]["mean_abs"]}
    controls["gru_noise_vs_gru_std_mean_abs_dHOTA"] = stats["gru_noise_minus_gru_std"]["HOTA"]["mean_abs"]
    controls["corr_dHOTA_noise_vs_std_relative_to_ocsort"] = float(np.corrcoef(
        [te["gru_noise"][s]["HOTA"] - te["ocsort"][s]["HOTA"] for s in seqs],
        [te["gru_std"][s]["HOTA"] - te["ocsort"][s]["HOTA"] for s in seqs])[0, 1])

    use = {"gru_noise": usage(os.path.join(ROOT, "YOLOX_outputs", "eval_gru_noise_v1", "gru_decisions")),
           "gru_std": usage(os.path.join(ROOT, "YOLOX_outputs", "eval_gru_standard_v1", "gru_decisions"))}
    for k, u in use.items():
        tot = sum(u.values())
        u["total"] = tot
        u["gru_used_frac"] = u.get("gru_used", 0) / tot
        u["gru_used_frac_of_recently_observed"] = u.get("gru_used", 0) / max(tot - u.get("fallback_missing_recent_observation", 0), 1)

    # ---- association diagnostics (frozen state) ----------------------------------
    assoc, factor_rows, per_seq_assoc = {}, [], {}
    cuts = None
    for drive in ("noise", "std"):
        d = os.path.join(O, "assoc_pair_drive_" + drive)
        info = json.load(open(os.path.join(d, "run_info.json")))
        R, seqnames = load_rows(d)
        assert seqnames == seqs
        e = R["eligible"] == 1
        if cuts is None:   # tertile cut points from the noise-driven run, reused for the std-driven run
            cuts = {k: [float(x) for x in np.nanquantile(R[k][e], [1 / 3, 2 / 3])]
                    for k in ("box_h", "det_score", "speed", "instability")}
        lab = bins(R, cuts)
        other = "std" if drive == "noise" else "noise"
        # final-stage outcome of the driving model on its own disagreements with each alternative
        final = {}
        for alt in ("kalman", other):
            m = (R["dec_" + drive] != R["dec_" + alt]) & (R["track_gt"] >= 0)
            first_un = m & (R["dec_" + drive] < 0)
            final[alt] = {"disagreements_known_gt": int(m.sum()),
                          "driver_first_round_unmatched": int(first_un.sum()),
                          "of_which_final_correct_after_OCR": int((first_un & (R["final_drive"] == 0)).sum()),
                          "driver_first_round_correct": int((m & (R["out_" + drive] == 0)).sum()),
                          "driver_final_correct": int((m & (R["final_drive"] == 0)).sum()),
                          "alt_first_round_correct": int((m & (R["out_" + alt] == 0)).sum())}
        known_all = R["track_gt"] >= 0
        assoc["drive_" + drive] = {
            "outputs_identical_to_primary": info["all_identical"], "rows": int(len(R["seq"])),
            "eligible_rows": int(e.sum()),
            "noise_vs_kalman": pair_stats(R, "noise", "kalman"),
            "std_vs_kalman": pair_stats(R, "std", "kalman"),
            "noise_vs_std": pair_stats(R, "noise", "std"),
            "first_stage_accuracy_all_rows": first_stage_accuracy(R, np.ones(len(e), bool)),
            "first_stage_accuracy_eligible_rows": first_stage_accuracy(R, e),
            "final_stage_driver": final,
            "final_stage_driver_accuracy_all_known": {n: float((R["final_drive"][known_all] == i).mean())
                                                      for i, n in enumerate(OUTCOMES)}}
        per_seq_assoc[drive] = {}
        for si, s in enumerate(seqs):
            ms = R["seq"] == si
            q = pair_stats(R, "noise", "std", ms)
            per_seq_assoc[drive][s] = {"rows": int(ms.sum()), "noise_vs_std_disagreements": q["disagreements"],
                                       "net_noise_minus_std": q["net_noise_minus_std"],
                                       "noise_vs_kalman_net": pair_stats(R, "noise", "kalman", ms)["net_noise_minus_kalman"],
                                       "std_vs_kalman_net": pair_stats(R, "std", "kalman", ms)["net_std_minus_kalman"]}
        factor_rows += factor_table(R, seqs, lab, drive)
    for drive in ("noise", "std"):
        net = [per_seq_assoc[drive][s]["net_noise_minus_std"] for s in seqs]
        assoc["drive_" + drive]["per_sequence_net_noise_minus_std"] = paired(net, rng)
        assoc["drive_" + drive]["spearman_net_vs_dHOTA_noise_minus_std"] = spearman(
            np.array(net, float), np.array([te["gru_noise"][s]["HOTA"] - te["gru_std"][s]["HOTA"] for s in seqs]))
    prev = json.load(open(os.path.join(P, "assoc_diag", "summary.json")))["totals"]
    s = assoc["drive_std"]["std_vs_kalman"]
    assoc["check_std_vs_kalman_matches_previous_diag"] = (
        s["disagreements"] == prev["differing_track_decisions"] and s["std_correct_kalman_not"] == prev["gru_correct_kf_not"]
        and s["kalman_correct_std_not"] == prev["kf_correct_gru_not"] and s["neither_correct"] == prev["neither_correct"]
        and s["track_gt_unknown"] == prev["track_gt_unknown"])
    assoc["factor_cut_points"] = cuts

    # ---- write -------------------------------------------------------------------
    with open(os.path.join(O, "tracking_comparison.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method"] + TM + ["tracker_only_fps"])
        for k in ("ocsort", "gru_std", "gru_noise"):
            w.writerow([k] + [combined[k][m] for m in TM] + [fps[k]["tracker_only_fps"]])
    with open(os.path.join(O, "tracking_per_sequence.csv"), "w", newline="") as f:
        w = csv.writer(f)
        hdr = ["sequence"] + ["{}_{}".format(k, m) for k in ("ocsort", "gru_std", "gru_noise") for m in TM] + \
              ["d_noise_std_" + m for m in TM] + ["d_noise_ocsort_" + m for m in TM] + \
              ["assoc_net_noise_minus_std_drive_noise", "assoc_noise_vs_std_disagreements_drive_noise"]
        w.writerow(hdr)
        for s in seqs:
            w.writerow([s] + [te[k][s][m] for k in ("ocsort", "gru_std", "gru_noise") for m in TM] +
                       [te["gru_noise"][s][m] - te["gru_std"][s][m] for m in TM] +
                       [te["gru_noise"][s][m] - te["ocsort"][s][m] for m in TM] +
                       [per_seq_assoc["noise"][s]["net_noise_minus_std"], per_seq_assoc["noise"][s]["noise_vs_std_disagreements"]])
    with open(os.path.join(O, "association_factors.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(factor_rows[0].keys()))
        w.writeheader()
        w.writerows(factor_rows)
    json.dump({"association": assoc, "per_sequence": per_seq_assoc, "factors": factor_rows},
              open(os.path.join(O, "association_diagnostics.json"), "w"), indent=2)
    offline = json.load(open(os.path.join(O, "offline", "offline_summary.json")))
    summary = {"tracking_combined": combined, "fps": fps, "paired_sequence_stats": stats, "controls": controls,
               "gru_usage": use, "association": assoc,
               "offline": {"checks": offline["checks"], "overall_micro": offline["overall_micro"],
                           "overall_macro": offline["overall_macro"],
                           "paired_differences": {c: {k: {kk: v[kk] for kk in ("macro", "seq_bootstrap_95", "first_better_in")}
                                                      for k, v in d.items() if isinstance(v, dict) and "macro" in v}
                                                  for c, d in offline["paired_differences"].items()}}}
    json.dump(summary, open(os.path.join(O, "summary.json"), "w"), indent=2)
    print(json.dumps({k: {m: round(combined[k][m], 3) for m in TM} for k in combined}, indent=1))
    print(json.dumps({c: {m: {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in stats[c][m].items()}
                          for m in ("HOTA", "AssA", "IDF1", "IDSW")} for c in stats}, indent=1))
    print("fps", {k: round(v["tracker_only_fps"], 1) for k, v in fps.items()})
    print("controls", json.dumps(controls, indent=1)[:1500])
    print("usage", json.dumps(use, indent=1))
    print("assoc", json.dumps({k: v for k, v in assoc.items()}, indent=1))


if __name__ == "__main__":
    main()
