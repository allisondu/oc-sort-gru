"""Summarise seed-replication tracking runs (DanceTrack val, TrackEval) against OC-SORT.

    python tools/summarize_seeds.py   -> gru_runs/evaluations/seed_replication/{summary.json,seeds.csv,report.md}

Variants are the folders under gru_runs/seeds_mac (noise, standard, partial, ...), each with seed*/trackeval/.
Tests:
  * across seeds: one-sample t-test of the 5 pooled-HOTA values against OC-SORT's (training-seed variability)
  * across sequences: per-sequence HOTA averaged over seeds minus OC-SORT, sign-flip permutation test
    (100,000 draws) -- the per-sequence spread with training-seed noise averaged out
  * paired variants (same seeds): per-seed difference in pooled HOTA
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ROOT / "gru_runs/seeds_mac"
BASE = ROOT / "gru_runs/evaluations/tracking_standard_v1_val/trackeval_eval_baseline_ocsort"
OUT = ROOT / "gru_runs/evaluations/seed_replication"
METRICS = ["HOTA", "AssA", "DetA", "IDF1", "MOTA", "IDSW", "Frag"]
NAMES = {"standard": "Standard GRU", "noise": "Noise-augmented GRU", "partial": "Partial-history GRU (noise)",
         "partial_k10": "Partial-trained GRU, full-history tracks only (K=10)",
         "mlp_noise": "Noise-augmented MLP", "mlp_partial": "Partial-history MLP (noise)",
         "mlp_partial_k10": "Partial-trained MLP, full-history tracks only (K=10)"}


def pooled(d):
    lines = (d / "pedestrian_summary.txt").read_text().splitlines()
    return dict(zip(lines[0].split(), map(float, lines[1].split())))


def per_seq(d):
    out = {}
    for r in csv.DictReader(open(d / "pedestrian_detailed.csv")):
        if r["seq"] != "COMBINED":
            out[r["seq"]] = float(r["HOTA___AUC"]) * (100 if float(r["HOTA___AUC"]) <= 1 else 1)
    return out


def signflip(x, n=100_000, seed=0):
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    s = rng.choice([-1, 1], size=(n, len(x)))
    return float((np.abs((s * x).mean(1)) >= abs(x.mean()) - 1e-12).mean())


base, base_seq = pooled(BASE), per_seq(BASE)
runs = {}
for v in sorted(p.name for p in SEEDS.iterdir() if p.is_dir()):
    rs = {}
    for d in sorted(SEEDS.glob(f"{v}/seed*/trackeval")):
        if (d / "pedestrian_summary.txt").exists():
            rs[int(d.parent.name[4:])] = (pooled(d), per_seq(d))
    if rs:
        runs[v] = rs

summary = {"ocsort": {m: base[m] for m in METRICS}, "variants": {}}
rows = []
for v, rs in runs.items():
    seeds = sorted(rs)
    vals = {m: np.array([rs[s][0][m] for s in seeds]) for m in METRICS}
    t = stats.ttest_1samp(vals["HOTA"], base["HOTA"]) if len(seeds) > 1 else None
    seqs = sorted(base_seq)
    seq_mean = np.array([np.mean([rs[s][1][q] for s in seeds]) for q in seqs])
    dseq = seq_mean - np.array([base_seq[q] for q in seqs])
    summary["variants"][v] = {
        "name": NAMES.get(v, v), "seeds": seeds,
        "per_seed": {str(s): {m: rs[s][0][m] for m in METRICS} for s in seeds},
        "mean": {m: float(vals[m].mean()) for m in METRICS},
        "std": {m: float(vals[m].std(ddof=1)) if len(seeds) > 1 else 0.0 for m in METRICS},
        "min_HOTA": float(vals["HOTA"].min()), "max_HOTA": float(vals["HOTA"].max()),
        "seeds_above_ocsort_HOTA": int((vals["HOTA"] > base["HOTA"]).sum()),
        "ttest_vs_ocsort_HOTA_p": float(t.pvalue) if t is not None else None,
        "seed_avg_per_sequence": {"mean_dHOTA": float(dseq.mean()), "better": int((dseq > 0).sum()),
                                  "worse": int((dseq < 0).sum()), "signflip_p": signflip(dseq)},
    }
    for s in seeds:
        rows.append({"variant": v, "seed": s, **{m: rs[s][0][m] for m in METRICS}})

# paired comparisons on shared seeds
pairs = {}
for a, b in (("noise", "standard"), ("partial", "noise"), ("partial", "standard"), ("partial_k10", "noise"),
             ("partial_k10", "partial"), ("mlp_noise", "noise"), ("mlp_partial", "partial"),
             ("mlp_partial_k10", "partial_k10")):
    if a in runs and b in runs:
        sh = sorted(set(runs[a]) & set(runs[b]))
        if len(sh) > 1:
            d = np.array([runs[a][s][0]["HOTA"] - runs[b][s][0]["HOTA"] for s in sh])
            pairs[f"{a}_minus_{b}"] = {"seeds": sh, "dHOTA": d.tolist(), "mean": float(d.mean()),
                                       "std": float(d.std(ddof=1)), "positive": int((d > 0).sum()),
                                       "paired_t_p": float(stats.ttest_1samp(d, 0).pvalue)}
summary["paired"] = pairs

OUT.mkdir(parents=True, exist_ok=True)
json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
with open(OUT / "seeds.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["variant", "seed"] + METRICS)
    w.writeheader()
    w.writerows(rows)

L = ["# Seed replication: DanceTrack val tracking", "",
     "Each GRU variant trained with 5 seeds (identical settings otherwise), tracked on all 25 DanceTrack val "
     "sequences with the same cached YOLOX detections and OC-SORT settings, scored with the same TrackEval script. "
     "Seed-0 models reproduce the original Great Lakes checkpoints' tracking results exactly.", "",
     "| method | seeds | HOTA mean ± sd | min–max | seeds > OC-SORT | AssA | IDF1 | IDSW | t-test vs OC-SORT (p) |",
     "|---|---|---|---|---|---|---|---|---|",
     f"| OC-SORT | – | {base['HOTA']:.2f} | – | – | {base['AssA']:.2f} | {base['IDF1']:.2f} | {base['IDSW']:.0f} | – |"]
for v, s in summary["variants"].items():
    m, sd = s["mean"], s["std"]
    L.append(f"| {s['name']} | {len(s['seeds'])} | {m['HOTA']:.2f} ± {sd['HOTA']:.2f} | {s['min_HOTA']:.2f}–"
             f"{s['max_HOTA']:.2f} | {s['seeds_above_ocsort_HOTA']}/{len(s['seeds'])} | {m['AssA']:.2f} ± "
             f"{sd['AssA']:.2f} | {m['IDF1']:.2f} ± {sd['IDF1']:.2f} | {m['IDSW']:.0f} ± {sd['IDSW']:.0f} | "
             + (f"{s['ttest_vs_ocsort_HOTA_p']:.3f} |" if s["ttest_vs_ocsort_HOTA_p"] is not None else "– |"))
L += ["", "**Per sequence, seed-averaged** (HOTA averaged over seeds for each sequence, minus OC-SORT):", "",
      "| method | mean ΔHOTA | sequences better / worse | sign-flip p |", "|---|---|---|---|"]
for v, s in summary["variants"].items():
    q = s["seed_avg_per_sequence"]
    L.append(f"| {s['name']} | {q['mean_dHOTA']:+.2f} | {q['better']} / {q['worse']} | {q['signflip_p']:.3f} |")
if pairs:
    L += ["", "**Paired by seed** (same seed, pooled HOTA difference):", "",
          "| comparison | mean ΔHOTA ± sd | seeds positive | paired t-test p |", "|---|---|---|---|"]
    for k, p in pairs.items():
        L.append(f"| {k.replace('_minus_', ' − ')} | {p['mean']:+.2f} ± {p['std']:.2f} | {p['positive']}/"
                 f"{len(p['seeds'])} | {p['paired_t_p']:.3f} |")
L += ["", "Per-seed values: `seeds.csv`; everything: `summary.json`."]
(OUT / "report.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
