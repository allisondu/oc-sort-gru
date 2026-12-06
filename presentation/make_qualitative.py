"""Qualitative poster figure: a moment where OC-SORT switches a dancer's identity and the noise-augmented GRU
tracker keeps it. Tracker outputs are matched to ground truth per frame (Hungarian, IoU >= 0.5); an ID switch
for a ground-truth dancer is a change of matched tracker ID.

    ~/anaconda3/envs/ocsort/bin/python presentation/make_qualitative.py [sequence]
      -> presentation/figures{,_poster}/8_qualitative_<seq>.png (+ .pdf for the poster)
"""
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image
from scipy.optimize import linear_sum_assignment

plt.rcParams["font.family"] = "Helvetica"

ROOT = Path(__file__).resolve().parents[1]
SEQ = sys.argv[1] if len(sys.argv) > 1 else "dancetrack0010"
FAIL = "--fail" in sys.argv       # find a moment where the GRU switches and OC-SORT keeps the identity
VAL = ROOT / "datasets/dancetrack/val" / SEQ
RUNS = {"OC-SORT (Kalman)": ROOT / "YOLOX_outputs/eval_baseline_ocsort/eval_baseline_ocsort_val",
        "OC-SORT + noise-aug. GRU": ROOT / "YOLOX_outputs/eval_gru_noise_v1/eval_gru_noise_v1_val"}
WINDOW = 15            # GRU must hold the identity for this many frames either side


def load(path, gt=False):
    out = defaultdict(list)
    for line in open(path):
        v = line.strip().split(",")
        f, i, x, y, w, h = int(v[0]), int(float(v[1])), *map(float, v[2:6])
        if gt and (int(v[6]) == 0 or int(v[7]) != 1):
            continue
        out[f].append((i, np.array([x, y, x + w, y + h])))
    return out


def iou(a, b):
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter)


def matches(gt, trk):
    """{frame: {gt_id: trk_id}}"""
    m = {}
    for f, g in gt.items():
        t = trk.get(f, [])
        m[f] = {}
        if not t:
            continue
        s = iou(np.stack([b for _, b in g]), np.stack([b for _, b in t]))
        r, c = linear_sum_assignment(-s)
        for i, j in zip(r, c):
            if s[i, j] >= 0.5:
                m[f][g[i][0]] = t[j][0]
    return m


def switches(m):
    """[(frame, gt_id, old_trk, new_trk)]"""
    last, out = {}, []
    for f in sorted(m):
        for g, t in m[f].items():
            if g in last and last[g] != t:
                out.append((f, g, last[g], t))
            last[g] = t
    return out


gt = load(VAL / "gt/gt.txt", gt=True)
trk = {k: load(p / f"{SEQ}.txt") for k, p in RUNS.items()}
mt = {k: matches(gt, v) for k, v in trk.items()}
base_name, gru_name = list(RUNS)
if FAIL:                           # swap roles: the "switcher" is the GRU tracker
    base_name, gru_name = gru_name, base_name
sw_gru = switches(mt[gru_name])
cands = []
for f, g, a, b in switches(mt[base_name]):
    if any(gg == g and abs(ff - f) <= WINDOW for ff, gg, _, _ in sw_gru):
        continue
    # GRU must track g (matched) at both display frames
    if all(g in mt[gru_name].get(x, {}) for x in (f - 6, f + 6)) and g in mt[base_name].get(f - 6, {}):
        cands.append((f, g, a, b))
print(f"{SEQ}: OC-SORT switches {len(switches(mt[base_name]))}, GRU switches {len(sw_gru)}, "
      f"OC-SORT-only switches with clean GRU track: {len(cands)}")
if not cands:
    sys.exit("no candidate moment")
f, g, a, b = cands[len(cands) // 2]
frames = (f - 6, f + 6)
print("chosen frame", f, "gt id", g, "OC-SORT", a, "->", b)

# crop around the dancer of interest across both frames (with margin), keep 16:10-ish aspect
boxes = [bx for x in frames for gi, bx in gt[x] if gi == g]
x0, y0 = np.min([bx[:2] for bx in boxes], 0)
x1, y1 = np.max([bx[2:] for bx in boxes], 0)
img0 = Image.open(VAL / f"img1/{frames[0]:08d}.jpg")
W, H = img0.size
cx, cy, half_w = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, (y1 - y0) * 1.1) * 1.4
half_h = half_w * 0.62
crop = [max(0, cx - half_w), max(0, cy - half_h), min(W, cx + half_w), min(H, cy + half_h)]

for poster in (False, True):
    fig, axes = plt.subplots(2, 2, figsize=(13.33, 8.6 if not poster else 8.0))
    fig.subplots_adjust(left=0.2, right=0.99, top=0.84 if not poster else 0.95, bottom=0.03, wspace=0.03,
                        hspace=0.08)
    if not poster:
        fig.text(0.02, 0.975, "Failure case: the GRU tracker switches a dancer's identity; OC-SORT keeps it" if FAIL
                 else "Example: OC-SORT switches a dancer's identity; the GRU tracker keeps it",
                 fontsize=20, fontweight="bold", va="top")
        fig.text(0.02, 0.928, f"DanceTrack val {SEQ.replace('dancetrack', '')}, frames {frames[0]} and "
                 f"{frames[1]}; highlighted box = the same ground-truth dancer", fontsize=13, color="#52514E",
                 va="top")
    for r, name in enumerate(RUNS):
        for c, fr in enumerate(frames):
            ax = axes[r, c]
            im = Image.open(VAL / f"img1/{fr:08d}.jpg").crop(tuple(int(v) for v in crop))
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            tid = mt[name][fr].get(g)
            for i, bx in trk[name].get(fr, []):
                x, y = bx[0] - crop[0], bx[1] - crop[1]
                focus = i == tid
                col = "#EB6834" if focus else "white"
                ax.add_patch(Rectangle((x, y), bx[2] - bx[0], bx[3] - bx[1], fill=False, ec=col,
                                       lw=4 if focus else 1.5, alpha=1 if focus else 0.8))
                ax.text(x + 4, y + 4, f"ID {i}", color="white" if focus else "#111827", fontsize=16 if focus else 11,
                        fontweight="bold", va="top", clip_on=True,
                        bbox=dict(boxstyle="square,pad=0.2", fc=col, ec="none", alpha=1 if focus else 0.8))
            if r == 0:
                ax.set_title(("Before" if c == 0 else "After") + f"  (frame {fr})", fontsize=16, loc="left")
        same = mt[name][frames[0]].get(g) == mt[name][frames[1]].get(g)
        verdict = "identity kept" if same else "identity switched"
        axes[r, 0].text(-0.03, 0.5, f"{name.replace(' + ', chr(10) + '+ ')}\n\n{verdict}:\nID {mt[name][frames[0]].get(g)}, then "
                        f"ID {mt[name][frames[1]].get(g)}", transform=axes[r, 0].transAxes, ha="right",
                        va="center", fontsize=14, fontweight="bold", color="#1BAF7A" if same else "#C2410C")
    out = ROOT / "presentation" / ("figures_poster" if poster else "figures")
    out.mkdir(exist_ok=True)
    kw = dict(bbox_inches="tight", pad_inches=0.15) if poster else {}
    stem = f"{'9_failure' if FAIL else '8_qualitative'}_{SEQ}"
    fig.savefig(out / f"{stem}.png", dpi=300 if poster else 220, facecolor="white", **kw)
    if poster:
        fig.savefig(out / f"{stem}.pdf", facecolor="white", **kw)
    plt.close(fig)
    print("wrote", out / f"{stem}.png")
