"""
Find, classify and compare ID switches of two tracking runs on sequences with
ground truth, e.g. baseline OC-SORT vs OC-SORT+GRU on DanceTrack val (Person C).

    python tools/find_id_switches.py --gt_root datasets/dancetrack/val \
        --run_a YOLOX_outputs/baseline/baseline_val --name_a ocsort \
        --run_b YOLOX_outputs/gru_noise/gru_noise_val --name_b gru \
        --out gru_runs/evaluations/idsw_ocsort_vs_gru \
        [--img_root datasets/dancetrack/val] [--num_examples 6] \
        [--trackeval_a baseline_results/trackeval/val_all/pedestrian_detailed.csv]

Inputs: <run>/<seq>.txt in MOT format (frame, id, x, y, w, h, ...), as written
by tools/run_ocsort_dance_local.py; <gt_root>/<seq>/gt/gt.txt. Sequences are
those present in both runs (or --seqs).

ID switches (exactly TrackEval's CLEAR IDSW)
-------------------------------------------
Each frame, GT boxes are matched to tracker boxes by Hungarian assignment on
IoU >= 0.5, with a +1000 bonus for keeping the pairing of the previous frame
(trackeval/metrics/clear.py). An ID switch is a matched GT whose tracker id
differs from the tracker id it was last matched to, any number of frames
earlier. GT rows with conf 0 are dropped (TrackEval's zero_marked); DanceTrack
has a single class, so there is no distractor filtering. Per-sequence totals
are checked against a TrackEval pedestrian_detailed.csv when one is given.

Per event (GT g at frame t, last matched at frame t0 to track P, now to N)
------------------------------------------------------------------------
frames_unmatched  t - t0 - 1: how long g went unmatched before the switch
                  (0 = switch between consecutive frames).
cause             swap      P is matched to another GT h at t and h's previous
                            track was N: the two identities were exchanged.
                  stolen    P is matched to another GT at t (P jumped to a
                            neighbour), without an exchange.
                  rebirth   N first appears after t0: g's track was lost and a
                            new track started (fragmentation-type switch).
                  takeover  otherwise: an older track N (previously on someone
                            else or a false positive) latched onto g.
max_overlap       max IoU between g's GT box and any other GT box over frames
                  t0..t (how close the crossing was); closest_gt = that GT.
motion            near_linear / mid / high_accel: tertile of g's mean
                  constant-velocity residual |c(k)-(2c(k-1)-c(k-2))|/h(k) over
                  the 10 GT frames ending at t0, i.e. the motion the tracker
                  saw before losing g. Cut points come from ALL GT boxes of the
                  evaluated sequences (same definition as the gap sweep's
                  motion_hist), so per-category rates per 1000 GT boxes are
                  comparable; short_history if fewer than 10 frames.

Comparing the runs
------------------
Events of run A and run B on the same (seq, GT id) are paired greedily when
their frames differ by <= --match_tol (default 10). Unpaired A events are
"fixed" by B, unpaired B events are "introduced" by B, paired ones are "both".

Outputs in --out: events.csv, summary.json, report.md, and examples/*.png:
for a few fixed and introduced switches, a 2-row strip (run A over run B) of
crops around the GT person at t0-3, t0, mid-gap, t and t+3. The GT person is
dashed black, the closest other GT dashed grey, the track that followed g at t0
blue and the track on g at t orange (other tracks thin grey). Without
--img_root the crops are drawn on a blank canvas.
"""
import argparse
import csv
import json
import os
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

MATCH_IOU = 0.5
CAUSES = ("swap", "stolen", "rebirth", "takeover")
MOTION = ("near_linear", "mid", "high_accel")
BLUE, ORANGE, GREY, TEXT = "#257de0", "#f47230", "#9c9c9c", "#191919"


# ----------------------------------------------------------------------------- io

def load_mot(path, is_gt=False):
    """{frame: (ids (n,), boxes (n, 4) xyxy)}. GT rows with conf == 0 are dropped."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return {}
    raw = np.loadtxt(path, delimiter=",", ndmin=2)
    if is_gt and raw.shape[1] > 6:
        raw = raw[raw[:, 6] != 0]
        if raw.shape[1] > 7 and np.any(raw[:, 7] != 1):
            raise ValueError("{}: GT classes other than 1 present; distractor handling not implemented".format(path))
    out = {}
    for f in np.unique(raw[:, 0]).astype(int):
        r = raw[raw[:, 0] == f]
        xyxy = np.c_[r[:, 2], r[:, 3], r[:, 2] + r[:, 4], r[:, 3] + r[:, 5]]
        out[int(f)] = (r[:, 1].astype(np.int64), xyxy)
    return out


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


# ----------------------------------------------------------------------------- CLEAR matching

def clear_match(gt, trk):
    """
    Replay TrackEval CLEAR matching. Returns (matches {frame: {gt_id: trk_id}},
    events [dict]) where events are the CLEAR ID switches in frame order.
    """
    eps = np.finfo("float").eps
    prev_tid, prev_step = {}, {}
    matches, events = {}, []
    last_frame = {}                                   # gt_id -> last matched frame
    for f in range(1, max(list(gt) + list(trk) + [0]) + 1):
        g_ids, g_box = gt.get(f, (np.zeros(0, np.int64), np.zeros((0, 4))))
        t_ids, t_box = trk.get(f, (np.zeros(0, np.int64), np.zeros((0, 4))))
        matches[f] = {}
        if len(g_ids) == 0 or len(t_ids) == 0:
            continue                                  # TrackEval keeps prev_timestep_tracker_id here
        sim = iou_matrix(g_box, t_box)
        cont = np.array([[prev_step.get(int(g)) == int(t) for t in t_ids] for g in g_ids])
        score = 1000 * cont + sim
        score[sim < MATCH_IOU - eps] = 0
        rows, cols = linear_sum_assignment(-score)
        ok = score[rows, cols] > eps
        rows, cols = rows[ok], cols[ok]
        for r, c in zip(rows, cols):
            g, t = int(g_ids[r]), int(t_ids[c])
            if g in prev_tid and prev_tid[g] != t:
                events.append({"frame": f, "gt_id": g, "prev_track": prev_tid[g], "new_track": t,
                               "last_match_frame": last_frame[g]})
            prev_tid[g] = t
            last_frame[g] = f
            matches[f][g] = t
        prev_step = dict(matches[f])
    return matches, events


# ----------------------------------------------------------------------------- context

def track_first_frames(trk):
    first = {}
    for f in sorted(trk):
        for t in trk[f][0]:
            first.setdefault(int(t), f)
    return first


def gt_tracks(gt):
    """{gt_id: {frame: xyxy}}"""
    out = defaultdict(dict)
    for f, (ids, boxes) in gt.items():
        for g, b in zip(ids, boxes):
            out[int(g)][f] = b
    return out


def motion_value(track, f, n=10):
    """Mean CV residual / height over the n consecutive GT frames ending at f (NaN if incomplete)."""
    if any((f - k) not in track for k in range(n)):
        return np.nan
    b = np.array([track[f - n + 1 + k] for k in range(n)])
    c = np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2]
    h = b[:, 3] - b[:, 1]
    acc = np.linalg.norm(c[2:] - (2 * c[1:-1] - c[:-2]), axis=1) / h[2:]
    return float(acc.mean())


def motion_population(gts):
    """All finite motion values over every GT box of every sequence -> tertile cut points + values."""
    vals = {}
    for s, gt in gts.items():
        for g, tr in gt_tracks(gt).items():
            for f in tr:
                v = motion_value(tr, f)
                if np.isfinite(v):
                    vals[(s, g, f)] = v
    v = np.array(list(vals.values()))
    q = np.quantile(v, [1 / 3, 2 / 3]) if len(v) else np.array([np.nan, np.nan])
    return vals, [float(q[0]), float(q[1])]


def motion_label(v, q):
    if not np.isfinite(v):
        return "short_history"
    return MOTION[0] if v < q[0] else (MOTION[1] if v < q[1] else MOTION[2])


def classify(ev, matches, first_frame):
    f, P, N, t0 = ev["frame"], ev["prev_track"], ev["new_track"], ev["last_match_frame"]
    on_other = [g for g, t in matches[f].items() if t == P and g != ev["gt_id"]]
    if on_other:
        h = on_other[0]
        # h's previous track: its most recent match before f
        hp = None
        for k in range(f - 1, 0, -1):
            if h in matches.get(k, {}):
                hp = matches[k][h]
                break
        return ("swap" if hp == N else "stolen"), h
    if first_frame.get(N, f) > t0:
        return "rebirth", None
    for k in range(f - 1, 0, -1):                      # who did N follow before?
        hs = [g for g, t in matches.get(k, {}).items() if t == N]
        if hs:
            return "takeover", hs[0]
    return "takeover", None


def enrich(ev, seq, gt, gtt, matches, first_frame, mvals, q):
    g, f, t0 = ev["gt_id"], ev["frame"], ev["last_match_frame"]
    ev["seq"] = seq
    ev["frames_unmatched"] = f - t0 - 1
    ev["gt_missing_in_gap"] = sum((k not in gtt[g]) for k in range(t0 + 1, f))
    ev["cause"], ev["other_gt"] = classify(ev, matches, first_frame)
    best, best_g = 0.0, None
    for k in range(t0, f + 1):
        if k not in gtt[g] or k not in gt:
            continue
        ids, boxes = gt[k]
        sel = ids != g
        if sel.any():
            o = iou_matrix(gtt[g][k][None], boxes[sel])[0]
            j = int(np.argmax(o))
            if o[j] > best:
                best, best_g = float(o[j]), int(ids[sel][j])
    ev["max_overlap"], ev["closest_gt"] = round(best, 4), best_g
    v = mvals.get((seq, g, t0), np.nan)
    ev["motion_value"] = None if not np.isfinite(v) else round(v, 5)
    ev["motion"] = motion_label(v, q)
    return ev


# ----------------------------------------------------------------------------- pairing runs

def pair_events(ev_a, ev_b, tol):
    """Greedy pairing on (seq, gt_id) by smallest frame difference <= tol. Sets status / paired_frame in place."""
    by_key = defaultdict(list)
    for i, e in enumerate(ev_b):
        by_key[(e["seq"], e["gt_id"])].append(i)
    cands = []
    for i, e in enumerate(ev_a):
        for j in by_key.get((e["seq"], e["gt_id"]), []):
            d = abs(e["frame"] - ev_b[j]["frame"])
            if d <= tol:
                cands.append((d, i, j))
    used_a, used_b = set(), set()
    for d, i, j in sorted(cands):
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        ev_a[i]["status"], ev_b[j]["status"] = "both", "both"
        ev_a[i]["paired_frame"], ev_b[j]["paired_frame"] = ev_b[j]["frame"], ev_a[i]["frame"]
    for i, e in enumerate(ev_a):
        if i not in used_a:
            e["status"], e["paired_frame"] = "fixed", None
    for j, e in enumerate(ev_b):
        if j not in used_b:
            e["status"], e["paired_frame"] = "introduced", None


# ----------------------------------------------------------------------------- figures

def pick_examples(events, status, k):
    """Up to k events of a status, round-robin over sequences, association errors and close crossings first."""
    pri = {"swap": 0, "stolen": 1, "takeover": 2, "rebirth": 3}
    pool = sorted([e for e in events if e["status"] == status],
                  key=lambda e: (pri[e["cause"]], -e["max_overlap"], e["seq"], e["frame"]))
    by_seq = defaultdict(list)
    for e in pool:
        by_seq[e["seq"]].append(e)
    out, seqs = [], sorted(by_seq, key=lambda s: pri[by_seq[s][0]["cause"]])
    while len(out) < k and any(by_seq.values()):
        for s in seqs:
            if by_seq[s] and len(out) < k:
                out.append(by_seq[s].pop(0))
    return out


def tracks_on(matches, g, frame, direction, limit=5):
    """Track matched to GT g at `frame`, else the nearest within `limit` frames in `direction` (-1/+1)."""
    for k in range(limit + 1):
        t = matches.get(frame + direction * k, {}).get(g)
        if t is not None:
            return t
    return None


def draw_example(ev, runs, gt, gtt, img_root, path, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    g, t0, f, seq = ev["gt_id"], ev["last_match_frame"], ev["frame"], ev["seq"]
    frames = [t0 - 3, t0] + ([(t0 + f) // 2] if f - t0 >= 3 else []) + [f, f + 3]
    frames = [k for k in dict.fromkeys(frames) if k in gt]
    other = ev["closest_gt"]
    # crop: union of the subject's (and closest GT's) boxes over the shown frames, plus margin
    bx = [gtt[g][k] for k in frames if k in gtt[g]] + [gtt[other][k] for k in frames if other in gtt and k in gtt[other]]
    bx = np.array(bx)
    x1, y1, x2, y2 = bx[:, 0].min(), bx[:, 1].min(), bx[:, 2].max(), bx[:, 3].max()
    mx, my = 0.35 * (x2 - x1) + 20, 0.2 * (y2 - y1) + 20
    crop = (x1 - mx, y1 - my, x2 + mx, y2 + my)

    fig, axes = plt.subplots(2, len(frames), figsize=(2.6 * len(frames), 6.8), squeeze=False)
    for r, (name, (trk, matches)) in enumerate(zip(names, runs)):
        before = tracks_on(matches, g, t0, -1)
        after = tracks_on(matches, g, f, +1)
        for c, k in enumerate(frames):
            ax = axes[r][c]
            img = None
            if img_root:
                p = os.path.join(img_root, seq, "img1", "{:08d}.jpg".format(k))
                if os.path.isfile(p):
                    img = plt.imread(p)
            if img is not None:
                ax.imshow(img)
            else:
                ax.set_facecolor("#f2f2f2")
            for gid, box, col in ((other, gtt.get(other, {}).get(k), GREY), (g, gtt[g].get(k), "black")):
                if box is not None:
                    ax.add_patch(Rectangle(box[:2], box[2] - box[0], box[3] - box[1], fill=False, ec=col,
                                           ls="--", lw=1.6))
            ids, boxes = trk.get(k, (np.zeros(0, np.int64), np.zeros((0, 4))))
            for t, b in zip(ids, boxes):
                t = int(t)
                if b[2] < crop[0] or b[0] > crop[2] or b[3] < crop[1] or b[1] > crop[3]:
                    continue
                col = BLUE if t == before else (ORANGE if t == after else GREY)
                lw = 2.4 if col != GREY else 0.9
                ax.add_patch(Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec=col, lw=lw))
                if col != GREY:
                    ax.text(b[0] + 3, b[1] + 3, "T{}".format(t), color="white", fontsize=8, va="top",
                            bbox=dict(fc=col, ec="none", pad=1.2))
            ax.set_xlim(crop[0], crop[2])
            ax.set_ylim(crop[3], crop[1])
            ax.set_xticks([])
            ax.set_yticks([])
            tag = matches.get(k, {}).get(g)
            ax.set_title("frame {}{}\nGT {} -> {}".format(k, "  (t0)" if k == t0 else ("  (switch)" if k == f else ""),
                                                        g, "T{}".format(tag) if tag is not None else "unmatched"),
                         fontsize=8.5, color=TEXT)
            if c == 0:
                ax.set_ylabel(name, fontsize=10, color=TEXT)
    fig.suptitle("{} GT {}: {} in {} ({}), {} frames unmatched, max GT overlap {:.2f}, motion {}".format(
        seq, g, ev["cause"], names[0] if ev["run"] == names[0] else names[1], ev["status"], ev["frames_unmatched"],
        ev["max_overlap"], ev["motion"]), fontsize=10, x=0.01, ha="left", color=TEXT)
    fig.text(0.01, 0.005, "dashed black = GT person, dashed grey = closest other GT, blue = track on the person "
             "at t0, orange = track on the person at the switch" + ("" if img_root else "  (no images: blank canvas)"),
             fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.subplots_adjust(hspace=0.32)
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- main

def load_trackeval_idsw(path):
    if not path:
        return None
    return {r["seq"]: int(float(r["IDSW"])) for r in csv.DictReader(open(path)) if r["seq"] != "COMBINED"}


def analyse(gt_root, run_a, run_b, names, out, seqs=None, img_root=None, num_examples=6, match_tol=10,
            trackeval=(None, None)):
    if seqs is None:
        sa = {f[:-4] for f in os.listdir(run_a) if f.endswith(".txt")}
        sb = {f[:-4] for f in os.listdir(run_b) if f.endswith(".txt")}
        seqs = sorted(sa & sb)
        if sa ^ sb:
            print("warning: sequences in only one run are skipped: {}".format(sorted(sa ^ sb)))
    if not seqs:
        raise SystemExit("no common sequences")
    gts = {s: load_mot(os.path.join(gt_root, s, "gt", "gt.txt"), is_gt=True) for s in seqs}
    missing = [s for s in seqs if not gts[s]]
    if missing:
        raise SystemExit("no GT for {}".format(missing))
    mvals, q = motion_population(gts)
    pop = Counter((s, motion_label(v, q)) for (s, _, _), v in mvals.items())
    n_boxes = {s: sum(len(v[0]) for v in gts[s].values()) for s in seqs}
    for s in seqs:
        pop[(s, "short_history")] = n_boxes[s] - sum(pop[(s, m)] for m in MOTION)

    runs, all_events = {}, {}
    for name, root in zip(names, (run_a, run_b)):
        evs = []
        runs[name] = {}
        for s in seqs:
            trk = load_mot(os.path.join(root, s + ".txt"))
            matches, e = clear_match(gts[s], trk)
            gtt, first = gt_tracks(gts[s]), track_first_frames(trk)
            for ev in e:
                ev["run"] = name
                evs.append(enrich(ev, s, gts[s], gtt, matches, first, mvals, q))
            runs[name][s] = (trk, matches)
        all_events[name] = evs
    pair_events(all_events[names[0]], all_events[names[1]], match_tol)

    os.makedirs(out, exist_ok=True)
    cols = ["run", "status", "seq", "frame", "gt_id", "prev_track", "new_track", "last_match_frame",
            "frames_unmatched", "gt_missing_in_gap", "cause", "other_gt", "max_overlap", "closest_gt",
            "motion", "motion_value", "paired_frame"]
    rows = all_events[names[0]] + all_events[names[1]]
    with open(os.path.join(out, "events.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda e: (e["seq"], e["frame"], e["run"])))

    def counts(evs, key):
        return dict(sorted(Counter(e[key] for e in evs).items()))

    te = {n: load_trackeval_idsw(p) for n, p in zip(names, trackeval)}
    summary = {"names": names, "runs": {names[0]: os.path.abspath(run_a), names[1]: os.path.abspath(run_b)},
               "gt_root": os.path.abspath(gt_root), "sequences": seqs, "match_tol": match_tol,
               "motion_cut_points": q, "gt_boxes": n_boxes, "per_run": {}, "per_sequence": {}}
    for n in names:
        evs = all_events[n]
        per_motion = {}
        for m in MOTION + ("short_history",):
            k = sum(1 for e in evs if e["motion"] == m)
            p = sum(pop[(s, m)] for s in seqs)
            per_motion[m] = {"idsw": k, "gt_boxes": p, "per_1000_boxes": round(1000.0 * k / p, 3) if p else None}
        summary["per_run"][n] = {
            "idsw": len(evs), "by_cause": counts(evs, "cause"), "by_motion": per_motion,
            "by_status": counts(evs, "status"),
            "after_gap_frac": round(float(np.mean([e["frames_unmatched"] > 0 for e in evs])), 4) if evs else None,
            "median_frames_unmatched": float(np.median([e["frames_unmatched"] for e in evs])) if evs else None,
            "trackeval_check": None}
        if te[n]:
            mine = Counter(e["seq"] for e in evs)
            bad = {s: (mine.get(s, 0), te[n][s]) for s in seqs if s in te[n] and mine.get(s, 0) != te[n][s]}
            summary["per_run"][n]["trackeval_check"] = "match" if not bad else {"mismatch (ours, trackeval)": bad}
    for s in seqs:
        a = [e for e in all_events[names[0]] if e["seq"] == s]
        b = [e for e in all_events[names[1]] if e["seq"] == s]
        summary["per_sequence"][s] = {names[0]: len(a), names[1]: len(b),
                                      "fixed": sum(e["status"] == "fixed" for e in a),
                                      "introduced": sum(e["status"] == "introduced" for e in b),
                                      "both": sum(e["status"] == "both" for e in a)}

    examples = []
    ex_dir = os.path.join(out, "examples")
    if num_examples > 0:
        os.makedirs(ex_dir, exist_ok=True)
        for status, evs in (("fixed", all_events[names[0]]), ("introduced", all_events[names[1]])):
            for e in pick_examples(evs, status, num_examples):
                fn = "{}_{}_gt{}_f{}_{}.png".format(status, e["seq"], e["gt_id"], e["frame"], e["cause"])
                gtt = gt_tracks(gts[e["seq"]])
                draw_example(e, [runs[n][e["seq"]] for n in names], gts[e["seq"]], gtt, img_root,
                             os.path.join(ex_dir, fn), names)
                examples.append(dict(file="examples/" + fn, **{k: e[k] for k in cols if k in e}))
    summary["examples"] = examples
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    write_report(os.path.join(out, "report.md"), summary)
    return summary, all_events


def write_report(path, S):
    a, b = S["names"]
    pa, pb = S["per_run"][a], S["per_run"][b]
    L = ["# ID switches: {} vs {}".format(a, b), "",
         "CLEAR ID switches (TrackEval rule) on {} sequences. Events on the same GT id within {} frames are "
         "paired; `fixed` = only in {}, `introduced` = only in {}.".format(len(S["sequences"]), S["match_tol"], a, b),
         "", "| | {} | {} |".format(a, b), "|---|---|---|",
         "| ID switches | {} | {} |".format(pa["idsw"], pb["idsw"]),
         "| TrackEval check | {} | {} |".format(_chk(pa), _chk(pb)),
         "| after >= 1 unmatched frame | {} | {} |".format(pa["after_gap_frac"], pb["after_gap_frac"]),
         "| median frames unmatched | {} | {} |".format(pa["median_frames_unmatched"], pb["median_frames_unmatched"])]
    for c in CAUSES:
        L.append("| cause: {} | {} | {} |".format(c, pa["by_cause"].get(c, 0), pb["by_cause"].get(c, 0)))
    L.append("| fixed by {} / introduced by {} / in both | {} | {} / {} |".format(
        b, b, pa["by_status"].get("fixed", 0), pb["by_status"].get("introduced", 0), pb["by_status"].get("both", 0)))
    L += ["", "## Rate by motion before the loss (per 1000 GT boxes; tertile cut points {})".format(
        [round(x, 4) for x in S["motion_cut_points"]]), "",
          "| motion | GT boxes | {} | {} |".format(a, b), "|---|---|---|---|"]
    for m in MOTION + ("short_history",):
        L.append("| {} | {} | {} ({}) | {} ({}) |".format(m, pa["by_motion"][m]["gt_boxes"],
                                                         pa["by_motion"][m]["per_1000_boxes"], pa["by_motion"][m]["idsw"],
                                                         pb["by_motion"][m]["per_1000_boxes"], pb["by_motion"][m]["idsw"]))
    L += ["", "## Per sequence", "", "| sequence | {} | {} | fixed | introduced | both |".format(a, b),
          "|---|---|---|---|---|---|"]
    for s, r in S["per_sequence"].items():
        L.append("| {} | {} | {} | {} | {} | {} |".format(s, r[a], r[b], r["fixed"], r["introduced"], r["both"]))
    if S["examples"]:
        L += ["", "## Examples", ""]
        for e in S["examples"]:
            L.append("- [{}]({}): {} GT {} frame {}, {} ({} frames unmatched, overlap {:.2f}, {})".format(
                e["status"], e["file"], e["seq"], e["gt_id"], e["frame"], e["cause"], e["frames_unmatched"],
                e["max_overlap"], e["motion"]))
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


def _chk(p):
    c = p["trackeval_check"]
    return "n/a" if c is None else ("matches" if c == "match" else "MISMATCH (see summary.json)")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Find, classify and compare ID switches of two tracking runs.")
    ap.add_argument("--gt_root", required=True, help="<gt_root>/<seq>/gt/gt.txt")
    ap.add_argument("--run_a", required=True, help="folder of <seq>.txt (reference, e.g. baseline OC-SORT)")
    ap.add_argument("--run_b", required=True, help="folder of <seq>.txt (e.g. OC-SORT+GRU)")
    ap.add_argument("--name_a", default="ocsort")
    ap.add_argument("--name_b", default="gru")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seqs", nargs="*", default=None)
    ap.add_argument("--img_root", default=None, help="<img_root>/<seq>/img1/%%08d.jpg for example figures")
    ap.add_argument("--num_examples", type=int, default=6, help="per status (fixed / introduced)")
    ap.add_argument("--match_tol", type=int, default=10)
    ap.add_argument("--trackeval_a", default=None, help="TrackEval pedestrian_detailed.csv of run A (count check)")
    ap.add_argument("--trackeval_b", default=None)
    args = ap.parse_args(argv)
    if args.name_a == args.name_b:
        raise SystemExit("--name_a and --name_b must differ")
    S, _ = analyse(args.gt_root, args.run_a, args.run_b, [args.name_a, args.name_b], args.out, args.seqs,
                   args.img_root, args.num_examples, args.match_tol, (args.trackeval_a, args.trackeval_b))
    a, b = S["names"]
    print("{}: {} IDSW, {}: {} IDSW | fixed {} introduced {} | -> {}".format(
        a, S["per_run"][a]["idsw"], b, S["per_run"][b]["idsw"], S["per_run"][a]["by_status"].get("fixed", 0),
        S["per_run"][b]["by_status"].get("introduced", 0), args.out))


if __name__ == "__main__":
    main()
