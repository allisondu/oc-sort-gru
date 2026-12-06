"""DanceTrack ground-truth loading and history sampling for motion prediction.

A "history" is the last K *observed* boxes of a track before a target frame,
plus how many frames before the target each was seen. This one format covers:
  * one-step prediction  (last observation 1 frame ago, no gaps)
  * occlusion gaps       (last observation g frames ago)
  * detector dropouts    (missing frames inside the history)
  * young tracks         (fewer than K observations; padded, valid=False)

Arrays are oldest-first. Slot K-1 always holds the most recent observation
(the "anchor"). Boxes are [cx, cy, w, h] in pixels.
"""
from pathlib import Path

import numpy as np

T_SCALE = 10.0  # frame offsets are divided by this before going into a network


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_tracks(gt_dir, min_len=3):
    """Continuous (no missing frame) GT segments, each an array (T, 4) of cxcywh."""
    tracks = []
    files = sorted(Path(gt_dir).glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"no gt .txt files in {gt_dir}")
    for f in files:
        a = np.loadtxt(f, delimiter=",", ndmin=2)
        for tid in np.unique(a[:, 1]):
            t = a[a[:, 1] == tid]
            t = t[np.argsort(t[:, 0])]
            breaks = np.where(np.diff(t[:, 0]) != 1)[0] + 1
            for seg in np.split(t, breaks):
                if len(seg) >= min_len:
                    x, y = seg[:, 2], seg[:, 3]
                    w, h = np.maximum(seg[:, 4], 1), np.maximum(seg[:, 5], 1)
                    tracks.append(np.stack([x + w / 2, y + h / 2, w, h], 1))
    return tracks


class TrackBank:
    """All segments concatenated, so samples can be drawn with vectorized indexing."""

    def __init__(self, tracks):
        self.boxes = np.concatenate(tracks).astype(np.float64)
        starts = np.cumsum([0] + [len(t) for t in tracks[:-1]])
        self.seg_start = np.repeat(starts, [len(t) for t in tracks])
        self.pos = np.arange(len(self.boxes)) - self.seg_start  # index within segment

    def __len__(self):
        return len(self.boxes)

    def targets_with_history(self, n_prior, stride=1):
        """Global indices of frames that have at least n_prior earlier frames in their segment."""
        return np.where(self.pos >= n_prior)[0][::stride]

    def accel(self, targets):
        """|c_t - 2c_{t-1} + c_{t-2}| / h_{t-1}: how non-linear the true motion is at the target."""
        b = self.boxes
        a = b[targets, :2] - 2 * b[targets - 1, :2] + b[targets - 2, :2]
        return np.linalg.norm(a, axis=1) / b[targets - 1, 3]


# --------------------------------------------------------------------------- #
# Sampling histories
# --------------------------------------------------------------------------- #
def sample_histories(bank, targets, gaps, K, rng=None, drop_p=0.0, trunc_p=0.0,
                     min_obs=1, lookback=None, noise=0.0):
    """Build histories for the given target frames.

    targets : (n,) global indices into bank.boxes (the frame to predict)
    gaps    : (n,) frames between the last observation and the target (>= 1).
              Clipped so the anchor stays inside the segment.
    drop_p  : chance each non-anchor frame in the lookback is missing (detector dropout)
    trunc_p : chance a sample is a "young track" with only min_obs..K observations
    noise   : relative box jitter (sigma as a fraction of w/h) applied to history
              boxes only, to mimic detector noise. Targets stay clean.

    Returns hist (n,K,4), dt (n,K) [negative frame offsets to target], valid (n,K) bool,
    target (n,4), gaps (n,) as actually used.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    targets = np.asarray(targets)
    n = len(targets)
    gaps = np.minimum(np.broadcast_to(np.asarray(gaps), (n,)), bank.pos[targets]).astype(int)
    assert (gaps >= 1).all(), "every target needs at least one earlier frame"
    M = lookback or (3 * K if drop_p > 0 else K)

    anchor = targets - gaps
    j = np.arange(M)
    cand = anchor[:, None] - j[None, :]                    # newest first
    avail = cand >= bank.seg_start[targets][:, None]
    keep = avail.copy()
    if drop_p > 0:
        keep &= rng.random((n, M)) >= drop_p
        keep[:, 0] = True                                  # anchor always observed
    lim = np.full(n, K)
    if trunc_p > 0:
        young = rng.random(n) < trunc_p
        lim[young] = rng.integers(min_obs, K + 1, young.sum())
    rank = np.cumsum(keep, 1)
    sel = keep & (rank <= lim[:, None])

    hist = np.zeros((n, K, 4))
    dt = np.zeros((n, K))
    valid = np.zeros((n, K), bool)
    r, c = np.nonzero(sel)
    s = K - rank[r, c]                                     # oldest-first slot
    hist[r, s] = bank.boxes[cand[r, c]]
    dt[r, s] = -(gaps[r] + c)
    valid[r, s] = True

    if noise > 0:
        e = rng.standard_normal((n, K, 4)) * noise
        hist[..., 0] += e[..., 0] * hist[..., 2]
        hist[..., 1] += e[..., 1] * hist[..., 3]
        hist[..., 2] *= np.exp(e[..., 2])
        hist[..., 3] *= np.exp(e[..., 3])
        hist[~valid] = 0.0
    return hist, dt, valid, bank.boxes[targets], gaps


def train_gaps(n, rng, occ_p=0.0, max_gap=30):
    """Mostly 1-frame-ahead; with probability occ_p a gap uniform in [2, max_gap]."""
    g = np.ones(n, int)
    occ = rng.random(n) < occ_p
    g[occ] = rng.integers(2, max_gap + 1, occ.sum())
    return g


# --------------------------------------------------------------------------- #
# Encoding (anchor-relative, scale-invariant)
# --------------------------------------------------------------------------- #
def n_features(mode):
    return 6 if mode == "box" else 4


def n_outputs(mode):
    return 4 if mode == "box" else 2


def encode_hist(hist, dt, valid, mode="box"):
    """Per-slot features relative to the anchor (most recent observation).

    box mode    : [dx/w_a, dy/h_a, log w/w_a, log h/h_a, dt/T, valid]
    center mode : [dx/w_a, dy/h_a, dt/T, valid]
    """
    a = hist[:, -1]
    f = [(hist[..., 0] - a[:, None, 0]) / a[:, None, 2],
         (hist[..., 1] - a[:, None, 1]) / a[:, None, 3]]
    if mode == "box":
        with np.errstate(divide="ignore", invalid="ignore"):
            f += [np.log(hist[..., 2] / a[:, None, 2]), np.log(hist[..., 3] / a[:, None, 3])]
    f += [dt / T_SCALE, valid.astype(np.float64)]
    x = np.stack(f, -1)
    x[~valid] = 0.0
    return x


def encode_target(hist, tgt, gaps, mode="box"):
    """Target relative to the anchor, divided by the gap (average change per frame)."""
    a = hist[:, -1]
    g = gaps.astype(np.float64)
    y = [(tgt[:, 0] - a[:, 0]) / a[:, 2] / g, (tgt[:, 1] - a[:, 1]) / a[:, 3] / g]
    if mode == "box":
        y += [np.log(tgt[:, 2] / a[:, 2]) / g, np.log(tgt[:, 3] / a[:, 3]) / g]
    return np.stack(y, -1)


def decode(hist, out, gaps, mode="box"):
    """Inverse of encode_target -> boxes (n,4) cxcywh. Center mode keeps the anchor's w,h."""
    a = hist[:, -1]
    g = gaps.astype(np.float64)
    cx = a[:, 0] + out[:, 0] * g * a[:, 2]
    cy = a[:, 1] + out[:, 1] * g * a[:, 3]
    if mode == "box":
        w = a[:, 2] * np.exp(out[:, 2] * g)
        h = a[:, 3] * np.exp(out[:, 3] * g)
    else:
        w, h = a[:, 2], a[:, 3]
    return np.stack([cx, cy, w, h], -1)


# --------------------------------------------------------------------------- #
# Box helpers
# --------------------------------------------------------------------------- #
def xyxy_to_cxcywh(b):
    b = np.asarray(b, np.float64)
    w, h = b[..., 2] - b[..., 0], b[..., 3] - b[..., 1]
    return np.stack([b[..., 0] + w / 2, b[..., 1] + h / 2, w, h], -1)


def cxcywh_to_xyxy(b):
    b = np.asarray(b, np.float64)
    return np.stack([b[..., 0] - b[..., 2] / 2, b[..., 1] - b[..., 3] / 2,
                     b[..., 0] + b[..., 2] / 2, b[..., 1] + b[..., 3] / 2], -1)


def iou_cxcywh(a, b):
    a, b = cxcywh_to_xyxy(a), cxcywh_to_xyxy(b)
    iw = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    inter = iw * ih
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a) + area(b) - inter)
