"""Shared predictor interface.

Every predictor (CV, KF, MLP, GRU) exposes
    predict(hist, dt, valid) -> (n, 4) cxcywh boxes at frame offset 0
where hist (n,K,4) are the last K observed boxes (oldest first, cxcywh), dt (n,K) their
frame offsets from the target (negative), valid (n,K) which slots are real.

For OC-SORT integration, use `history_from_ocsort` / `predict_ocsort_trackers`.
"""
import numpy as np
import torch

from . import data, nets


class MotionPredictor:
    """A trained MLP/GRU plus everything needed to use it (config + normalization)."""

    def __init__(self, model, cfg, stats, device="cpu"):
        self.model = model.to(device).eval()
        self.cfg, self.stats, self.device = cfg, stats, device
        self.K, self.mode = cfg["K"], cfg["mode"]
        self.name = cfg.get("name", cfg["arch"].upper())

    # ---- persistence ------------------------------------------------------ #
    def save(self, path):
        torch.save({"cfg": self.cfg, "stats": self.stats,
                    "state": self.model.state_dict()}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        cfg = ck["cfg"]
        m = nets.build(cfg["arch"], cfg["K"], data.n_features(cfg["mode"]),
                       data.n_outputs(cfg["mode"]), cfg.get("hidden"))
        m.load_state_dict(ck["state"])
        return cls(m, cfg, ck["stats"], device)

    # ---- inference -------------------------------------------------------- #
    def encode_x(self, hist, dt, valid):
        x = data.encode_hist(hist, dt, valid, self.mode)
        x = (x - self.stats["mu_x"]) / self.stats["sd_x"]
        x[~valid] = 0.0                       # padding stays exactly zero after normalizing
        return x

    @torch.no_grad()
    def predict(self, hist, dt, valid, batch=65536):
        hist, dt, valid = self._fit_k(hist, dt, valid)
        gaps = -dt[:, -1]
        outs = []
        for i in range(0, len(hist), batch):
            x = torch.tensor(self.encode_x(hist[i:i + batch], dt[i:i + batch], valid[i:i + batch]),
                             dtype=torch.float32, device=self.device)
            outs.append(self.model(x).cpu().numpy())
        y = np.concatenate(outs) * self.stats["sd_y"] + self.stats["mu_y"]
        return data.decode(hist, y, gaps, self.mode)

    def _fit_k(self, hist, dt, valid):
        """Accept histories with more or fewer than K slots (keeps the newest K)."""
        k = hist.shape[1]
        if k == self.K:
            return hist, dt, valid
        if k > self.K:
            return hist[:, -self.K:], dt[:, -self.K:], valid[:, -self.K:]
        pad = self.K - k
        z = lambda a: np.concatenate([np.zeros((a.shape[0], pad) + a.shape[2:], a.dtype), a], 1)
        return z(hist), z(dt), z(valid)


# --------------------------------------------------------------------------- #
# OC-SORT integration helpers
# --------------------------------------------------------------------------- #
def history_from_ocsort(trk, K):
    """Last K observations of an OC-SORT KalmanBoxTracker, relative to its current age.

    Call AFTER trk.predict() for the frame (predict() increments trk.age, and
    observations are stored as trk.observations[age] = [x1, y1, x2, y2, score]).
    """
    ages = sorted(trk.observations)[-K:]
    hist = np.zeros((K, 4)); dt = np.zeros(K); valid = np.zeros(K, bool)
    if ages:
        b = np.array([trk.observations[a][:4] for a in ages], np.float64)
        n = len(ages)
        hist[K - n:] = data.xyxy_to_cxcywh(b)
        dt[K - n:] = np.array(ages) - trk.age
        valid[K - n:] = True
    return hist, dt, valid


def predict_ocsort_trackers(predictor, trackers, kf_boxes, min_obs=2):
    """Batched learned prediction for all active OC-SORT tracks.

    kf_boxes : (n, 4+) xyxy boxes the trackers' own predict() returned this frame.
    Tracks with fewer than `min_obs` observations keep the KF box (fallback).
    Returns (n, 4) xyxy boxes to use for association.
    """
    out = np.asarray(kf_boxes, np.float64)[:, :4].copy()
    if len(trackers) == 0:
        return out
    H = [history_from_ocsort(t, predictor.K) for t in trackers]
    hist = np.stack([h[0] for h in H]); dt = np.stack([h[1] for h in H])
    valid = np.stack([h[2] for h in H])
    use = valid.sum(1) >= min_obs
    if use.any():
        out[use] = data.cxcywh_to_xyxy(predictor.predict(hist[use], dt[use], valid[use]))
    return out
