"""Non-learned predictors with the same interface as the networks:
predict(hist, dt, valid) -> (n, 4) cxcywh at frame offset 0.
"""
import numpy as np


class ConstantVelocity:
    """Velocity from the last two observations (per frame), extrapolated over the gap.
    Width and height are extrapolated the same way, as in the original standalone test."""
    name = "Const. velocity"

    def predict(self, hist, dt, valid):
        last, t_last = hist[:, -1], dt[:, -1]
        prev, t_prev = hist[:, -2], dt[:, -2]
        has2 = valid[:, -2]
        span = np.where(has2, t_last - t_prev, 1.0)
        v = np.where(has2[:, None], (last - prev) / span[:, None], 0.0)
        out = last + v * (-t_last)[:, None]
        out[:, 2:] = np.maximum(out[:, 2:], 1.0)
        return out


class ConstantPosition:
    name = "Const. position"

    def predict(self, hist, dt, valid):
        return hist[:, -1].copy()


class OCSortKF:
    """OC-SORT / SORT Kalman filter (state [cx, cy, s, r, vcx, vcy, vs]), run batched.

    Mirrors trackers/ocsort_tracker/ocsort.py::KalmanBoxTracker: the track starts at
    its oldest observation, then every frame is predict() + update(z or None), and the
    target frame is one more predict(). Missing frames are skipped (no update), so
    with gap-free histories this is exactly the tracker's filter. OC-SORT's ORU
    re-update after a gap is NOT reproduced (it only matters for gaps *inside* the
    history, never for the trailing gap being predicted).

    q_vel / q_pos / r_scale / p_vel scale the tracker's default noise settings, for
    the diagnosis script. Defaults are the tracker's values.
    """

    def __init__(self, q_vel=0.01, q_pos=1.0, r_scale=1.0, p_vel=1000.0, name=None, chunk=20000):
        F = np.eye(7); F[0, 4] = F[1, 5] = F[2, 6] = 1
        H = np.zeros((4, 7)); H[:, :4] = np.eye(4)
        R = np.eye(4); R[2:, 2:] *= 10.0; R *= r_scale
        P0 = np.eye(7); P0[4:, 4:] *= p_vel; P0 *= 10.0
        # tracker: Q = I; Q[-1,-1] *= 0.01; Q[4:,4:] *= 0.01  ->  diag(1,1,1,1, .01,.01,.0001)
        Q = np.diag([q_pos] * 4 + [q_vel, q_vel, q_vel * 0.01])
        self.F, self.H, self.R, self.P0, self.Q = F, H, R, P0, Q
        self.name = name or "KF (OC-SORT)"
        self.chunk = chunk

    def predict(self, hist, dt, valid):
        out = [self._run(hist[i:i + self.chunk], dt[i:i + self.chunk], valid[i:i + self.chunk])
               for i in range(0, len(hist), self.chunk)]
        return np.concatenate(out)

    def _run(self, hist, dt, valid):
        F, H, R, Q = self.F, self.H, self.R, self.Q
        n, K = valid.shape
        z = np.stack([hist[..., 0], hist[..., 1], hist[..., 2] * hist[..., 3],
                      hist[..., 2] / hist[..., 3].clip(1e-6)], -1)
        first = np.argmax(valid, 1)                          # oldest valid slot
        t0 = dt[np.arange(n), first].astype(int)             # its frame offset (negative)
        T = -t0.min()
        # observation per (sample, frame offset)
        zt = np.zeros((n, T + 1, 4)); has = np.zeros((n, T + 1), bool)
        r, c = np.nonzero(valid)
        idx = (dt[r, c].astype(int) + T)
        zt[r, idx] = z[r, c]; has[r, idx] = True

        x = np.zeros((n, 7)); P = np.repeat(self.P0[None], n, 0)
        started = np.zeros(n, bool)
        for k in range(T + 1):                               # frame offset k - T
            tau = k - T
            init = (t0 == tau)
            act = started & (tau > t0)
            if tau == 0:
                act = started
            if act.any():
                xa = x[act]
                bad = xa[:, 6] + xa[:, 2] <= 0
                xa[bad, 6] = 0.0
                x[act] = xa @ F.T
                P[act] = F @ P[act] @ F.T + Q
            if tau == 0:
                break
            if init.any():
                x[init] = 0.0
                x[init, :4] = zt[init, k]
                started |= init
            upd = act & has[:, k]
            if upd.any():
                Pu = P[upd]
                S = H @ Pu @ H.T + R
                G = Pu @ H.T @ np.linalg.inv(S)
                y = zt[upd, k] - x[upd] @ H.T
                x[upd] = x[upd] + np.einsum("nij,nj->ni", G, y)
                P[upd] = (np.eye(7) - G @ H) @ Pu
        s, rr = np.maximum(x[:, 2], 1e-6), np.maximum(x[:, 3], 1e-6)
        w = np.sqrt(s * rr)
        return np.stack([x[:, 0], x[:, 1], w, s / w], -1)
