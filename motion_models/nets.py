"""MLP and GRU motion predictors. Both take encoded histories (n, K, F) and output
the normalized per-frame offset of the target box from the anchor (n, 2 or 4)."""
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, K, n_in, n_out, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(K * n_in, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_out))

    def forward(self, x):
        return self.net(x)


class GRU(nn.Module):
    """Runs over the K slots oldest -> newest. Padding slots (valid=0) are all-zero
    inputs at the start of the sequence, so the GRU sees them before any real data."""

    def __init__(self, K, n_in, n_out, hidden=64):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_out)

    def forward(self, x):
        o, _ = self.gru(x)
        return self.out(o[:, -1])


ARCHS = {"mlp": MLP, "gru": GRU}


def build(arch, K, n_in, n_out, hidden=None):
    kw = {} if hidden is None else {"hidden": hidden}
    return ARCHS[arch](K, n_in, n_out, **kw)
