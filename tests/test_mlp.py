"""
Tests for the MLP motion-model baseline. Uses the tiny real-data training path if
datasets_gru is present (as the other training tests do).

    python tests/test_mlp.py
"""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gru_motion import GRUBoxPredictor, GRUMotionModel, MLPMotionModel, build_model, encode_windows, load_checkpoint
from gru_motion.data import SamplingSpec
from gru_motion.model import GRUCheckpointError, save_checkpoint
from trackers.ocsort_gru import OCSortGRU

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA = os.path.join(ROOT, "datasets_gru", "dancetrack_gt")


def _windows(B=7, L=10, seed=0, partial=False):
    rng = np.random.default_rng(seed)
    boxes = np.zeros((B, L, 4))
    boxes[..., 0] = 500 + np.cumsum(rng.normal(0, 5, (B, L)), 1)
    boxes[..., 1] = 400 + np.cumsum(rng.normal(0, 5, (B, L)), 1)
    boxes[..., 2] = 120 * np.exp(rng.normal(0, .03, (B, L)))
    boxes[..., 3] = 300 * np.exp(rng.normal(0, .03, (B, L)))
    mask = np.ones((B, L))
    if partial:
        mask[:, :4] = (rng.random((B, 4)) > .5)
    boxes[mask == 0] = 0
    return boxes, mask


def test_build_model_dispatch_and_legacy_config():
    assert isinstance(build_model({"hidden_size": 64, "num_layers": 1, "dropout": 0.0}), GRUMotionModel)
    m = build_model({"arch": "mlp", "hidden_size": 96, "num_layers": 2, "dropout": 0.0, "history_len": 10})
    assert isinstance(m, MLPMotionModel)
    assert "arch" not in GRUMotionModel().config            # GRU checkpoints keep their exact config
    try:
        build_model({"arch": "transformer"})
        raise AssertionError("unknown arch accepted")
    except GRUCheckpointError:
        pass


def test_mlp_shapes_param_count_and_masking():
    torch.manual_seed(0)
    m = MLPMotionModel(hidden_size=96, num_layers=2, history_len=10).eval()
    n = sum(p.numel() for p in m.parameters())
    assert n == 50 * 96 + 96 + 96 * 96 + 96 + 96 * 4 + 4    # 14,596: size-matched to the GRU (13,908)
    boxes, mask = _windows(partial=True)
    feats, _ = encode_windows(boxes, mask)
    out = m(torch.from_numpy(feats))
    assert out.shape == (7, 4) and torch.isfinite(out).all()
    # missing slots are exactly zero after standardisation, whatever the normalisation stats
    m.set_normalization([1, 2, 3, 4], [2, 2, 2, 2], [0, 0, 0, 0], [1, 1, 1, 1])
    x = m._standardise(torch.from_numpy(feats))
    assert torch.all(x[torch.from_numpy(mask) == 0] == 0)
    try:                                                    # wrong history length is rejected
        m(torch.zeros(2, 5, 5))
        raise AssertionError("wrong window length accepted")
    except ValueError:
        pass


def test_mlp_checkpoint_roundtrip_and_predictor():
    torch.manual_seed(1)
    m = MLPMotionModel()
    spec = SamplingSpec.make("partial", 10)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "mlp.pt")
        save_checkpoint(p, m, spec.training_conditions(), {"epochs": 1, "num_train_windows": 1, "note": "fixture"})
        m2, meta = load_checkpoint(p)
        assert isinstance(m2, MLPMotionModel) and meta["model_config"]["arch"] == "mlp"
        assert meta["inference_support"]["min_valid_obs"] == 3
        boxes, mask = _windows(partial=True)
        feats, _ = encode_windows(boxes, mask)
        with torch.no_grad():
            assert torch.equal(m.eval()(torch.from_numpy(feats)), m2(torch.from_numpy(feats)))
        pred = GRUBoxPredictor.from_checkpoint(p)
        xy = pred.predict_xyxy(boxes, mask)
        assert xy.shape == (7, 4) and np.all(np.isfinite(xy)) and np.all(xy[:, 2:] > xy[:, :2])


def test_existing_gru_checkpoint_loads_unchanged():
    p = os.path.join(ROOT, "gru_runs/noise_augmented/standard_v1_seed0_a40/best.pt")
    if not os.path.exists(p):
        print("  (skipped: checkpoint not present)")
        return
    m, meta = load_checkpoint(p)
    assert isinstance(m, GRUMotionModel) and "arch" not in meta["model_config"]
    assert meta["sha256"].startswith("af0ae943")


def test_mlp_in_tracker_end_to_end():
    torch.manual_seed(2)
    spec = SamplingSpec.make("standard", 10)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "mlp.pt")
        save_checkpoint(p, MLPMotionModel(), spec.training_conditions(),
                        {"epochs": 1, "num_train_windows": 1, "note": "fixture"})
        trk = OCSortGRU(det_thresh=0.6, predictor=GRUBoxPredictor.from_checkpoint(p))
        rng = np.random.default_rng(0)
        for t in range(60):
            dets = [[200 + 300 * k + 2 * t - 50, 300 - 120, 200 + 300 * k + 2 * t + 50, 300 + 120, .95]
                    for k in range(3) if rng.random() > .1]
            trk.update(np.array(dets) if dets else np.empty((0, 5)), (1080, 1920), (1080, 1920))
        s = trk.stats
        assert s["gru_used"] > 0 and s["fallback_insufficient_history"] > 0     # MLP used, Kalman fallback kept
        assert s["track_predictions"] == sum(v for k, v in s.items() if k != "track_predictions")


def test_tiny_mlp_training_run():
    if not os.path.isdir(os.path.join(_DATA, "train")):
        print("  (skipped: datasets_gru not present)")
        return
    import gru_motion.train as T
    with tempfile.TemporaryDirectory() as d:
        T.main(["--data_root", _DATA, "--seqs", "dancetrack0001", "dancetrack0002", "dancetrack0006",
                "--holdout_seqs", "dancetrack0006", "--training_mode", "standard", "--max_windows", "300",
                "--epochs", "2", "--batch_size", "64", "--seed", "0", "--arch", "mlp", "--hidden_size", "96",
                "--num_layers", "2", "--out_dir", d])
        m, meta = load_checkpoint(os.path.join(d, "best.pt"))
        assert isinstance(m, MLPMotionModel) and meta["train_info"]["epochs"] >= 1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
