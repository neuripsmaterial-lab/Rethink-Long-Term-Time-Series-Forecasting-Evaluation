from __future__ import annotations

import numpy as np

from audit_loss_bench.metrics import compute_metrics
from audit_loss_bench.synthetic import apply_distortion, generate_regime


def test_metrics_prefer_clean_signal() -> None:
    y_true = generate_regime("smooth_seasonal", length=128, seed=0)
    clean = y_true.copy()
    distorted = apply_distortion(y_true, "lag", 1.0)
    clean_metrics = compute_metrics(y_true, clean, y_true[:64])
    distorted_metrics = compute_metrics(y_true, distorted, y_true[:64])
    assert clean_metrics["astrolabe_full"] >= distorted_metrics["astrolabe_full"]
    assert clean_metrics["mae"] <= distorted_metrics["mae"]


def test_distortion_changes_signal() -> None:
    y_true = generate_regime("bursty_event_heavy", length=64, seed=0)
    y_pred = apply_distortion(y_true, "noise_burst", 1.0)
    assert not np.allclose(y_true, y_pred)
