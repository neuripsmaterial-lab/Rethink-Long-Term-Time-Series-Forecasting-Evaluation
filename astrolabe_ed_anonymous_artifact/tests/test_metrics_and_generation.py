from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from audit_loss_bench.data import load_dataset_config, series_from_frame
from audit_loss_bench.metrics import compute_metrics
from audit_loss_bench.models import fit_predict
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


def test_seasonal_naive_matches_released_baseline_policy() -> None:
    X_test = np.arange(1, 49, dtype=float)[None, :]
    pred = fit_predict(
        "seasonal_naive",
        X_train=np.empty((1, 48)),
        y_train=np.empty((1, 30)),
        X_test=X_test,
        dataset="etth1",
        horizon=30,
        context_length=48,
    )
    expected = np.repeat(25.0, 30)
    assert np.array_equal(pred[0], expected)


def test_series_from_frame_reads_configured_target(tmp_path) -> None:
    config_path = tmp_path / "datasets.yaml"
    config_path.write_text(
        "compact_panel:\n"
        "  demo:\n"
        "    frequency: hourly\n"
        "    horizon: 24\n"
        "    seasonality: 24\n"
        "    target_column: demand\n"
        "    target_column_policy: explicit_or_configured_target_else_warn_last_numeric\n",
        encoding="utf-8",
    )
    frame = pd.DataFrame({"load": np.arange(80, dtype=float), "demand": np.arange(80, dtype=float) + 100.0})
    series, target = series_from_frame(frame, dataset="demo", config_path=config_path)
    assert target == "demand"
    assert series[0] == 100.0


def test_series_from_frame_warns_on_last_numeric_fallback() -> None:
    frame = pd.DataFrame({"first": np.arange(80, dtype=float), "last": np.arange(80, dtype=float) + 10.0})
    with pytest.warns(UserWarning, match="Falling back to last numeric target column 'last'"):
        series, target = series_from_frame(frame, dataset="unknown_dataset")
    assert target == "last"
    assert series[0] == 10.0


def test_series_from_frame_warns_when_configured_target_is_missing(tmp_path) -> None:
    config_path = tmp_path / "datasets.yaml"
    config_path.write_text(
        "compact_panel:\n"
        "  demo:\n"
        "    frequency: hourly\n"
        "    horizon: 24\n"
        "    seasonality: 24\n"
        "    target_column: missing_target\n"
        "    target_column_policy: explicit_or_configured_target_else_warn_last_numeric\n",
        encoding="utf-8",
    )
    frame = pd.DataFrame({"first": np.arange(80, dtype=float), "last": np.arange(80, dtype=float) + 10.0})
    with pytest.warns(UserWarning, match="Configured target column 'missing_target'.*falling back"):
        series, target = series_from_frame(frame, dataset="demo", config_path=config_path)
    assert target == "last"
    assert series[0] == 10.0


def test_dataset_config_lists_compact_panel_semantics() -> None:
    config = load_dataset_config()
    for dataset in ["etth1", "ettm1", "weather", "electricity", "traffic", "exchange"]:
        assert dataset in config
        assert {"frequency", "horizon", "seasonality", "target_column_policy"}.issubset(config[dataset])
