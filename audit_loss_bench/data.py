from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .defaults import (
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_DATA_ROOT,
    DEFAULT_TEST_SIZE,
    DEFAULT_TEST_STRIDE,
    default_context_length_for,
    default_test_size_for,
    resolve_horizon,
)


TIMESTAMP_CANDIDATES = {"timestamp", "date", "datetime", "time", "ds"}


@dataclass
class DatasetBundle:
    dataset: str
    target: str
    horizon: int
    context_length: int
    scaling: str
    train_series_raw: np.ndarray
    full_series_raw: np.ndarray
    train_scale_mean: float
    train_scale_std: float
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    X_test_raw: np.ndarray
    y_test_raw: np.ndarray


def discover_dataset_path(data_root: str | Path, dataset: str) -> Path:
    base = Path(data_root)
    key = dataset.strip().lower().replace("-", "_")
    candidates = [
        base / f"{dataset}.csv",
        base / f"{key}.csv",
        base / dataset / "data.csv",
        base / key / "data.csv",
        base / dataset / f"{dataset}.csv",
        base / key / f"{key}.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find dataset '{dataset}' under {base}")


def load_dataset_frame(data_root: str | Path, dataset: str) -> pd.DataFrame:
    path = discover_dataset_path(data_root, dataset)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported dataset format: {path}")


def infer_target_column(frame: pd.DataFrame, target: str | None = None) -> str:
    if target:
        if target not in frame.columns:
            raise KeyError(f"Target column '{target}' not found")
        return target
    numeric = [col for col in frame.columns if pd.api.types.is_numeric_dtype(frame[col])]
    numeric = [col for col in numeric if col.lower() not in TIMESTAMP_CANDIDATES]
    if not numeric:
        raise ValueError("No numeric target column found")
    return numeric[-1]


def series_from_frame(frame: pd.DataFrame, target: str | None = None) -> tuple[np.ndarray, str]:
    target_name = infer_target_column(frame, target)
    values = frame[target_name].astype(float).to_numpy()
    if len(values) < DEFAULT_CONTEXT_LENGTH + 8:
        raise ValueError("Series is too short for the benchmark defaults")
    return values, target_name


def _scale_params(train_series: np.ndarray, full_series: np.ndarray, scaling: str) -> tuple[float, float]:
    source = full_series if scaling == "oracle_global" else train_series
    mean = float(np.mean(source))
    std = float(np.std(source))
    if not np.isfinite(std) or std <= 1e-8:
        std = 1.0
    return mean, std


def _make_windows(series: np.ndarray, context_length: int, horizon: int, stop: int | None = None, start: int = 0, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    end = len(series) if stop is None else stop
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    upper = end - context_length - horizon + 1
    for idx in range(start, max(start, upper), stride):
        xs.append(series[idx : idx + context_length])
        ys.append(series[idx + context_length : idx + context_length + horizon])
    if not xs:
        raise ValueError("No windows generated; adjust context length, horizon, or series length")
    return np.stack(xs), np.stack(ys)


def prepare_dataset(
    dataset: str,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    target: str | None = None,
    horizon: str | int = "canonical",
    context_length: int | None = None,
    scaling: str = "train_frozen",
    test_size: int | None = None,
    test_stride: int = DEFAULT_TEST_STRIDE,
) -> DatasetBundle:
    frame = load_dataset_frame(data_root, dataset)
    full_series, target_name = series_from_frame(frame, target)
    horizon_steps = resolve_horizon(horizon, dataset)
    context_steps = default_context_length_for(dataset) if context_length is None else context_length
    test_steps = default_test_size_for(dataset) if test_size is None else test_size
    if len(full_series) <= test_steps + context_steps + horizon_steps:
        test_steps = max(horizon_steps * 2, len(full_series) // 4)
    min_train_points = context_steps + horizon_steps + 1
    if len(full_series) - test_steps < min_train_points:
        test_steps = max(horizon_steps, len(full_series) - min_train_points)
    split_idx = len(full_series) - test_steps
    train_raw = full_series[:split_idx]
    mean, std = _scale_params(train_raw, full_series, scaling)
    scaled = (full_series - mean) / std
    train_scaled = scaled[:split_idx]

    X_train, y_train = _make_windows(train_scaled, context_steps, horizon_steps, stop=split_idx, stride=1)
    test_start = max(0, split_idx - context_steps)
    X_test, y_test = _make_windows(scaled, context_steps, horizon_steps, start=test_start, stride=max(1, test_stride))
    X_test_raw, y_test_raw = _make_windows(full_series, context_steps, horizon_steps, start=test_start, stride=max(1, test_stride))

    return DatasetBundle(
        dataset=dataset,
        target=target_name,
        horizon=horizon_steps,
        context_length=context_steps,
        scaling=scaling,
        train_series_raw=train_raw,
        full_series_raw=full_series,
        train_scale_mean=mean,
        train_scale_std=std,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        X_test_raw=X_test_raw,
        y_test_raw=y_test_raw,
    )


def summarize_dataset(dataset: str, data_root: str | Path = DEFAULT_DATA_ROOT, target: str | None = None) -> dict:
    frame = load_dataset_frame(data_root, dataset)
    series, target_name = series_from_frame(frame, target)
    return {
        "dataset": dataset,
        "rows": int(len(frame)),
        "target": target_name,
        "mean": float(np.mean(series)),
        "std": float(np.std(series)),
        "min": float(np.min(series)),
        "max": float(np.max(series)),
    }
