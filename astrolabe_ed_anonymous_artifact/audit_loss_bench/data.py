from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from .defaults import (
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_DATA_ROOT,
    DEFAULT_TEST_SIZE,
    DEFAULT_TEST_STRIDE,
    default_context_length_for,
    default_test_size_for,
    normalize_dataset_name,
    resolve_horizon,
)


TIMESTAMP_CANDIDATES = {"timestamp", "date", "datetime", "time", "ds"}
DEFAULT_DATASET_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "datasets.yaml"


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


def _parse_scalar(value: str) -> object:
    value = value.strip()
    if value in {"", "null", "None", "~"}:
        return None
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _parse_simple_yaml_mapping(text: str) -> dict:
    root: dict[str, object] = {}
    section: dict[str, object] | None = None
    current: dict[str, object] | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip() or ":" not in line:
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        key, raw_value = line.strip().split(":", 1)
        key = key.strip().strip('"').strip("'")
        raw_value = raw_value.strip()
        if indent == 0:
            if raw_value:
                root[key] = _parse_scalar(raw_value)
                section = None
            else:
                section = {}
                root[key] = section
            current = None
        elif indent == 2 and section is not None:
            if raw_value:
                section[key] = _parse_scalar(raw_value)
                current = None
            else:
                current = {}
                section[key] = current
        elif indent >= 4 and current is not None:
            current[key] = _parse_scalar(raw_value)
    return root


@lru_cache(maxsize=8)
def _load_dataset_config_cached(config_path: str) -> dict[str, dict]:
    path = Path(config_path)
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text) or {}
    except ModuleNotFoundError:
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError:
            loaded = _parse_simple_yaml_mapping(text)
    if not isinstance(loaded, dict):
        return {}
    datasets = loaded.get("compact_panel", loaded.get("datasets", loaded))
    if not isinstance(datasets, dict):
        return {}
    return {
        normalize_dataset_name(str(name)): dict(config)
        for name, config in datasets.items()
        if isinstance(config, dict)
    }


def load_dataset_config(config_path: str | Path | None = None) -> dict[str, dict]:
    path = DEFAULT_DATASET_CONFIG if config_path is None else Path(config_path)
    return _load_dataset_config_cached(str(path))


def dataset_target_config(dataset: str, config_path: str | Path | None = None) -> dict:
    return load_dataset_config(config_path).get(normalize_dataset_name(dataset), {})


def _configured_target_column(dataset: str | None, config_path: str | Path | None = None) -> str | None:
    if not dataset:
        return None
    config = dataset_target_config(dataset, config_path)
    candidate = config.get("target_column")
    if candidate is None:
        return None
    target = str(candidate).strip()
    return target or None


def infer_target_column(
    frame: pd.DataFrame,
    target: str | None = None,
    dataset: str | None = None,
    config_path: str | Path | None = None,
) -> str:
    if target:
        if target not in frame.columns:
            raise KeyError(f"Target column '{target}' not found")
        return target
    configured = _configured_target_column(dataset, config_path)
    if configured:
        if configured in frame.columns:
            return configured
    numeric = [col for col in frame.columns if pd.api.types.is_numeric_dtype(frame[col])]
    numeric = [col for col in numeric if col.lower() not in TIMESTAMP_CANDIDATES]
    if not numeric:
        raise ValueError("No numeric target column found")
    fallback = numeric[-1]
    if configured:
        warning = (
            f"Configured target column '{configured}' for dataset '{dataset}' was not found; "
            f"falling back to last numeric target column '{fallback}'. "
            "Pass target=... or update configs/datasets.yaml for full reruns."
        )
    else:
        warning = (
            "Falling back to last numeric target column "
            f"'{fallback}'. Pass target=... or set target_column in configs/datasets.yaml for full reruns."
        )
    warnings.warn(
        warning,
        UserWarning,
        stacklevel=2,
    )
    return fallback


def series_from_frame(
    frame: pd.DataFrame,
    target: str | None = None,
    dataset: str | None = None,
    config_path: str | Path | None = None,
) -> tuple[np.ndarray, str]:
    target_name = infer_target_column(frame, target, dataset=dataset, config_path=config_path)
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
    full_series, target_name = series_from_frame(frame, target, dataset=dataset)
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
    series, target_name = series_from_frame(frame, target, dataset=dataset)
    return {
        "dataset": dataset,
        "rows": int(len(frame)),
        "target": target_name,
        "mean": float(np.mean(series)),
        "std": float(np.std(series)),
        "min": float(np.min(series)),
        "max": float(np.max(series)),
    }
