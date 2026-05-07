from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def _mock_predict(context_batch: np.ndarray, horizon: int) -> np.ndarray:
    last = context_batch[:, -1:]
    return np.repeat(last, horizon, axis=1)


def _device_name() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _ensure_hf_cache() -> None:
    root = Path(__file__).resolve().parents[1]
    hf_home = Path(os.environ.get("HF_HOME", root / "artifacts" / "hf_cache"))
    hub_cache = Path(os.environ.get("HUGGINGFACE_HUB_CACHE", hf_home / "hub"))
    transformers_cache = Path(os.environ.get("TRANSFORMERS_CACHE", hf_home / "transformers"))
    for path in (hf_home, hub_cache, transformers_cache):
        path.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hub_cache))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(transformers_cache))


def _predict_timesfm(context_batch: np.ndarray, horizon: int) -> np.ndarray:
    _ensure_hf_cache()
    import timesfm

    repo_id = "google/timesfm-2.0-500m-pytorch"
    context_len = int(np.ceil(context_batch.shape[1] / 32.0) * 32)
    tfm = timesfm.TimesFm(
        hparams=timesfm.TimesFmHparams(
            backend=_device_name(),
            per_core_batch_size=max(1, min(16, len(context_batch))),
            horizon_len=horizon,
            context_len=context_len,
            num_layers=50,
            use_positional_embedding=False,
        ),
        checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id=repo_id),
    )
    point_forecast, _ = tfm.forecast(
        [np.asarray(series, dtype=np.float32) for series in context_batch],
        freq=[0] * len(context_batch),
    )
    return np.asarray(point_forecast, dtype=float)[:, :horizon]


def _predict_chronos2(context_batch: np.ndarray, horizon: int) -> np.ndarray:
    from chronos import Chronos2Pipeline

    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=_device_name())
    context_rows = []
    for sample_id, series in enumerate(context_batch):
        index = pd.date_range("2024-01-01", periods=len(series), freq="h")
        for timestamp, value in zip(index, series):
            context_rows.append({"id": sample_id, "timestamp": timestamp, "target": float(value)})
    context_df = pd.DataFrame(context_rows)
    pred_df = pipeline.predict_df(
        context_df,
        prediction_length=horizon,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column="id",
        timestamp_column="timestamp",
        target="target",
    )
    column = "predictions" if "predictions" in pred_df.columns else "0.5"
    ordered = pred_df.sort_values(["id", "timestamp"]).groupby("id")[column].apply(list)
    return np.stack([np.asarray(values[:horizon], dtype=float) for values in ordered])


def predict_with_tsfm(model_name: str, context_batch: np.ndarray, horizon: int, allow_mock_fallback: bool = False) -> np.ndarray:
    name = model_name.lower()
    if name == "timesfm":
        try:
            return _predict_timesfm(context_batch, horizon)
        except Exception as exc:
            if allow_mock_fallback:
                warnings.warn(f"timesfm adapter failed ({exc}); using mock fallback", stacklevel=2)
                return _mock_predict(context_batch, horizon)
            raise RuntimeError("timesfm inference failed; install/configure timesfm[torch] or pass --allow-mock-fallback") from exc
    if name == "chronos2":
        try:
            return _predict_chronos2(context_batch, horizon)
        except Exception as exc:
            if allow_mock_fallback:
                warnings.warn(f"chronos2 adapter failed ({exc}); using mock fallback", stacklevel=2)
                return _mock_predict(context_batch, horizon)
            raise RuntimeError("chronos2 inference failed; install chronos-forecasting or pass --allow-mock-fallback") from exc
    if allow_mock_fallback:
        warnings.warn(f"Unknown TSFM '{model_name}'; using mock fallback", stacklevel=2)
        return _mock_predict(context_batch, horizon)
    raise ValueError(f"Unsupported TSFM model: {model_name}")
