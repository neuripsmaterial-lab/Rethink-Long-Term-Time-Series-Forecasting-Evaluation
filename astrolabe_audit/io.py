from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_prediction_windows(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(path)
    required = {"y_true", "y_pred"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Prediction file is missing required columns: {sorted(missing)}")

    if {"sample_id", "horizon_idx"}.issubset(frame.columns):
        ordered = frame.sort_values(["sample_id", "horizon_idx"])
        true_rows: list[np.ndarray] = []
        pred_rows: list[np.ndarray] = []
        for _, group in ordered.groupby("sample_id", sort=False):
            true_rows.append(group["y_true"].to_numpy(dtype=float))
            pred_rows.append(group["y_pred"].to_numpy(dtype=float))
        return np.vstack(true_rows), np.vstack(pred_rows)

    return frame["y_true"].to_numpy(dtype=float)[None, :], frame["y_pred"].to_numpy(dtype=float)[None, :]


def load_history(path: str | Path | None, fallback_true: np.ndarray) -> np.ndarray:
    if path is None:
        return np.ravel(fallback_true)
    frame = pd.read_csv(path)
    numeric = [col for col in frame.columns if pd.api.types.is_numeric_dtype(frame[col])]
    if not numeric:
        raise ValueError("History file must contain at least one numeric column")
    preferred = "y_train" if "y_train" in numeric else numeric[-1]
    return frame[preferred].to_numpy(dtype=float)


def write_metric_outputs(metrics: dict[str, float], output_dir: str | Path, label: str | None = None) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    row = dict(metrics)
    if label is not None:
        row = {"label": label, **row}
    pd.DataFrame([row]).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame([{"metric_name": key, "metric_value": value} for key, value in metrics.items()]).to_csv(
        out / "metrics_long.csv", index=False
    )
