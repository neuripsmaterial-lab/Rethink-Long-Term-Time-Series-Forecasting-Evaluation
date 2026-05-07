from __future__ import annotations

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y_true - y_pred))))


def mase(y_true: np.ndarray, y_pred: np.ndarray, train_history: np.ndarray) -> float:
    if len(train_history) < 2:
        return mae(y_true, y_pred)
    denom = np.mean(np.abs(np.diff(train_history)))
    if not np.isfinite(denom) or denom <= 1e-8:
        denom = 1.0
    return mae(y_true, y_pred) / denom


def pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true = np.ravel(y_true)
    pred = np.ravel(y_pred)
    if np.std(true) <= 1e-8 or np.std(pred) <= 1e-8:
        return 0.0
    return float(np.corrcoef(true, pred)[0, 1])


def trend_direction_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.shape[-1] < 2:
        return 1.0
    true_diff = np.sign(np.diff(y_true, axis=-1))
    pred_diff = np.sign(np.diff(y_pred, axis=-1))
    return float(np.mean(true_diff == pred_diff))


def peak_f1(y_true: np.ndarray, y_pred: np.ndarray, quantile: float = 0.8) -> float:
    threshold = np.quantile(y_true, quantile)
    true_peak = y_true >= threshold
    pred_peak = y_pred >= threshold
    tp = float(np.logical_and(true_peak, pred_peak).sum())
    fp = float(np.logical_and(~true_peak, pred_peak).sum())
    fn = float(np.logical_and(true_peak, ~pred_peak).sum())
    if tp == 0.0:
        return 0.0
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    return float(2 * precision * recall / (precision + recall + 1e-8))


def volatility_similarity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    std_true = float(np.std(y_true))
    std_pred = float(np.std(y_pred))
    if std_true <= 1e-8 and std_pred <= 1e-8:
        return 1.0
    ratio = std_pred / max(std_true, 1e-8)
    return float(1.0 / (1.0 + abs(ratio - 1.0)))


def _error_score(value: float) -> float:
    return 1.0 / (1.0 + max(0.0, value))


def _signed_score(value: float) -> float:
    return max(0.0, min(1.0, 0.5 * (value + 1.0)))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, train_history: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    history = np.asarray(train_history, dtype=float)

    metric_mae = mae(y_true, y_pred)
    metric_rmse = rmse(y_true, y_pred)
    metric_mase = mase(y_true, y_pred, history)
    metric_corr = pearson_r(y_true, y_pred)
    metric_trend = trend_direction_acc(y_true, y_pred)
    metric_peak = peak_f1(y_true, y_pred)
    metric_vol = volatility_similarity(y_true, y_pred)

    legacy_point_score = np.mean([_error_score(metric_mae), _error_score(metric_rmse), _error_score(metric_mase)])
    proxy_utility_score = np.mean([metric_trend, metric_peak, metric_vol])
    astrolabe_min = np.mean(
        [
            _error_score(metric_mae),
            _error_score(metric_rmse),
            _signed_score(metric_corr),
            metric_trend,
        ]
    )
    astrolabe_full = np.mean(
        [
            _error_score(metric_mae),
            _error_score(metric_rmse),
            _error_score(metric_mase),
            _signed_score(metric_corr),
            metric_trend,
            metric_peak,
            metric_vol,
        ]
    )

    return {
        "mae": metric_mae,
        "rmse": metric_rmse,
        "mase": metric_mase,
        "pearson_r": metric_corr,
        "trend_direction_acc": metric_trend,
        "peak_f1": metric_peak,
        "volatility_similarity": metric_vol,
        "legacy_point_score": float(legacy_point_score),
        "proxy_utility_score": float(proxy_utility_score),
        "astrolabe_min": float(astrolabe_min),
        "astrolabe_full": float(astrolabe_full),
    }


def view_scores(metrics: dict[str, float]) -> dict[str, float]:
    return {
        "legacy_pointwise": metrics["legacy_point_score"],
        "astrolabe_min": metrics["astrolabe_min"],
        "astrolabe_full": metrics["astrolabe_full"],
        "proxy_utility": metrics["proxy_utility_score"],
    }


def anchor_column(anchor: str) -> str:
    mapping = {
        "mae": "mae",
        "rmse": "rmse",
        "pearson_r": "pearson_r",
        "headline_score": "astrolabe_full",
        "headline_astrolabe_score": "astrolabe_full",
    }
    return mapping.get(anchor, anchor)
