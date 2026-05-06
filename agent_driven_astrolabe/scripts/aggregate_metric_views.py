from __future__ import annotations

import argparse
import math

from common import (
    PREDICTION_COLUMNS,
    error_score,
    group_rows,
    load_protocol,
    mean,
    natural_key,
    pearson,
    quantile,
    read_csv_rows,
    require_columns,
    signed_score,
    to_float,
    write_csv_rows,
)


METRIC_FIELDS = [
    "mae",
    "rmse",
    "mase",
    "pearson_r",
    "trend_direction_acc",
    "peak_f1",
    "volatility_similarity",
    "legacy_point_score",
    "proxy_utility_score",
    "astrolabe_min",
    "astrolabe_full",
]


def sign(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def trend_direction_accuracy(rows: list[dict]) -> float:
    hits = 0
    total = 0
    for _, window_rows in group_rows(rows, ["window_id"]).items():
        ordered = sorted(window_rows, key=natural_key)
        if len(ordered) < 2:
            continue
        truths = [to_float(row["y_true"]) for row in ordered]
        preds = [to_float(row["y_pred"]) for row in ordered]
        for idx in range(1, len(ordered)):
            hits += int(sign(truths[idx] - truths[idx - 1]) == sign(preds[idx] - preds[idx - 1]))
            total += 1
    if total == 0:
        return 1.0
    return hits / total


def peak_f1(y_true: list[float], y_pred: list[float], peak_quantile: float) -> float:
    threshold = quantile(y_true, peak_quantile)
    tp = fp = fn = 0
    for truth, pred in zip(y_true, y_pred):
        truth_peak = truth >= threshold
        pred_peak = pred >= threshold
        if truth_peak and pred_peak:
            tp += 1
        elif not truth_peak and pred_peak:
            fp += 1
        elif truth_peak and not pred_peak:
            fn += 1
    if tp == 0:
        return 0.0
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return 2 * precision * recall / max(precision + recall, 1e-12)


def volatility_similarity(y_true: list[float], y_pred: list[float]) -> float:
    true_mean = mean(y_true)
    pred_mean = mean(y_pred)
    true_std = math.sqrt(mean([(value - true_mean) ** 2 for value in y_true]))
    pred_std = math.sqrt(mean([(value - pred_mean) ** 2 for value in y_pred]))
    if true_std <= 1e-12 and pred_std <= 1e-12:
        return 1.0
    ratio = pred_std / max(true_std, 1e-12)
    return 1.0 / (1.0 + abs(ratio - 1.0))


def mase_denominator(rows: list[dict], *, allow_derived_mase: bool) -> float:
    explicit = [to_float(row.get("mase_denom"), 0.0) for row in rows if row.get("mase_denom")]
    explicit = [value for value in explicit if value > 1e-12]
    if explicit:
        return mean(explicit)
    if not allow_derived_mase:
        raise SystemExit(
            "Prediction rows must include a positive mase_denom column. "
            "Pass --allow-derived-mase only for toy/debug runs where deriving MASE from test truth is acceptable."
        )
    ordered = sorted(rows, key=natural_key)
    ordered_truth = [to_float(row["y_true"]) for row in ordered]
    diffs = [abs(ordered_truth[idx] - ordered_truth[idx - 1]) for idx in range(1, len(ordered_truth))]
    denom = mean(diffs, default=0.0)
    if denom <= 1e-12:
        denom = 1.0
    return denom


def compute_group_metrics(rows: list[dict], peak_quantile_value: float, *, allow_derived_mase: bool) -> dict:
    ordered = sorted(rows, key=natural_key)
    y_true = [to_float(row["y_true"]) for row in ordered]
    y_pred = [to_float(row["y_pred"]) for row in ordered]
    errors = [pred - truth for truth, pred in zip(y_true, y_pred)]
    abs_errors = [abs(value) for value in errors]
    squared_errors = [value * value for value in errors]

    mae = mean(abs_errors)
    rmse = math.sqrt(mean(squared_errors))
    mase = mae / mase_denominator(ordered, allow_derived_mase=allow_derived_mase)
    corr = pearson(y_true, y_pred)
    trend = trend_direction_accuracy(ordered)
    peak = peak_f1(y_true, y_pred, peak_quantile_value)
    vol = volatility_similarity(y_true, y_pred)

    legacy = mean([error_score(mae), error_score(rmse), error_score(mase)])
    proxy = mean([trend, peak, vol])
    astrolabe_min = mean([error_score(mae), error_score(rmse), signed_score(corr), trend])
    astrolabe_full = mean([error_score(mae), error_score(rmse), error_score(mase), signed_score(corr), trend, peak, vol])

    return {
        "mae": mae,
        "rmse": rmse,
        "mase": mase,
        "pearson_r": corr,
        "trend_direction_acc": trend,
        "peak_f1": peak,
        "volatility_similarity": vol,
        "legacy_point_score": legacy,
        "proxy_utility_score": proxy,
        "astrolabe_min": astrolabe_min,
        "astrolabe_full": astrolabe_full,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--allow-derived-mase",
        action="store_true",
        help="Allow deriving the MASE denominator from y_true when mase_denom is absent. Intended only for debug runs.",
    )
    args = parser.parse_args()

    protocol = load_protocol(args.config)
    rows = read_csv_rows(args.predictions)
    if not rows:
        raise SystemExit("Prediction file is empty.")
    require_columns(rows, PREDICTION_COLUMNS, args.predictions)

    run_key = protocol["grouping"]["run_key"]
    peak_quantile_value = float(protocol["metric_views"].get("peak_quantile", 0.8))
    out_rows = []
    for key, group in group_rows(rows, run_key).items():
        base = {column: value for column, value in zip(run_key, key)}
        metrics = compute_group_metrics(group, peak_quantile_value, allow_derived_mase=args.allow_derived_mase)
        base.update(metrics)
        base["n_points"] = len(group)
        out_rows.append(base)

    fieldnames = run_key + METRIC_FIELDS + ["n_points"]
    write_csv_rows(args.out, out_rows, fieldnames)


if __name__ == "__main__":
    main()
