#!/usr/bin/env python3
"""Compute metric-view stability from a prediction CSV."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from common import (
    ScriptError,
    die,
    ensure_dir,
    format_float,
    mean,
    parse_csv_list,
    read_csv_dicts,
    require_columns,
    stable_row_sort,
    to_float,
    write_csv_dicts,
    write_text,
)


DEFAULT_VIEWS = ["mae", "rmse", "legacy_point_score", "astrolabe_min", "astrolabe_full"]
LOWER_IS_BETTER = {"mae", "rmse", "abs_bias"}
HIGHER_IS_BETTER = {"pearson_r", "trend_direction_acc", "volatility_similarity"}
PRIMITIVE_METRICS = ["mae", "rmse", "abs_bias", "pearson_r", "trend_direction_acc", "volatility_similarity"]
EPS = 1e-12


def sign(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    x_ss = sum((x - x_mean) ** 2 for x in xs)
    y_ss = sum((y - y_mean) ** 2 for y in ys)
    if x_ss <= EPS or y_ss <= EPS:
        return None
    return numerator / math.sqrt(x_ss * y_ss)


def population_std(values: list[float]) -> float | None:
    if not values:
        return None
    avg = sum(values) / len(values)
    return math.sqrt(sum((value - avg) ** 2 for value in values) / len(values))


def compute_prediction_metrics(y_true: list[float], y_pred: list[float]) -> dict[str, float | None]:
    if not y_true or len(y_true) != len(y_pred):
        raise ScriptError("prediction group is empty or has mismatched truth/prediction lengths")
    errors = [pred - true for true, pred in zip(y_true, y_pred)]
    mae = sum(abs(error) for error in errors) / len(errors)
    rmse = math.sqrt(sum(error * error for error in errors) / len(errors))
    bias = sum(errors) / len(errors)
    corr = pearson(y_true, y_pred)

    direction_acc: float | None = None
    if len(y_true) >= 2:
        matches = 0
        total = 0
        for idx in range(1, len(y_true)):
            truth_step = sign(y_true[idx] - y_true[idx - 1])
            pred_step = sign(y_pred[idx] - y_pred[idx - 1])
            if truth_step == 0 and pred_step == 0:
                matches += 1
                total += 1
            elif truth_step != 0:
                matches += 1 if truth_step == pred_step else 0
                total += 1
        direction_acc = matches / total if total else None

    truth_std = population_std(y_true)
    pred_std = population_std(y_pred)
    volatility_similarity: float | None
    if truth_std is None or pred_std is None:
        volatility_similarity = None
    elif truth_std <= EPS:
        volatility_similarity = 1.0 if pred_std <= EPS else 0.0
    else:
        volatility_similarity = max(0.0, 1.0 - abs(pred_std - truth_std) / (truth_std + EPS))

    return {
        "n_predictions": float(len(y_true)),
        "mae": mae,
        "rmse": rmse,
        "abs_bias": abs(bias),
        "pearson_r": corr,
        "trend_direction_acc": direction_acc,
        "volatility_similarity": volatility_similarity,
    }


def normalize_metric(values: dict[str, float | None], *, lower_is_better: bool) -> dict[str, float | None]:
    clean = {key: value for key, value in values.items() if value is not None and math.isfinite(value)}
    if not clean:
        return {key: None for key in values}
    min_value = min(clean.values())
    max_value = max(clean.values())
    if abs(max_value - min_value) <= EPS:
        return {key: (1.0 if key in clean else None) for key in values}
    out: dict[str, float | None] = {}
    for key, value in values.items():
        if value is None or not math.isfinite(value):
            out[key] = None
        elif lower_is_better:
            out[key] = (max_value - value) / (max_value - min_value)
        else:
            out[key] = (value - min_value) / (max_value - min_value)
    return out


def build_metric_rows(
    rows: list[dict[str, str]],
    *,
    fieldnames: list[str],
    cell_cols: list[str],
    model_col: str,
    truth_col: str,
    pred_col: str,
) -> list[dict[str, Any]]:
    require_columns(fieldnames, [*cell_cols, model_col, truth_col, pred_col], "predictions CSV")

    grouped: dict[tuple[str, ...], tuple[list[float], list[float]]] = {}
    buffers: dict[tuple[str, ...], dict[str, list[float]]] = defaultdict(lambda: {"truth": [], "pred": []})
    for row in rows:
        key = tuple(str(row.get(col, "")) for col in [*cell_cols, model_col])
        y_true = to_float(row.get(truth_col), column=truth_col)
        y_pred = to_float(row.get(pred_col), column=pred_col)
        if y_true is None or y_pred is None:
            continue
        buffers[key]["truth"].append(y_true)
        buffers[key]["pred"].append(y_pred)

    grouped = {key: (value["truth"], value["pred"]) for key, value in buffers.items()}
    if not grouped:
        raise ScriptError("no numeric prediction rows were found")

    metric_rows: list[dict[str, Any]] = []
    for key in sorted(grouped):
        y_true, y_pred = grouped[key]
        metric_values = compute_prediction_metrics(y_true, y_pred)
        row = {col: key[index] for index, col in enumerate([*cell_cols, model_col])}
        row.update(metric_values)
        metric_rows.append(row)
    return metric_rows


def add_view_scores(metric_rows: list[dict[str, Any]], cell_cols: list[str], model_col: str) -> list[dict[str, Any]]:
    by_cell: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in metric_rows:
        by_cell[tuple(str(row.get(col, "")) for col in cell_cols)].append(row)

    scored_rows: list[dict[str, Any]] = []
    for cell_key in sorted(by_cell):
        cell_rows = sorted(by_cell[cell_key], key=lambda row: str(row.get(model_col, "")))
        quality_by_metric: dict[str, dict[str, float | None]] = {}
        for metric in PRIMITIVE_METRICS:
            values = {str(row[model_col]): row.get(metric) for row in cell_rows}
            quality_by_metric[metric] = normalize_metric(values, lower_is_better=metric in LOWER_IS_BETTER)

        for row in cell_rows:
            model = str(row[model_col])
            out = dict(row)
            for metric in PRIMITIVE_METRICS:
                out[f"{metric}_quality"] = quality_by_metric[metric].get(model)
            out["legacy_point_score"] = mean([out.get("mae_quality"), out.get("rmse_quality")])
            out["astrolabe_min"] = mean(
                [
                    out.get("mae_quality"),
                    out.get("rmse_quality"),
                    out.get("pearson_r_quality"),
                    out.get("trend_direction_acc_quality"),
                ]
            )
            out["astrolabe_full"] = mean(
                [
                    out.get("mae_quality"),
                    out.get("rmse_quality"),
                    out.get("abs_bias_quality"),
                    out.get("pearson_r_quality"),
                    out.get("trend_direction_acc_quality"),
                    out.get("volatility_similarity_quality"),
                ]
            )
            scored_rows.append(out)
    return scored_rows


def view_score(row: dict[str, Any], view: str) -> float | None:
    value = row.get(view)
    if value is None:
        return None
    value = float(value)
    if view in LOWER_IS_BETTER:
        return -value
    return value


def ordered_models_for_view(rows: list[dict[str, Any]], model_col: str, view: str) -> list[tuple[str, float]]:
    scored: list[tuple[str, float]] = []
    for row in rows:
        score = view_score(row, view)
        if score is None or not math.isfinite(score):
            continue
        scored.append((str(row[model_col]), score))
    return sorted(scored, key=lambda item: (-item[1], item[0]))


def kendall_tau(order_a: list[str], order_b: list[str]) -> float | None:
    common = [model for model in order_a if model in set(order_b)]
    if len(common) < 2:
        return None
    rank_a = {model: index for index, model in enumerate(order_a) if model in common}
    rank_b = {model: index for index, model in enumerate(order_b) if model in common}
    concordant = 0
    discordant = 0
    for left_index, left in enumerate(common):
        for right in common[left_index + 1 :]:
            a_sign = sign(rank_a[right] - rank_a[left])
            b_sign = sign(rank_b[right] - rank_b[left])
            if a_sign == b_sign:
                concordant += 1
            else:
                discordant += 1
    total = concordant + discordant
    return (concordant - discordant) / total if total else None


def build_stability_outputs(
    scored_rows: list[dict[str, Any]],
    *,
    cell_cols: list[str],
    model_col: str,
    views: list[str],
    baseline_view: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    by_cell: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in scored_rows:
        by_cell[tuple(str(row.get(col, "")) for col in cell_cols)].append(row)

    winner_rows: list[dict[str, Any]] = []
    cell_rows: list[dict[str, Any]] = []
    winner_match_rates: list[float] = []
    tau_values: list[float] = []
    all_same_count = 0

    for cell_key in sorted(by_cell):
        rows = by_cell[cell_key]
        orders = {view: ordered_models_for_view(rows, model_col, view) for view in views}
        baseline_order = orders.get(baseline_view, [])
        baseline_models = [model for model, _ in baseline_order]
        baseline_winner = baseline_order[0][0] if baseline_order else ""
        winners = []
        matches = []
        taus = []

        for view in views:
            order = orders.get(view, [])
            winner = order[0][0] if order else ""
            score = order[0][1] if order else None
            tau = kendall_tau(baseline_models, [model for model, _ in order]) if view != baseline_view else 1.0
            if tau is not None and view != baseline_view:
                taus.append(tau)
                tau_values.append(tau)
            match = 1 if winner and winner == baseline_winner else 0
            if view != baseline_view:
                matches.append(match)
            winners.append(winner)
            winner_row = {col: cell_key[index] for index, col in enumerate(cell_cols)}
            winner_row.update(
                {
                    "view": view,
                    "winner_model": winner,
                    "winner_score": score,
                    "baseline_view": baseline_view,
                    "baseline_winner": baseline_winner,
                    "matches_baseline": match,
                    "rank_tau_vs_baseline": tau,
                }
            )
            winner_rows.append(winner_row)

        comparable_winners = [winner for winner in winners if winner]
        all_same = bool(comparable_winners) and len(set(comparable_winners)) == 1
        all_same_count += 1 if all_same else 0
        if matches:
            winner_match_rates.append(sum(matches) / len(matches))

        cell_row = {col: cell_key[index] for index, col in enumerate(cell_cols)}
        cell_row.update(
            {
                "baseline_view": baseline_view,
                "baseline_winner": baseline_winner,
                "views_evaluated": len([winner for winner in winners if winner]),
                "unique_winners": len(set(comparable_winners)),
                "all_views_same_winner": int(all_same),
                "winner_match_rate_vs_baseline": mean(matches),
                "mean_rank_tau_vs_baseline": mean(taus),
            }
        )
        cell_rows.append(cell_row)

    summary = {
        "cells": len(by_cell),
        "views": len(views),
        "baseline_view": baseline_view,
        "all_views_same_winner_fraction": all_same_count / len(by_cell) if by_cell else None,
        "mean_winner_match_rate_vs_baseline": mean(winner_match_rates),
        "mean_rank_tau_vs_baseline": mean(tau_values),
    }
    return winner_rows, cell_rows, summary


def build_markdown(summary: dict[str, Any], paths: dict[str, Path]) -> str:
    lines = [
        "# Metric-View Stability Summary",
        "",
        "## Headline",
        "",
        f"- Cells evaluated: `{summary['cells']}`",
        f"- Views evaluated: `{summary['views']}`",
        f"- Baseline view: `{summary['baseline_view']}`",
        f"- All-view same-winner fraction: `{format_float(summary['all_views_same_winner_fraction'])}`",
        f"- Mean winner-match rate vs baseline: `{format_float(summary['mean_winner_match_rate_vs_baseline'])}`",
        f"- Mean rank tau vs baseline: `{format_float(summary['mean_rank_tau_vs_baseline'])}`",
        "",
        "## Outputs",
        "",
    ]
    for label, path in paths.items():
        lines.append(f"- {label}: `{path}`")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, help="CSV with one row per prediction.")
    parser.add_argument("--out-dir", required=True, help="Directory for stability outputs.")
    parser.add_argument("--cell-cols", default="dataset,scaling,horizon", help="Comma-separated cell columns.")
    parser.add_argument("--model-col", default="model", help="Model column in predictions CSV.")
    parser.add_argument("--truth-col", default="y_true", help="Ground-truth value column.")
    parser.add_argument("--pred-col", default="y_pred", help="Prediction value column.")
    parser.add_argument("--views", default=",".join(DEFAULT_VIEWS), help="Comma-separated metric views.")
    parser.add_argument("--baseline-view", default="mae", help="View used as stability baseline.")
    args = parser.parse_args(argv)

    try:
        rows, fieldnames = read_csv_dicts(args.predictions)
        cell_cols = parse_csv_list(args.cell_cols)
        views = parse_csv_list(args.views, DEFAULT_VIEWS)
        if args.baseline_view not in views:
            raise ScriptError("--baseline-view must be present in --views")
        metric_rows = build_metric_rows(
            rows,
            fieldnames=fieldnames,
            cell_cols=cell_cols,
            model_col=args.model_col,
            truth_col=args.truth_col,
            pred_col=args.pred_col,
        )
        scored_rows = add_view_scores(metric_rows, cell_cols, args.model_col)
        winner_rows, cell_rows, summary = build_stability_outputs(
            scored_rows,
            cell_cols=cell_cols,
            model_col=args.model_col,
            views=views,
            baseline_view=args.baseline_view,
        )

        out_dir = ensure_dir(args.out_dir)
        metric_fields = [*cell_cols, args.model_col, "n_predictions", *PRIMITIVE_METRICS]
        metric_fields.extend([f"{metric}_quality" for metric in PRIMITIVE_METRICS])
        metric_fields.extend(["legacy_point_score", "astrolabe_min", "astrolabe_full"])
        metrics_path = write_csv_dicts(
            out_dir / "metrics_by_model.csv",
            stable_row_sort(scored_rows, [*cell_cols, args.model_col]),
            metric_fields,
        )
        winners_path = write_csv_dicts(
            out_dir / "view_winners.csv",
            stable_row_sort(winner_rows, [*cell_cols, "view"]),
            [
                *cell_cols,
                "view",
                "winner_model",
                "winner_score",
                "baseline_view",
                "baseline_winner",
                "matches_baseline",
                "rank_tau_vs_baseline",
            ],
        )
        cell_path = write_csv_dicts(
            out_dir / "cell_stability.csv",
            stable_row_sort(cell_rows, cell_cols),
            [
                *cell_cols,
                "baseline_view",
                "baseline_winner",
                "views_evaluated",
                "unique_winners",
                "all_views_same_winner",
                "winner_match_rate_vs_baseline",
                "mean_rank_tau_vs_baseline",
            ],
        )
        summary_path = write_csv_dicts(
            out_dir / "view_stability_summary.csv",
            [summary],
            [
                "cells",
                "views",
                "baseline_view",
                "all_views_same_winner_fraction",
                "mean_winner_match_rate_vs_baseline",
                "mean_rank_tau_vs_baseline",
            ],
        )
        markdown_path = write_text(
            out_dir / "metric_view_stability.md",
            build_markdown(
                summary,
                {
                    "metrics_by_model": metrics_path,
                    "view_winners": winners_path,
                    "cell_stability": cell_path,
                    "view_stability_summary": summary_path,
                },
            ),
        )
        print(f"Wrote metric-view stability outputs to {out_dir}")
        print(f"Markdown summary: {markdown_path}")
        return 0
    except ScriptError as exc:
        die(str(exc))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
