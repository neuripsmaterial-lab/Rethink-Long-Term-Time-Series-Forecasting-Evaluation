#!/usr/bin/env python3
"""Compare fixed-backbone loss outputs from a scores CSV."""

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
    infer_numeric_columns,
    mean,
    parse_csv_list,
    read_csv_dicts,
    require_columns,
    stable_row_sort,
    to_float,
    write_csv_dicts,
    write_text,
)


DEFAULT_GROUP_COLS = ["dataset", "model"]
LOWER_HINTS = ("mae", "rmse", "mse", "mape", "smape", "error", "loss", "bias")
HIGHER_HINTS = ("score", "utility", "astrolabe", "pearson", "acc", "f1", "similarity", "r2")


def infer_direction(metric: str) -> str:
    name = metric.lower()
    if any(hint in name for hint in HIGHER_HINTS):
        return "higher"
    if any(hint in name for hint in LOWER_HINTS):
        return "lower"
    return "higher"


def parse_metric_specs(value: str, rows: list[dict[str, str]], fieldnames: list[str], exclude: list[str]) -> dict[str, str]:
    specs: dict[str, str] = {}
    if value.strip():
        for item in parse_csv_list(value):
            if ":" in item:
                column, direction = [part.strip() for part in item.split(":", 1)]
            else:
                column, direction = item, infer_direction(item)
            if direction not in {"higher", "lower"}:
                raise ScriptError(f"metric direction for {column!r} must be higher or lower")
            specs[column] = direction
        return specs

    candidates = infer_numeric_columns(rows, fieldnames, exclude=exclude)
    for column in candidates:
        lowered = column.lower()
        if column.endswith("_mean") or any(hint in lowered for hint in (*LOWER_HINTS, *HIGHER_HINTS)):
            if "rank" in lowered or "seed" in lowered or "count" in lowered:
                continue
            specs[column] = infer_direction(column)
    return specs


def rank_losses(group_rows: list[dict[str, str]], loss_col: str, metric: str, direction: str) -> list[tuple[str, float]]:
    ranked: list[tuple[str, float]] = []
    for row in group_rows:
        value = to_float(row.get(metric), column=metric)
        if value is None:
            continue
        loss = str(row.get(loss_col, ""))
        ranked.append((loss, value))
    reverse = direction == "higher"
    return sorted(ranked, key=lambda item: ((-item[1] if reverse else item[1]), item[0]))


def improvement(candidate: float, baseline: float, direction: str) -> float:
    if direction == "higher":
        return candidate - baseline
    return baseline - candidate


def compare_losses(
    rows: list[dict[str, str]],
    fieldnames: list[str],
    *,
    group_cols: list[str],
    loss_col: str,
    baseline_loss: str,
    metric_specs: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    require_columns(fieldnames, [*group_cols, loss_col, *metric_specs.keys()], "scores CSV")
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(str(row.get(col, "")) for col in group_cols)].append(row)

    best_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    disagreement_rows: list[dict[str, Any]] = []

    for key in sorted(grouped):
        group_rows = grouped[key]
        key_payload = {col: key[index] for index, col in enumerate(group_cols)}
        by_loss = {str(row.get(loss_col, "")): row for row in group_rows}
        metric_winners: dict[str, str] = {}

        for metric, direction in sorted(metric_specs.items()):
            ranked = rank_losses(group_rows, loss_col, metric, direction)
            if not ranked:
                continue
            best_loss, best_value = ranked[0]
            metric_winners[metric] = best_loss
            baseline_value = None
            baseline_improvement = None
            if baseline_loss in by_loss:
                baseline_value = to_float(by_loss[baseline_loss].get(metric), column=metric)
                if baseline_value is not None:
                    baseline_improvement = improvement(best_value, baseline_value, direction)
            row = dict(key_payload)
            row.update(
                {
                    "metric": metric,
                    "direction": direction,
                    "best_loss": best_loss,
                    "best_value": best_value,
                    "baseline_loss": baseline_loss,
                    "baseline_value": baseline_value,
                    "best_improvement_vs_baseline": baseline_improvement,
                    "losses_compared": len(ranked),
                }
            )
            best_rows.append(row)

            if baseline_loss in by_loss:
                base_value = to_float(by_loss[baseline_loss].get(metric), column=metric)
                if base_value is not None:
                    for candidate_loss, candidate_value in ranked:
                        baseline_row = dict(key_payload)
                        baseline_row.update(
                            {
                                "metric": metric,
                                "direction": direction,
                                "loss": candidate_loss,
                                "value": candidate_value,
                                "baseline_loss": baseline_loss,
                                "baseline_value": base_value,
                                "improvement_vs_baseline": improvement(candidate_value, base_value, direction),
                            }
                        )
                        baseline_rows.append(baseline_row)

        reference_metric = "mae_mean" if "mae_mean" in metric_winners else next(iter(sorted(metric_winners)), "")
        reference_winner = metric_winners.get(reference_metric, "")
        if metric_winners:
            disagreeing = sorted(metric for metric, winner in metric_winners.items() if winner != reference_winner)
            disagreement_row = dict(key_payload)
            disagreement_row.update(
                {
                    "reference_metric": reference_metric,
                    "reference_winner": reference_winner,
                    "unique_metric_winners": len(set(metric_winners.values())),
                    "metrics_evaluated": len(metric_winners),
                    "disagreeing_metrics": ";".join(disagreeing),
                }
            )
            disagreement_rows.append(disagreement_row)

    summary = {
        "groups": len(grouped),
        "metrics_compared": len(metric_specs),
        "best_rows": len(best_rows),
        "baseline_rows": len(baseline_rows),
        "groups_with_metric_winner_disagreement": sum(1 for row in disagreement_rows if int(row["unique_metric_winners"]) > 1),
        "mean_unique_metric_winners": mean(float(row["unique_metric_winners"]) for row in disagreement_rows),
    }
    return best_rows, baseline_rows, disagreement_rows, summary


def build_markdown(
    summary: dict[str, Any],
    best_rows: list[dict[str, Any]],
    disagreement_rows: list[dict[str, Any]],
    paths: dict[str, Path],
) -> str:
    lines = [
        "# Loss Output Comparison",
        "",
        "## Headline",
        "",
        f"- Groups evaluated: `{summary['groups']}`",
        f"- Metrics compared: `{summary['metrics_compared']}`",
        f"- Groups with metric-winner disagreement: `{summary['groups_with_metric_winner_disagreement']}`",
        f"- Mean unique metric winners per group: `{format_float(summary['mean_unique_metric_winners'])}`",
        "",
        "## Best Losses By Metric",
        "",
    ]
    for row in stable_row_sort(best_rows, ["metric", "best_loss"])[:12]:
        group_label = ", ".join(str(row.get(col, "")) for col in row if col not in {"metric", "direction", "best_loss", "best_value", "baseline_loss", "baseline_value", "best_improvement_vs_baseline", "losses_compared"})
        lines.append(
            f"- `{row['metric']}` {group_label}: best `{row['best_loss']}` "
            f"({format_float(row['best_value'])}); improvement vs `{row['baseline_loss']}` "
            f"`{format_float(row['best_improvement_vs_baseline'])}`"
        )
    if not best_rows:
        lines.append("- No comparable losses were found.")

    lines.extend(["", "## Metric-Winner Disagreements", ""])
    shown = 0
    for row in disagreement_rows:
        if int(row["unique_metric_winners"]) <= 1:
            continue
        label = ", ".join(f"{key}={value}" for key, value in row.items() if key not in {"reference_metric", "reference_winner", "unique_metric_winners", "metrics_evaluated", "disagreeing_metrics"})
        lines.append(
            f"- `{label}`: `{row['unique_metric_winners']}` unique winners; "
            f"reference `{row['reference_metric']}` picked `{row['reference_winner']}`"
        )
        shown += 1
        if shown >= 10:
            break
    if shown == 0:
        lines.append("- No metric-winner disagreements detected.")

    lines.extend(["", "## Outputs", ""])
    for label, path in paths.items():
        lines.append(f"- {label}: `{path}`")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, help="Scores CSV with one row per loss setting.")
    parser.add_argument("--out-dir", required=True, help="Directory for loss comparison outputs.")
    parser.add_argument("--group-cols", default=",".join(DEFAULT_GROUP_COLS), help="Comma-separated grouping columns.")
    parser.add_argument("--loss-col", default="loss", help="Loss-name column.")
    parser.add_argument("--baseline-loss", default="mse", help="Baseline loss for delta comparisons.")
    parser.add_argument(
        "--metrics",
        default="",
        help="Comma-separated metric specs such as mae_mean:lower,astrolabe_full_mean:higher. Inferred if omitted.",
    )
    args = parser.parse_args(argv)

    try:
        rows, fieldnames = read_csv_dicts(args.scores)
        group_cols = parse_csv_list(args.group_cols)
        metric_specs = parse_metric_specs(args.metrics, rows, fieldnames, [*group_cols, args.loss_col])
        if not metric_specs:
            raise ScriptError("no numeric metrics inferred; pass --metrics")
        best_rows, baseline_rows, disagreement_rows, summary = compare_losses(
            rows,
            fieldnames,
            group_cols=group_cols,
            loss_col=args.loss_col,
            baseline_loss=args.baseline_loss,
            metric_specs=metric_specs,
        )
        out_dir = ensure_dir(args.out_dir)
        best_path = write_csv_dicts(
            out_dir / "loss_metric_best.csv",
            stable_row_sort(best_rows, [*group_cols, "metric"]),
            [
                *group_cols,
                "metric",
                "direction",
                "best_loss",
                "best_value",
                "baseline_loss",
                "baseline_value",
                "best_improvement_vs_baseline",
                "losses_compared",
            ],
        )
        baseline_path = write_csv_dicts(
            out_dir / "loss_vs_baseline.csv",
            stable_row_sort(baseline_rows, [*group_cols, "metric", "loss"]),
            [
                *group_cols,
                "metric",
                "direction",
                "loss",
                "value",
                "baseline_loss",
                "baseline_value",
                "improvement_vs_baseline",
            ],
        )
        disagreement_path = write_csv_dicts(
            out_dir / "loss_rank_disagreement.csv",
            stable_row_sort(disagreement_rows, group_cols),
            [
                *group_cols,
                "reference_metric",
                "reference_winner",
                "unique_metric_winners",
                "metrics_evaluated",
                "disagreeing_metrics",
            ],
        )
        markdown_path = write_text(
            out_dir / "loss_summary.md",
            build_markdown(
                summary,
                best_rows,
                disagreement_rows,
                {
                    "loss_metric_best": best_path,
                    "loss_vs_baseline": baseline_path,
                    "loss_rank_disagreement": disagreement_path,
                },
            ),
        )
        print(f"Wrote loss comparison outputs to {out_dir}")
        print(f"Markdown summary: {markdown_path}")
        return 0
    except ScriptError as exc:
        die(str(exc))
    except ValueError as exc:
        die(str(exc))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
