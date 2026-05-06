#!/usr/bin/env python3
"""Compare two normalization/scaling output CSV files."""

from __future__ import annotations

import argparse
import math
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


DEFAULT_KEY_CANDIDATES = [
    "dataset",
    "task",
    "panel",
    "model",
    "backbone",
    "horizon",
    "seed",
    "loss",
    "split",
    "series_id",
]


def infer_key_columns(
    left_rows: list[dict[str, str]],
    right_rows: list[dict[str, str]],
    left_fields: list[str],
    right_fields: list[str],
) -> list[str]:
    common = [field for field in left_fields if field in set(right_fields)]
    numeric_left = set(infer_numeric_columns(left_rows, left_fields))
    numeric_right = set(infer_numeric_columns(right_rows, right_fields))
    keys = [field for field in DEFAULT_KEY_CANDIDATES if field in common]
    non_numeric_common = [field for field in common if field not in numeric_left and field not in numeric_right]
    for field in non_numeric_common:
        if field not in keys:
            keys.append(field)
    return keys


def rows_by_key(rows: list[dict[str, str]], key_cols: list[str], label: str) -> dict[tuple[str, ...], dict[str, str]]:
    indexed: dict[tuple[str, ...], dict[str, str]] = {}
    duplicates: list[tuple[str, ...]] = []
    for row in rows:
        key = tuple(str(row.get(col, "")) for col in key_cols)
        if key in indexed:
            duplicates.append(key)
        indexed[key] = row
    if duplicates:
        shown = ", ".join("/".join(key) for key in duplicates[:5])
        raise ScriptError(f"{label} has duplicate keys for --key-cols {key_cols}: {shown}")
    return indexed


def compare_rows(
    left_rows: list[dict[str, str]],
    right_rows: list[dict[str, str]],
    left_fields: list[str],
    right_fields: list[str],
    key_cols: list[str],
    metric_cols: list[str] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    require_columns(left_fields, key_cols, "left CSV")
    require_columns(right_fields, key_cols, "right CSV")
    left_index = rows_by_key(left_rows, key_cols, "left CSV")
    right_index = rows_by_key(right_rows, key_cols, "right CSV")
    common_keys = sorted(set(left_index) & set(right_index))
    if not common_keys:
        raise ScriptError("no matching rows found between left and right CSVs")

    if metric_cols is None:
        common_fields = [field for field in left_fields if field in set(right_fields)]
        left_numeric = set(infer_numeric_columns(left_rows, left_fields, exclude=key_cols))
        right_numeric = set(infer_numeric_columns(right_rows, right_fields, exclude=key_cols))
        metric_cols = [field for field in common_fields if field in left_numeric and field in right_numeric]
    require_columns(left_fields, metric_cols, "left CSV")
    require_columns(right_fields, metric_cols, "right CSV")
    if not metric_cols:
        raise ScriptError("no common numeric metric columns found; pass --metrics explicitly")

    comparison_rows: list[dict[str, Any]] = []
    metric_values: dict[str, list[dict[str, Any]]] = {metric: [] for metric in metric_cols}
    for key in common_keys:
        left = left_index[key]
        right = right_index[key]
        key_payload = {col: key[index] for index, col in enumerate(key_cols)}
        for metric in metric_cols:
            left_value = to_float(left.get(metric), column=metric)
            right_value = to_float(right.get(metric), column=metric)
            if left_value is None or right_value is None:
                continue
            delta = right_value - left_value
            abs_delta = abs(delta)
            rel_delta = delta / abs(left_value) if abs(left_value) > 1e-12 else None
            row = dict(key_payload)
            row.update(
                {
                    "metric": metric,
                    "left_value": left_value,
                    "right_value": right_value,
                    "delta_right_minus_left": delta,
                    "abs_delta": abs_delta,
                    "relative_delta_vs_left": rel_delta,
                }
            )
            comparison_rows.append(row)
            metric_values[metric].append(row)

    summary_rows: list[dict[str, Any]] = []
    for metric in metric_cols:
        rows = metric_values[metric]
        if not rows:
            continue
        max_row = max(rows, key=lambda row: (float(row["abs_delta"]), tuple(str(row.get(col, "")) for col in key_cols)))
        summary_rows.append(
            {
                "metric": metric,
                "matched_rows": len(rows),
                "mean_delta_right_minus_left": mean(float(row["delta_right_minus_left"]) for row in rows),
                "mean_abs_delta": mean(float(row["abs_delta"]) for row in rows),
                "max_abs_delta": max_row["abs_delta"],
                "max_abs_delta_key": "|".join(str(max_row.get(col, "")) for col in key_cols),
            }
        )

    summary = {
        "left_rows": len(left_rows),
        "right_rows": len(right_rows),
        "matched_rows": len(common_keys),
        "left_only_rows": len(set(left_index) - set(right_index)),
        "right_only_rows": len(set(right_index) - set(left_index)),
        "metrics_compared": len(metric_cols),
    }
    return comparison_rows, summary_rows, summary


def build_markdown(summary: dict[str, Any], summary_rows: list[dict[str, Any]], paths: dict[str, Path]) -> str:
    lines = [
        "# Normalization Output Comparison",
        "",
        "## Headline",
        "",
        f"- Left rows: `{summary['left_rows']}`",
        f"- Right rows: `{summary['right_rows']}`",
        f"- Matched rows: `{summary['matched_rows']}`",
        f"- Left-only rows: `{summary['left_only_rows']}`",
        f"- Right-only rows: `{summary['right_only_rows']}`",
        f"- Metrics compared: `{summary['metrics_compared']}`",
        "",
        "## Largest Mean Absolute Deltas",
        "",
    ]
    for row in sorted(summary_rows, key=lambda item: (-float(item["mean_abs_delta"]), str(item["metric"])))[:10]:
        lines.append(
            f"- `{row['metric']}`: mean abs delta `{format_float(row['mean_abs_delta'])}`, "
            f"max abs delta `{format_float(row['max_abs_delta'])}` at `{row['max_abs_delta_key']}`"
        )
    if not summary_rows:
        lines.append("- No comparable numeric values were found.")
    lines.extend(["", "## Outputs", ""])
    for label, path in paths.items():
        lines.append(f"- {label}: `{path}`")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", required=True, help="First normalization/scaling CSV.")
    parser.add_argument("--right", required=True, help="Second normalization/scaling CSV.")
    parser.add_argument("--out-dir", required=True, help="Directory for comparison outputs.")
    parser.add_argument("--key-cols", default="", help="Comma-separated row identity columns. Inferred if omitted.")
    parser.add_argument("--metrics", default="", help="Comma-separated numeric metric columns. Inferred if omitted.")
    args = parser.parse_args(argv)

    try:
        left_rows, left_fields = read_csv_dicts(args.left)
        right_rows, right_fields = read_csv_dicts(args.right)
        key_cols = parse_csv_list(args.key_cols)
        if not key_cols:
            key_cols = infer_key_columns(left_rows, right_rows, left_fields, right_fields)
        if not key_cols:
            raise ScriptError("could not infer key columns; pass --key-cols")
        metric_cols = parse_csv_list(args.metrics) or None
        comparison_rows, summary_rows, summary = compare_rows(
            left_rows,
            right_rows,
            left_fields,
            right_fields,
            key_cols,
            metric_cols,
        )
        out_dir = ensure_dir(args.out_dir)
        comparison_path = write_csv_dicts(
            out_dir / "normalization_comparison.csv",
            stable_row_sort(comparison_rows, [*key_cols, "metric"]),
            [
                *key_cols,
                "metric",
                "left_value",
                "right_value",
                "delta_right_minus_left",
                "abs_delta",
                "relative_delta_vs_left",
            ],
        )
        summary_path = write_csv_dicts(
            out_dir / "normalization_summary.csv",
            stable_row_sort(summary_rows, ["metric"]),
            [
                "metric",
                "matched_rows",
                "mean_delta_right_minus_left",
                "mean_abs_delta",
                "max_abs_delta",
                "max_abs_delta_key",
            ],
        )
        markdown_path = write_text(
            out_dir / "normalization_comparison.md",
            build_markdown(summary, summary_rows, {"normalization_comparison": comparison_path, "normalization_summary": summary_path}),
        )
        print(f"Wrote normalization comparison outputs to {out_dir}")
        print(f"Markdown summary: {markdown_path}")
        return 0
    except ScriptError as exc:
        die(str(exc))
    except ValueError as exc:
        die(str(exc))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
