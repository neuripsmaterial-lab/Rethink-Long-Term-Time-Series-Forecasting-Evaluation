from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

from common import read_csv_rows, to_float


def count_rows(rows: list[dict], column: str, value: str) -> int:
    return sum(1 for row in rows if str(row.get(column, "")).lower() == value)


def md_table(rows: list[dict], columns: list[str], limit: int) -> str:
    if not rows:
        return "_No rows._"
    sample = rows[:limit]
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = []
    for row in sample:
        values = [str(row.get(column, "")).replace("|", "\\|") for column in columns]
        body.append("| " + " | ".join(values) + " |")
    suffix = ""
    if len(rows) > limit:
        suffix = f"\n\n_Showing {limit} of {len(rows)} rows._"
    return "\n".join([header, divider] + body) + suffix


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-validation", required=True)
    parser.add_argument("--metric-stability", required=True)
    parser.add_argument("--normalization", required=True)
    parser.add_argument("--loss", required=True)
    parser.add_argument("--model-scope", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--title", default="ASTROLABE-Style LTSF Evaluation Report")
    parser.add_argument("--max-rows", type=int, default=8)
    args = parser.parse_args()

    task_rows = read_csv_rows(args.task_validation)
    metric_rows = read_csv_rows(args.metric_stability)
    norm_rows = read_csv_rows(args.normalization)
    loss_rows = read_csv_rows(args.loss)
    scope_rows = read_csv_rows(args.model_scope)

    hard_failures = max([int(to_float(row.get("hard_failures"), 0.0)) for row in task_rows] or [0])
    unstable_metric = count_rows(metric_rows, "status", "unstable")
    sensitive_norm = count_rows(norm_rows, "status", "sensitive")
    improved_loss = count_rows(loss_rows, "status", "material_improvement")
    scope_fail = count_rows(scope_rows, "status", "fail")
    scope_warn = count_rows(scope_rows, "status", "warn")

    lines = [
        f"# {args.title}",
        "",
        f"Generated: {dt.datetime.now(dt.timezone.utc).isoformat()}",
        "",
        "## Executive Summary",
        "",
        f"- Task-card hard failures: {hard_failures}",
        f"- Metric-view unstable cells: {unstable_metric} / {len(metric_rows)}",
        f"- Normalization-sensitive cells: {sensitive_norm} / {len(norm_rows)}",
        f"- Loss material improvements vs reference: {improved_loss} / {len(loss_rows)}",
        f"- Model-scope failures: {scope_fail}; warnings: {scope_warn}",
        "",
        "## Horizon-To-Need Alignment",
        "",
        md_table(task_rows, ["task_id", "check", "status", "message"], args.max_rows),
        "",
        "## Metric-View Stability",
        "",
        md_table(
            metric_rows,
            [
                "task_id",
                "dataset",
                "normalization",
                "anchor_winner",
                "headline_winner",
                "view_winner_count",
                "status",
            ],
            args.max_rows,
        ),
        "",
        "## Normalization Sensitivity",
        "",
        md_table(
            norm_rows,
            [
                "task_id",
                "dataset",
                "model",
                "loss",
                "delta_astrolabe_full_oracle_global_minus_train_frozen",
                "relative_delta_mae",
                "status",
            ],
            args.max_rows,
        ),
        "",
        "## Loss Sensitivity",
        "",
        md_table(
            loss_rows,
            [
                "task_id",
                "dataset",
                "model",
                "normalization",
                "loss",
                "reference_loss",
                "delta_astrolabe_full_vs_reference",
                "relative_delta_mae_vs_reference",
                "status",
            ],
            args.max_rows,
        ),
        "",
        "## Model Scope",
        "",
        md_table(
            scope_rows,
            [
                "task_id",
                "dataset",
                "completed_models",
                "missing_optional_modern_models",
                "status",
                "claim_scope",
            ],
            args.max_rows,
        ),
        "",
        "## Claim Boundary",
        "",
        "Treat metric-view disagreements, normalization deltas, and loss deltas as evaluation findings. "
        "Do not present this artifact as a broad model leaderboard unless the model-scope check supports that claim.",
        "",
    ]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

