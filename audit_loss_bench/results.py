from __future__ import annotations

from pathlib import Path

import pandas as pd

from .metrics import view_scores
from .utils import ensure_dir, write_json


def save_run_artifacts(
    output: str | Path,
    run_info: dict,
    metrics: dict[str, float],
    y_true,
    y_pred,
    extra_summary: dict | None = None,
) -> None:
    out = ensure_dir(output)
    long_rows = []
    for metric_name, metric_value in metrics.items():
        row = dict(run_info)
        row["metric_name"] = metric_name
        row["metric_value"] = metric_value
        long_rows.append(row)
    pd.DataFrame(long_rows).to_csv(out / "metrics_long.csv", index=False)

    agg_row = dict(run_info)
    agg_row.update(metrics)
    pd.DataFrame([agg_row]).to_csv(out / "metrics_agg.csv", index=False)

    view_rows = []
    for view_name, score in view_scores(metrics).items():
        row = dict(run_info)
        row["metric_view"] = view_name
        row["score"] = score
        view_rows.append(row)
    pd.DataFrame(view_rows).to_csv(out / "ranks.csv", index=False)

    pred_df = pd.DataFrame(
        {
            "sample_id": [idx for idx in range(len(y_true)) for _ in range(len(y_true[idx]))],
            "horizon_idx": [step for _ in range(len(y_true)) for step in range(len(y_true[0]))],
            "y_true": [value for row in y_true for value in row],
            "y_pred": [value for row in y_pred for value in row],
        }
    )
    pred_df.to_csv(out / "predictions.csv", index=False)

    summary = dict(run_info)
    summary.update(metrics)
    if extra_summary:
        summary.update(extra_summary)
    write_json(out / "summary.json", summary)
