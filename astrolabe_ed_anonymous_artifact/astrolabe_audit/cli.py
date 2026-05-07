from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import pandas as pd

from .io import load_history, load_prediction_windows, write_metric_outputs
from .metrics import compute_metrics


HIGHER_IS_BETTER = {
    "pearson_r",
    "trend_direction_acc",
    "peak_f1",
    "volatility_similarity",
    "legacy_point_score",
    "proxy_utility_score",
    "astrolabe_min",
    "astrolabe_full",
}


def score_file(predictions: str | Path, history: str | Path | None = None) -> dict[str, float]:
    y_true, y_pred = load_prediction_windows(predictions)
    if history is None:
        warnings.warn(
            "No history CSV was provided; MASE is using flattened y_true values as a fallback denominator source. "
            "Pass --history for canonical train-history MASE.",
            UserWarning,
            stacklevel=2,
        )
    train_history = load_history(history, y_true)
    return compute_metrics(y_true, y_pred, train_history)


def score_main(args: argparse.Namespace) -> None:
    metrics = score_file(args.predictions, args.history)
    write_metric_outputs(metrics, args.output, label=args.label)
    print(f"Wrote ASTROLABE metrics to {args.output}")


def rank_main(args: argparse.Namespace) -> None:
    manifest = pd.read_csv(args.manifest)
    required = {"model", "predictions"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing)}")

    rows = []
    base_dir = Path(args.manifest).resolve().parent
    for _, item in manifest.iterrows():
        pred_path = Path(str(item["predictions"]))
        if not pred_path.is_absolute():
            pred_path = base_dir / pred_path
        hist_path = item.get("history")
        if hist_path is None or pd.isna(hist_path):
            hist_path = None
        elif not Path(str(hist_path)).is_absolute():
            hist_path = base_dir / str(hist_path)
        metrics = score_file(pred_path, hist_path)
        rows.append({**item.to_dict(), **metrics})

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(out / "model_metrics.csv", index=False)

    winner_rows = []
    metric_names = [col for col in metrics_df.columns if col not in manifest.columns]
    for metric_name in metric_names:
        ascending = metric_name not in HIGHER_IS_BETTER
        ranked = metrics_df.sort_values(metric_name, ascending=ascending)
        winner = ranked.iloc[0]
        winner_rows.append(
            {
                "metric_name": metric_name,
                "direction": "higher_is_better" if not ascending else "lower_is_better",
                "winner_model": winner["model"],
                "winner_value": winner[metric_name],
            }
        )
    pd.DataFrame(winner_rows).to_csv(out / "winner_summary.csv", index=False)
    print(f"Wrote ranked ASTROLABE audit outputs to {out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ASTROLABE audit CLI for long-horizon forecasting predictions.")
    subparsers = parser.add_subparsers(required=True)

    score = subparsers.add_parser("score", help="Score one prediction CSV.")
    score.add_argument("--predictions", required=True, help="CSV with y_true/y_pred and optional sample_id/horizon_idx.")
    score.add_argument("--history", help="Optional CSV containing a numeric train-history column for MASE.")
    score.add_argument("--output", required=True, help="Directory for metrics.csv and metrics_long.csv.")
    score.add_argument("--label", help="Optional label written into metrics.csv.")
    score.set_defaults(func=score_main)

    rank = subparsers.add_parser("rank", help="Score and rank several model prediction CSVs.")
    rank.add_argument("--manifest", required=True, help="CSV with columns model,predictions and optional history.")
    rank.add_argument("--output", required=True, help="Directory for model_metrics.csv and winner_summary.csv.")
    rank.set_defaults(func=rank_main)

    return parser


def audit_predictions_main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    audit_predictions_main()
