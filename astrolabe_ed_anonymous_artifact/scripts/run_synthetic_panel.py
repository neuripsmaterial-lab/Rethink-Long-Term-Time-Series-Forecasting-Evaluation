#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit_loss_bench.metrics import compute_metrics, view_scores  # noqa: E402
from audit_loss_bench.synthetic import DISTORTIONS, apply_distortion, distortion_grid, generate_regime  # noqa: E402
from audit_loss_bench.utils import ensure_dir, write_json  # noqa: E402


def _direct_validation(regime: str, length: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    y_true = generate_regime(regime, length=length, seed=seed)
    train_history = y_true[: length // 2]
    agg_rows = []
    rank_rows = []
    for distortion, severity in distortion_grid():
        y_pred = apply_distortion(y_true, distortion, severity)
        metrics = compute_metrics(y_true, y_pred, train_history)
        row = {
            "panel": "synthetic",
            "suite": "direct_validation",
            "dataset": regime,
            "regime": regime,
            "distortion": distortion,
            "severity": severity,
            **metrics,
        }
        agg_rows.append(row)
        for view_name, score in view_scores(metrics).items():
            rank_rows.append(
                {
                    "panel": "synthetic",
                    "dataset": regime,
                    "model": f"{distortion}_{severity:.2f}",
                    "metric_view": view_name,
                    "score": score,
                    "scaling": "none",
                    "horizon": length,
                }
            )
    return pd.DataFrame(agg_rows), pd.DataFrame(rank_rows)


def _response_surfaces(regime: str, length: int, seed: int) -> pd.DataFrame:
    y_true = generate_regime(regime, length=length, seed=seed)
    train_history = y_true[: length // 2]
    rows = []
    severities = [0.25, 0.5, 0.75, 1.0, 1.25]
    for bias in severities:
        for lag in severities:
            y_pred = apply_distortion(apply_distortion(y_true, "bias", bias), "lag", lag)
            metrics = compute_metrics(y_true, y_pred, train_history)
            rows.append(
                {
                    "panel": "synthetic",
                    "suite": "response_surfaces",
                    "dataset": regime,
                    "regime": regime,
                    "bias_severity": bias,
                    "lag_severity": lag,
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True, choices=["direct_validation", "response_surfaces", "factor_attribution"])
    parser.add_argument("--regime", required=True)
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    out = ensure_dir(args.output)
    if args.suite in {"direct_validation", "factor_attribution"}:
        agg, ranks = _direct_validation(args.regime, args.length, args.seed)
        long = agg.melt(
            id_vars=["panel", "suite", "dataset", "regime", "distortion", "severity"],
            var_name="metric_name",
            value_name="metric_value",
        )
        agg.to_csv(out / "metrics_agg.csv", index=False)
        long.to_csv(out / "metrics_long.csv", index=False)
        ranks.to_csv(out / "ranks.csv", index=False)
        write_json(out / "summary.json", {"suite": args.suite, "regime": args.regime, "rows": len(agg)})
        return

    surface = _response_surfaces(args.regime, args.length, args.seed)
    long = surface.melt(
        id_vars=["panel", "suite", "dataset", "regime", "bias_severity", "lag_severity"],
        var_name="metric_name",
        value_name="metric_value",
    )
    surface.to_csv(out / "metrics_agg.csv", index=False)
    long.to_csv(out / "metrics_long.csv", index=False)
    write_json(out / "summary.json", {"suite": args.suite, "regime": args.regime, "rows": len(surface)})


if __name__ == "__main__":
    main()
