#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit_loss_bench.data import prepare_dataset  # noqa: E402
from audit_loss_bench.metrics import compute_metrics  # noqa: E402
from audit_loss_bench.results import save_run_artifacts  # noqa: E402
from audit_loss_bench.tsfm import predict_with_tsfm  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--task")
    parser.add_argument("--dataset")
    parser.add_argument("--horizon", default="canonical")
    parser.add_argument("--data-root", default="data/raw")
    parser.add_argument("--target", default=None, help="Optional explicit target column; defaults to configs/datasets.yaml.")
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--test-size", type=int, default=None)
    parser.add_argument("--allow-mock-fallback", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    dataset = args.dataset or args.task
    if not dataset:
        raise ValueError("Pass --dataset or --task")

    bundle = prepare_dataset(
        dataset=dataset,
        data_root=args.data_root,
        target=args.target,
        horizon=args.horizon,
        context_length=args.context_length,
        scaling="oracle_global",
        test_size=args.test_size,
    )
    pred_raw = predict_with_tsfm(args.model, bundle.X_test_raw, bundle.horizon, allow_mock_fallback=args.allow_mock_fallback)
    metrics = compute_metrics(bundle.y_test_raw, pred_raw, bundle.train_series_raw)
    save_run_artifacts(
        args.output,
        run_info={
            "panel": "modern_sanity",
            "dataset": dataset,
            "model": args.model,
            "scaling": "oracle_global",
            "horizon": bundle.horizon,
            "target": bundle.target,
            "seed": 0,
        },
        metrics=metrics,
        y_true=bundle.y_test_raw,
        y_pred=pred_raw,
        extra_summary={"backend": "mock" if args.allow_mock_fallback else "real_or_fail"},
    )


if __name__ == "__main__":
    main()
