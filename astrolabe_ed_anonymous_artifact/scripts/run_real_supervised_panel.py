#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit_loss_bench.data import prepare_dataset  # noqa: E402
from audit_loss_bench.metrics import compute_metrics  # noqa: E402
from audit_loss_bench.models import fit_predict  # noqa: E402
from audit_loss_bench.results import save_run_artifacts  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--horizon", default="canonical")
    parser.add_argument("--scaling", default="train_frozen", choices=["train_frozen", "oracle_global"])
    parser.add_argument("--data-root", default="data/raw")
    parser.add_argument("--target", default=None, help="Optional explicit target column; defaults to configs/datasets.yaml.")
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--test-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    bundle = prepare_dataset(
        dataset=args.dataset,
        data_root=args.data_root,
        target=args.target,
        horizon=args.horizon,
        context_length=args.context_length,
        scaling=args.scaling,
        test_size=args.test_size,
    )
    pred_scaled = fit_predict(
        model_name=args.model,
        X_train=bundle.X_train,
        y_train=bundle.y_train,
        X_test=bundle.X_test,
        dataset=args.dataset,
        horizon=bundle.horizon,
        context_length=bundle.context_length,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device=args.device,
    )
    pred_raw = pred_scaled * bundle.train_scale_std + bundle.train_scale_mean
    metrics = compute_metrics(bundle.y_test_raw, pred_raw, bundle.train_series_raw)
    save_run_artifacts(
        args.output,
        run_info={
            "panel": "real_audit",
            "dataset": args.dataset,
            "model": args.model,
            "scaling": args.scaling,
            "horizon": bundle.horizon,
            "target": bundle.target,
            "seed": args.seed,
        },
        metrics=metrics,
        y_true=bundle.y_test_raw,
        y_pred=pred_raw,
        extra_summary={"target": bundle.target},
    )


if __name__ == "__main__":
    main()
