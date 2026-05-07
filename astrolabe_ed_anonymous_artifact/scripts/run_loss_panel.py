#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit_loss_bench.data import prepare_dataset  # noqa: E402
from audit_loss_bench.metrics import compute_metrics  # noqa: E402
from audit_loss_bench.models import fit_predict  # noqa: E402
from audit_loss_bench.results import save_run_artifacts  # noqa: E402
from audit_loss_bench.synthetic import generate_regime  # noqa: E402


def _synthetic_windows(regime: str, context_length: int, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    series = generate_regime(regime, length=512, seed=0)
    mean = float(series[:256].mean())
    std = float(series[:256].std() or 1.0)
    scaled = (series - mean) / std
    xs = []
    ys = []
    for idx in range(0, 256 - context_length - horizon):
        xs.append(scaled[idx : idx + context_length])
        ys.append(scaled[idx + context_length : idx + context_length + horizon])
    X_train = np.stack(xs)
    y_train = np.stack(ys)
    test_start = 256 - context_length
    xs_t = []
    ys_t = []
    xs_t_raw = []
    ys_t_raw = []
    for idx in range(test_start, len(series) - context_length - horizon, horizon):
        xs_t.append(scaled[idx : idx + context_length])
        ys_t.append(scaled[idx + context_length : idx + context_length + horizon])
        xs_t_raw.append(series[idx : idx + context_length])
        ys_t_raw.append(series[idx + context_length : idx + context_length + horizon])
    return X_train, y_train, np.stack(xs_t), np.stack(ys_t), np.stack(ys_t_raw)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", required=True, choices=["synthetic", "real"])
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--loss", default="mse")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--horizon", default="canonical")
    parser.add_argument("--data-root", default="data/raw")
    parser.add_argument("--target", default=None, help="Optional explicit target column for real-panel reruns.")
    parser.add_argument("--context-length", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if args.panel == "real":
        bundle = prepare_dataset(
            dataset=args.task,
            data_root=args.data_root,
            target=args.target,
            horizon=args.horizon,
            context_length=args.context_length,
            scaling="train_frozen",
        )
        pred_scaled = fit_predict(
            model_name=args.backbone,
            X_train=bundle.X_train,
            y_train=bundle.y_train,
            X_test=bundle.X_test,
            dataset=args.task,
            horizon=bundle.horizon,
            context_length=bundle.context_length,
            seed=args.seed,
            loss_name=args.loss,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            device=args.device,
        )
        pred_raw = pred_scaled * bundle.train_scale_std + bundle.train_scale_mean
        metrics = compute_metrics(bundle.y_test_raw, pred_raw, bundle.train_series_raw)
        run_info = {
            "panel": "loss_audit_real",
            "dataset": args.task,
            "model": args.backbone,
            "loss": args.loss,
            "scaling": "train_frozen",
            "horizon": bundle.horizon,
            "target": bundle.target,
            "seed": args.seed,
        }
        save_run_artifacts(args.output, run_info, metrics, bundle.y_test_raw, pred_raw)
        return

    horizon = 24 if args.horizon == "canonical" else int(args.horizon)
    X_train, y_train, X_test, _, y_test_raw = _synthetic_windows(args.task, args.context_length, horizon)
    pred_scaled = fit_predict(
        model_name=args.backbone,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        dataset=args.task,
        horizon=horizon,
        context_length=args.context_length,
        seed=args.seed,
        loss_name=args.loss,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device=args.device,
    )
    series = generate_regime(args.task, length=512, seed=0)
    mean = float(series[:256].mean())
    std = float(series[:256].std() or 1.0)
    pred_raw = pred_scaled * std + mean
    metrics = compute_metrics(y_test_raw, pred_raw, series[:256])
    run_info = {
        "panel": "loss_audit_synthetic",
        "dataset": args.task,
        "model": args.backbone,
        "loss": args.loss,
        "scaling": "none",
        "horizon": horizon,
        "seed": args.seed,
    }
    save_run_artifacts(args.output, run_info, metrics, y_test_raw, pred_raw)


if __name__ == "__main__":
    main()
