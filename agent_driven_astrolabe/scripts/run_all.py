from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print("+ " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-cards", default="examples/task_cards")
    parser.add_argument("--predictions", default="examples/predictions/minimal_predictions.csv")
    parser.add_argument("--run-manifest", default="examples/runs/run_manifest.csv")
    parser.add_argument("--config", default="configs/protocol.json")
    parser.add_argument("--out", default="../reproduced_outputs/agent_workflow_demo")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    scripts = root / "scripts"
    out_dir = root / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    task_cards = root / args.task_cards if not Path(args.task_cards).is_absolute() else Path(args.task_cards)
    predictions = root / args.predictions if not Path(args.predictions).is_absolute() else Path(args.predictions)
    run_manifest = root / args.run_manifest if not Path(args.run_manifest).is_absolute() else Path(args.run_manifest)
    config = root / args.config if not Path(args.config).is_absolute() else Path(args.config)

    task_validation = out_dir / "task_card_validation.csv"
    metric_views = out_dir / "metric_views.csv"
    metric_stability = out_dir / "metric_view_stability.csv"
    normalization = out_dir / "normalization_sensitivity.csv"
    loss = out_dir / "loss_sensitivity.csv"
    model_scope = out_dir / "model_scope_check.csv"
    final_report = out_dir / "final_report.md"

    if not run_manifest.exists():
        run_manifest = out_dir / "run_matrix.csv"
        run([sys.executable, str(scripts / "build_run_matrix.py"), "--task-cards", str(task_cards), "--out", str(run_manifest)])

    run([sys.executable, str(scripts / "validate_task_cards.py"), "--task-cards", str(task_cards), "--out", str(task_validation)])
    run(
        [
            sys.executable,
            str(scripts / "aggregate_metric_views.py"),
            "--predictions",
            str(predictions),
            "--config",
            str(config),
            "--out",
            str(metric_views),
        ]
    )
    run(
        [
            sys.executable,
            str(scripts / "check_metric_view_stability.py"),
            "--metrics",
            str(metric_views),
            "--config",
            str(config),
            "--out",
            str(metric_stability),
        ]
    )
    run(
        [
            sys.executable,
            str(scripts / "compare_normalization.py"),
            "--metrics",
            str(metric_views),
            "--config",
            str(config),
            "--out",
            str(normalization),
        ]
    )
    run(
        [
            sys.executable,
            str(scripts / "compare_loss_sensitivity.py"),
            "--metrics",
            str(metric_views),
            "--config",
            str(config),
            "--out",
            str(loss),
        ]
    )
    run(
        [
            sys.executable,
            str(scripts / "check_model_scope.py"),
            "--run-manifest",
            str(run_manifest),
            "--metrics",
            str(metric_views),
            "--config",
            str(config),
            "--out",
            str(model_scope),
        ]
    )
    run(
        [
            sys.executable,
            str(scripts / "render_final_report.py"),
            "--task-validation",
            str(task_validation),
            "--metric-stability",
            str(metric_stability),
            "--normalization",
            str(normalization),
            "--loss",
            str(loss),
            "--model-scope",
            str(model_scope),
            "--out",
            str(final_report),
        ]
    )
    print(f"Wrote {final_report}")


if __name__ == "__main__":
    main()
