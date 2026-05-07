from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from astrolabe_audit.cli import score_file


def assert_metric_ordering() -> None:
    clean = score_file("examples/predictions_clean.csv", "examples/train_history.csv")
    lagged = score_file("examples/predictions_lagged.csv", "examples/train_history.csv")
    if not clean["mae"] < lagged["mae"]:
        raise AssertionError("Expected clean example to have lower MAE than lagged example")
    if not clean["astrolabe_full"] > lagged["astrolabe_full"]:
        raise AssertionError("Expected clean example to have higher ASTROLABE-Full than lagged example")


def run_command(command: list[str]) -> None:
    subprocess.run(command, check=True)


def main() -> None:
    out = Path("reproduced_outputs")
    out.mkdir(exist_ok=True)

    assert_metric_ordering()
    run_command(
        [
            sys.executable,
            "-m",
            "astrolabe_audit.cli",
            "score",
            "--predictions",
            "examples/predictions_clean.csv",
            "--history",
            "examples/train_history.csv",
            "--output",
            "reproduced_outputs/smoke_score",
            "--label",
            "clean_example",
        ]
    )
    run_command(
        [
            sys.executable,
            "-m",
            "astrolabe_audit.cli",
            "rank",
            "--manifest",
            "examples/prediction_manifest.csv",
            "--output",
            "reproduced_outputs/smoke_rank",
        ]
    )
    run_command(
        [
            sys.executable,
            "scripts/rebuild_claim_tables.py",
            "--artifact-root",
            "paper_artifacts",
            "--output",
            "reproduced_outputs/claim_tables",
        ]
    )
    run_command(
        [
            sys.executable,
            "scripts/rebuild_all_main_claims.py",
            "--artifact-root",
            "paper_artifacts",
            "--output",
            "reproduced_outputs/main_claims",
        ]
    )
    run_command(
        [
            sys.executable,
            "scripts/assert_manuscript_claims.py",
            "--artifact-root",
            "paper_artifacts",
            "--expectations",
            "configs/claim_expectations.json",
        ]
    )
    run_command([sys.executable, "agent_driven_astrolabe/scripts/describe_workflow_branches.py"])
    print("Smoke tests passed.")


if __name__ == "__main__":
    main()
