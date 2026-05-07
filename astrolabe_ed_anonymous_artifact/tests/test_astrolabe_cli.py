from __future__ import annotations

import pandas as pd
import pytest

from astrolabe_audit.cli import score_file


def test_score_file_prefers_clean_example() -> None:
    clean = score_file("examples/predictions_clean.csv", "examples/train_history.csv")
    lagged = score_file("examples/predictions_lagged.csv", "examples/train_history.csv")
    assert clean["mae"] < lagged["mae"]
    assert clean["astrolabe_full"] > lagged["astrolabe_full"]


def test_manifest_examples_are_relative_paths() -> None:
    manifest = pd.read_csv("examples/prediction_manifest.csv")
    assert set(manifest["model"]) == {"clean", "lagged"}
    assert not any(str(path).startswith("/") for path in manifest["predictions"])


def test_score_file_warns_when_history_is_missing(tmp_path) -> None:
    predictions = tmp_path / "predictions.csv"
    pd.DataFrame({"y_true": [1.0, 2.0, 3.0], "y_pred": [1.1, 2.1, 2.9]}).to_csv(predictions, index=False)
    with pytest.warns(UserWarning, match="No history CSV was provided"):
        metrics = score_file(predictions)
    assert "mase" in metrics
