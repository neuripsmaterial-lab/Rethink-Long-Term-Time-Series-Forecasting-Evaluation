from __future__ import annotations

import pandas as pd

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
