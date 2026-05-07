from __future__ import annotations

import argparse
import json
import math
import numbers
import sys
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

NORMALIZATION_TOP_COLUMNS = [
    "dataset",
    "model",
    "horizon",
    "mae_train_frozen",
    "mae_oracle_global",
    "mae_delta",
    "legacy_point_score_train_frozen",
    "legacy_point_score_oracle_global",
    "legacy_point_score_delta",
    "proxy_utility_score_train_frozen",
    "proxy_utility_score_oracle_global",
    "proxy_utility_score_delta",
    "astrolabe_full_train_frozen",
    "astrolabe_full_oracle_global",
    "astrolabe_full_delta",
    "abs_astrolabe_full_delta",
]

LOSS_TOP_COLUMNS = [
    "dataset",
    "model",
    "loss",
    "mae_mean",
    "proxy_utility_mean",
    "astrolabe_full_mean",
    "mse_mae_mean",
    "mse_proxy_utility_mean",
    "mse_astrolabe_full_mean",
    "delta_mae_vs_mse",
    "delta_proxy_utility_vs_mse",
    "delta_astrolabe_full_vs_mse",
]


def _bool_series(values: pd.Series) -> pd.Series:
    return values.astype(str).str.lower().isin({"true", "1", "yes"})


def _clean_scalar(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    return value


def _records(frame: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise AssertionError(f"Missing expected columns: {missing}")
    rows = []
    for record in frame[columns].to_dict("records"):
        rows.append({key: _clean_scalar(value) for key, value in record.items()})
    return rows


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise AssertionError(f"Required source table is missing: {path}")
    return pd.read_csv(path)


def _practical_protocol_datasets(path: Path) -> list[str]:
    if not path.exists():
        raise AssertionError(f"Required horizon protocol file is missing: {path}")
    datasets = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("- dataset:"):
            datasets.append(stripped.split(":", 1)[1].strip().strip("'\""))
    return datasets


def _winner_frame(real: pd.DataFrame) -> pd.DataFrame:
    specs = [
        ("mae", "min", "winner_mae"),
        ("astrolabe_full", "max", "winner_astrolabe"),
        ("proxy_utility_score", "max", "winner_proxy"),
        ("legacy_point_score", "max", "winner_legacy"),
    ]
    merged: pd.DataFrame | None = None
    for value_col, direction, output_col in specs:
        rows = []
        ascending = direction == "min"
        for (dataset, scaling), group in real.groupby(["dataset", "scaling"], sort=True):
            best = group.sort_values(value_col, ascending=ascending).iloc[0]
            rows.append({"dataset": dataset, "scaling": scaling, output_col: best["model"]})
        part = pd.DataFrame(rows)
        merged = part if merged is None else merged.merge(part, on=["dataset", "scaling"])
    if merged is None:
        raise AssertionError("No real-panel rows available to derive winners.")
    return merged


def _metric_table_consistency(source_root: Path) -> list[str]:
    real = _read_csv(source_root / "02_real_audit_clean.csv")
    disagreement = _read_csv(source_root / "03_real_metric_disagreement.csv")
    derived = _winner_frame(real)
    merged = disagreement.merge(derived, on=["dataset", "scaling"], suffixes=("_table", "_derived"))
    failures = []

    if len(merged) != len(disagreement):
        failures.append(
            "03_real_metric_disagreement.csv has rows that cannot be matched "
            "to 02_real_audit_clean.csv by dataset/scaling."
        )

    for _, row in merged.iterrows():
        cell = f"{row['dataset']}/{row['scaling']}"
        for column in ["winner_mae", "winner_astrolabe", "winner_proxy", "winner_legacy"]:
            table_value = row[f"{column}_table"]
            derived_value = row[f"{column}_derived"]
            if table_value != derived_value:
                failures.append(
                    f"{cell} {column} mismatch: table={table_value!r}, "
                    f"derived_from_02={derived_value!r}"
                )
    return failures


def _rank_pair(rank: pd.DataFrame, left: str, right: str) -> dict[str, float]:
    match = rank[(rank["view_left"] == left) & (rank["view_right"] == right)]
    if match.empty:
        raise AssertionError(f"Missing rank-disagreement row for {left} versus {right}")
    row = match.iloc[0]
    return {
        "mean_abs_rank_diff": float(row["mean_abs_rank_diff"]),
        "max_abs_rank_diff": float(row["max_abs_rank_diff"]),
    }


def build_actual_claims(artifact_root: Path) -> dict[str, Any]:
    source_root = artifact_root / "source_tables"
    horizon_root = artifact_root / "evidence" / "horizon_protocol"

    legacy_horizon = _read_csv(horizon_root / "legacy_common_deep_short_vs_long_summary.csv")
    practical_horizon = _read_csv(horizon_root / "practical_v3_deep_short_vs_long_summary.csv")
    legacy_changed = _bool_series(legacy_horizon["baseline_winner_changed"])
    practical_changed = _bool_series(practical_horizon["baseline_winner_changed"])

    metric = _read_csv(source_root / "03_real_metric_disagreement.csv")
    ast_matches_mae = _bool_series(metric["ast_matches_mae"])
    oracle = metric["scaling"].astype(str).eq("oracle_global")

    normalization = _read_csv(source_root / "05_normalization_sensitivity.csv")
    normalization_top = normalization.sort_values("abs_astrolabe_full_delta", ascending=False).head(5)

    rank = _read_csv(source_root / "10_rank_flip_matrix.csv")
    proxy_corr = _read_csv(source_root / "11_proxy_utility_correlations.csv")

    loss = _read_csv(source_root / "08_loss_best_vs_mse.csv")
    loss_top = loss[loss["delta_astrolabe_full_vs_mse"] > 0.0].sort_values(
        "delta_astrolabe_full_vs_mse",
        ascending=False,
    )

    modern = _read_csv(source_root / "06_modern_sanity_vs_real_best.csv")
    beats_ast = _bool_series(modern["beats_best_real_on_astrolabe"])
    beats_mae = _bool_series(modern["beats_best_real_on_mae"])

    return {
        "horizon_protocol": {
            "benchmark_grid_96_to_720": {
                "source_file": "paper_artifacts/evidence/horizon_protocol/legacy_common_deep_short_vs_long_summary.csv",
                "n_datasets": int(len(legacy_horizon)),
                "winner_changed": int(legacy_changed.sum()),
                "winner_unchanged": int((~legacy_changed).sum()),
                "changed_datasets": legacy_horizon.loc[legacy_changed, "dataset"].astype(str).tolist(),
            },
            "task_grounded_practical": {
                "source_file": "paper_artifacts/evidence/horizon_protocol/practical_v3_deep_short_vs_long_summary.csv",
                "n_datasets": int(len(practical_horizon)),
                "winner_changed": int(practical_changed.sum()),
                "winner_unchanged": int((~practical_changed).sum()),
                "changed_datasets": practical_horizon.loc[practical_changed, "dataset"].astype(str).tolist(),
            },
            "practical_protocol_datasets": _practical_protocol_datasets(
                horizon_root / "practical_horizon_protocol_common_datasets.yaml"
            ),
        },
        "metric_disagreement": {
            "oracle_global_cells": {
                "n_cells": int(oracle.sum()),
                "mae_astrolabe_full_disagreements": int(((~ast_matches_mae) & oracle).sum()),
                "disagreement_datasets": metric.loc[(~ast_matches_mae) & oracle, "dataset"].astype(str).tolist(),
            },
            "all_dataset_scaling_cells": {
                "n_cells": int(len(metric)),
                "mae_astrolabe_full_disagreements": int((~ast_matches_mae).sum()),
                "disagreement_cells": _records(
                    metric.loc[~ast_matches_mae],
                    ["dataset", "scaling", "winner_astrolabe", "winner_mae"],
                ),
            },
        },
        "normalization_top": {
            "source_file": "paper_artifacts/source_tables/05_normalization_sensitivity.csv",
            "sort_by": "abs_astrolabe_full_delta",
            "descending": True,
            "top_n": 5,
            "columns": NORMALIZATION_TOP_COLUMNS,
            "rows": _records(normalization_top, NORMALIZATION_TOP_COLUMNS),
        },
        "rank_disagreement": {
            "source_file": "paper_artifacts/source_tables/10_rank_flip_matrix.csv",
            "astrolabe_full_vs_pointwise": _rank_pair(rank, "astrolabe_full", "legacy_pointwise"),
            "pointwise_vs_proxy": _rank_pair(rank, "legacy_pointwise", "proxy_utility"),
        },
        "proxy_utility_correlations": {
            "source_file": "paper_artifacts/source_tables/11_proxy_utility_correlations.csv",
            "legacy_point_score": float(
                proxy_corr.loc[proxy_corr["metric_view"] == "legacy_point_score", "proxy_corr"].iloc[0]
            ),
            "astrolabe_min": float(proxy_corr.loc[proxy_corr["metric_view"] == "astrolabe_min", "proxy_corr"].iloc[0]),
            "astrolabe_full": float(proxy_corr.loc[proxy_corr["metric_view"] == "astrolabe_full", "proxy_corr"].iloc[0]),
        },
        "loss_top_improvements": {
            "source_file": "paper_artifacts/source_tables/08_loss_best_vs_mse.csv",
            "sort_by": "delta_astrolabe_full_vs_mse",
            "descending": True,
            "minimum_delta_astrolabe_full_vs_mse": 0.0,
            "top_n": int(len(loss_top)),
            "columns": LOSS_TOP_COLUMNS,
            "rows": _records(loss_top, LOSS_TOP_COLUMNS),
        },
        "timesfm_sanity": {
            "source_file": "paper_artifacts/source_tables/06_modern_sanity_vs_real_best.csv",
            "n_datasets": int(len(modern)),
            "beats_best_real_on_astrolabe": int(beats_ast.sum()),
            "beats_best_real_on_mae": int(beats_mae.sum()),
            "beats_astrolabe_datasets": modern.loc[beats_ast, "dataset"].astype(str).tolist(),
            "beats_mae_datasets": modern.loc[beats_mae, "dataset"].astype(str).tolist(),
        },
    }


def load_expectations(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise AssertionError(f"Claim expectation file is missing: {path}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _compare_value(path: str, actual: Any, expected: Any, tolerance: float, failures: list[str]) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            failures.append(f"{path}: expected dict, got {type(actual).__name__}")
            return
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        if missing:
            failures.append(f"{path}: missing keys in actual result: {missing}")
        if extra:
            failures.append(f"{path}: unexpected keys in actual result: {extra}")
        for key in expected:
            if key in actual:
                _compare_value(f"{path}.{key}", actual[key], expected[key], tolerance, failures)
        return

    if isinstance(expected, list):
        if not isinstance(actual, list):
            failures.append(f"{path}: expected list, got {type(actual).__name__}")
            return
        if len(actual) != len(expected):
            failures.append(f"{path}: expected length {len(expected)}, got {len(actual)}")
            return
        for index, (actual_item, expected_item) in enumerate(zip(actual, expected)):
            _compare_value(f"{path}[{index}]", actual_item, expected_item, tolerance, failures)
        return

    if isinstance(expected, bool):
        if actual is not expected:
            failures.append(f"{path}: expected {expected!r}, got {actual!r}")
        return

    if isinstance(expected, numbers.Real) and not isinstance(expected, bool):
        if not isinstance(actual, numbers.Real) or isinstance(actual, bool):
            failures.append(f"{path}: expected numeric {expected!r}, got {actual!r}")
            return
        if not math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=tolerance):
            failures.append(f"{path}: expected {expected!r}, got {actual!r}")
        return

    if actual != expected:
        failures.append(f"{path}: expected {expected!r}, got {actual!r}")


def check_claims(artifact_root: Path, expectation_path: Path) -> list[str]:
    expectations = load_expectations(expectation_path)
    tolerance = float(expectations.get("float_abs_tolerance", 1e-12))
    expected_claims = {key: value for key, value in expectations.items() if key != "float_abs_tolerance"}
    actual_claims = build_actual_claims(artifact_root)

    failures = _metric_table_consistency(artifact_root / "source_tables")
    _compare_value("claims", actual_claims, expected_claims, tolerance, failures)

    practical_summary_datasets = set(
        _read_csv(artifact_root / "evidence" / "horizon_protocol" / "practical_v3_deep_short_vs_long_summary.csv")[
            "dataset"
        ].astype(str)
    )
    protocol_datasets = set(actual_claims["horizon_protocol"]["practical_protocol_datasets"])
    if practical_summary_datasets != protocol_datasets:
        failures.append(
            "practical_v3 summary datasets do not match practical_horizon_protocol_common_datasets.yaml: "
            f"summary={sorted(practical_summary_datasets)}, protocol={sorted(protocol_datasets)}"
        )

    if actual_claims["timesfm_sanity"]["beats_astrolabe_datasets"] != actual_claims["timesfm_sanity"]["beats_mae_datasets"]:
        failures.append("TimesFM ASTROLABE-beat and MAE-beat dataset lists differ.")

    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assert manuscript claim anchors against released source tables.")
    parser.add_argument(
        "--artifact-root",
        default=str(ROOT / "paper_artifacts"),
        help="Path to the paper_artifacts directory.",
    )
    parser.add_argument(
        "--expectations",
        default=str(ROOT / "configs" / "claim_expectations.json"),
        help="Path to the hard claim expectation JSON.",
    )
    args = parser.parse_args(argv)

    failures = check_claims(Path(args.artifact_root), Path(args.expectations))
    if failures:
        print("Manuscript claim assertions failed:", file=sys.stderr)
        for failure in failures:
            print(f"- {failure}", file=sys.stderr)
        return 1
    print("Manuscript claim assertions passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
