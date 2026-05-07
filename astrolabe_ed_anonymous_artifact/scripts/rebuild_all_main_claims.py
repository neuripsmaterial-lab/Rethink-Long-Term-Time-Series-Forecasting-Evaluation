from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _bool_series(values: pd.Series) -> pd.Series:
    return values.astype(str).str.lower().isin({"true", "1", "yes"})


def write_horizon_summary(root: Path, out: Path) -> None:
    horizon_root = root / "evidence" / "horizon_protocol"
    rows = []
    for protocol, filename in [
        ("benchmark_grid_96_to_720", "legacy_common_deep_short_vs_long_summary.csv"),
        ("task_grounded_practical", "practical_v3_deep_short_vs_long_summary.csv"),
    ]:
        frame = pd.read_csv(horizon_root / filename)
        changed = _bool_series(frame["baseline_winner_changed"])
        rows.append(
            {
                "protocol": protocol,
                "source_file": f"paper_artifacts/evidence/horizon_protocol/{filename}",
                "n_datasets": int(len(frame)),
                "winner_changed": int(changed.sum()),
                "winner_unchanged": int((~changed).sum()),
                "changed_datasets": ";".join(frame.loc[changed, "dataset"].astype(str)),
                "unchanged_datasets": ";".join(frame.loc[~changed, "dataset"].astype(str)),
            }
        )
    pd.DataFrame(rows).to_csv(out / "rebuilt_horizon_protocol_summary.csv", index=False)


def write_metric_disagreement_summary(source_root: Path, out: Path) -> None:
    frame = pd.read_csv(source_root / "03_real_metric_disagreement.csv")
    ast_matches_mae = _bool_series(frame["ast_matches_mae"])
    ast_matches_proxy = _bool_series(frame["ast_matches_proxy"])
    legacy_matches_proxy = _bool_series(frame["legacy_matches_proxy"])
    mae_matches_proxy = _bool_series(frame["mae_matches_proxy"])
    oracle = frame["scaling"].astype(str).eq("oracle_global")
    rows = [
        {
            "summary": "all_dataset_scaling_cells",
            "n_cells": int(len(frame)),
            "mae_astrolabe_full_disagreements": int((~ast_matches_mae).sum()),
            "astrolabe_full_matches_proxy": int(ast_matches_proxy.sum()),
            "legacy_point_score_matches_proxy": int(legacy_matches_proxy.sum()),
            "mae_matches_proxy": int(mae_matches_proxy.sum()),
            "mean_corr_ast_proxy": float(frame["corr_ast_proxy"].mean()),
            "mean_corr_legacy_proxy": float(frame["corr_legacy_proxy"].mean()),
        },
        {
            "summary": "oracle_global_cells",
            "n_cells": int(oracle.sum()),
            "mae_astrolabe_full_disagreements": int(((~ast_matches_mae) & oracle).sum()),
            "astrolabe_full_matches_proxy": int((ast_matches_proxy & oracle).sum()),
            "legacy_point_score_matches_proxy": int((legacy_matches_proxy & oracle).sum()),
            "mae_matches_proxy": int((mae_matches_proxy & oracle).sum()),
            "mean_corr_ast_proxy": float(frame.loc[oracle, "corr_ast_proxy"].mean()),
            "mean_corr_legacy_proxy": float(frame.loc[oracle, "corr_legacy_proxy"].mean()),
        },
    ]
    pd.DataFrame(rows).to_csv(out / "rebuilt_metric_disagreement_summary.csv", index=False)


def write_normalization_summary(source_root: Path, out: Path) -> None:
    frame = pd.read_csv(source_root / "05_normalization_sensitivity.csv")
    ordered = frame.sort_values("abs_astrolabe_full_delta", ascending=False)
    ordered.to_csv(out / "rebuilt_normalization_sensitivity_sorted.csv", index=False)
    ordered.head(5).to_csv(out / "rebuilt_normalization_top5.csv", index=False)


def write_loss_summary(source_root: Path, out: Path) -> None:
    frame = pd.read_csv(source_root / "08_loss_best_vs_mse.csv")
    ordered = frame.sort_values("delta_astrolabe_full_vs_mse", ascending=False)
    ordered.to_csv(out / "rebuilt_loss_best_vs_mse_sorted.csv", index=False)
    ordered.head(5).to_csv(out / "rebuilt_loss_top5_vs_mse.csv", index=False)


def write_modern_summary(source_root: Path, out: Path) -> None:
    frame = pd.read_csv(source_root / "06_modern_sanity_vs_real_best.csv")
    beats_ast = _bool_series(frame["beats_best_real_on_astrolabe"])
    beats_mae = _bool_series(frame["beats_best_real_on_mae"])
    summary = pd.DataFrame(
        [
            {
                "n_datasets": int(len(frame)),
                "timesfm_beats_best_real_on_astrolabe": int(beats_ast.sum()),
                "timesfm_beats_best_real_on_mae": int(beats_mae.sum()),
                "beats_astrolabe_datasets": ";".join(frame.loc[beats_ast, "dataset"].astype(str)),
                "beats_mae_datasets": ";".join(frame.loc[beats_mae, "dataset"].astype(str)),
            }
        ]
    )
    summary.to_csv(out / "rebuilt_modern_sanity_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild compact main-claim summaries from released source artifacts.")
    parser.add_argument("--artifact-root", default="paper_artifacts", help="Path to the paper_artifacts directory.")
    parser.add_argument("--output", default="reproduced_outputs/main_claims", help="Output directory.")
    args = parser.parse_args()

    root = Path(args.artifact_root)
    source_root = root / "source_tables"
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    write_horizon_summary(root, out)
    write_metric_disagreement_summary(source_root, out)
    write_normalization_summary(source_root, out)
    write_loss_summary(source_root, out)
    write_modern_summary(source_root, out)
    print(f"Wrote rebuilt main-claim summaries to {out}")


if __name__ == "__main__":
    main()
