from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def winners(frame: pd.DataFrame, value_col: str, direction: str) -> pd.DataFrame:
    ascending = direction == "min"
    rows = []
    for (dataset, scaling), group in frame.groupby(["dataset", "scaling"], sort=True):
        best = group.sort_values(value_col, ascending=ascending).iloc[0]
        rows.append({"dataset": dataset, "scaling": scaling, f"winner_{value_col}": best["model"]})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild compact claim-check tables from released CSV artifacts.")
    parser.add_argument("--artifact-root", default="paper_artifacts", help="Path to the paper_artifacts directory.")
    parser.add_argument("--output", default="reproduced_outputs/claim_tables", help="Output directory.")
    args = parser.parse_args()

    root = Path(args.artifact_root)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    real = pd.read_csv(root / "source_tables" / "02_real_audit_clean.csv")
    parts = [
        winners(real, "mae", "min"),
        winners(real, "astrolabe_full", "max"),
        winners(real, "proxy_utility_score", "max"),
        winners(real, "legacy_point_score", "max"),
    ]
    merged = parts[0]
    for part in parts[1:]:
        merged = merged.merge(part, on=["dataset", "scaling"])
    merged.to_csv(out / "rebuilt_cellwise_winners.csv", index=False)

    summary_rows = []
    for view_col in ["winner_mae", "winner_legacy_point_score", "winner_astrolabe_full"]:
        summary_rows.append(
            {
                "view": view_col.replace("winner_", ""),
                "matches_proxy_construct": int((merged[view_col] == merged["winner_proxy_utility_score"]).sum()),
                "disagrees_with_mae": int((merged[view_col] != merged["winner_mae"]).sum()),
                "n_cells": int(len(merged)),
            }
        )
    pd.DataFrame(summary_rows).to_csv(out / "rebuilt_winner_agreement_summary.csv", index=False)
    print(f"Wrote rebuilt claim-check tables to {out}")


if __name__ == "__main__":
    main()
