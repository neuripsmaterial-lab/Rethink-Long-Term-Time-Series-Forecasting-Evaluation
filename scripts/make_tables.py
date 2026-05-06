#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit_loss_bench.analysis import (  # noqa: E402
    load_table_tree,
    normalization_sensitivity,
    proxy_correlations,
    rank_flip_matrix,
    rank_views,
)
from audit_loss_bench.utils import ensure_dir  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    out = ensure_dir(args.output)
    metrics = load_table_tree(args.root, "metrics_agg.csv")
    view_rows = load_table_tree(args.root, "ranks.csv")

    if not metrics.empty:
        metrics.to_csv(out / "all_metrics_agg.csv", index=False)
        real_summary = metrics[metrics["panel"].isin(["real_audit", "modern_sanity"])].copy()
        if not real_summary.empty:
            real_summary.to_csv(out / "real_audit_summary.csv", index=False)
        loss_summary = metrics[metrics["panel"].isin(["loss_audit_real", "loss_audit_synthetic"])].copy()
        if not loss_summary.empty:
            loss_summary.to_csv(out / "loss_audit_summary.csv", index=False)
        norm = normalization_sensitivity(metrics)
        if not norm.empty:
            norm.to_csv(out / "normalization_sensitivity.csv", index=False)
        proxy = proxy_correlations(metrics)
        if not proxy.empty:
            proxy.to_csv(out / "proxy_utility_correlations.csv", index=False)

    if not view_rows.empty:
        ranked = rank_views(view_rows)
        ranked.to_csv(out / "ranked_views.csv", index=False)
        rank_flip = rank_flip_matrix(ranked)
        if not rank_flip.empty:
            rank_flip.to_csv(out / "rank_flip_matrix.csv", index=False)

    print(out)


if __name__ == "__main__":
    main()
