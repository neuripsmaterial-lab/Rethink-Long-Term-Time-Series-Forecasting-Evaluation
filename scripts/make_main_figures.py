#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit_loss_bench.analysis import load_table_tree, normalization_sensitivity, rank_flip_matrix, rank_views  # noqa: E402
from audit_loss_bench.utils import ensure_dir  # noqa: E402


def _save_empty(output: Path, name: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.text(0.5, 0.5, f"No data for {title}", ha="center", va="center")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / name, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    out = ensure_dir(args.output)
    metrics = load_table_tree(args.root, "metrics_agg.csv")
    views = load_table_tree(args.root, "ranks.csv")

    synth = metrics[metrics["panel"] == "synthetic"] if not metrics.empty else pd.DataFrame()
    if synth.empty:
        _save_empty(out, "fig1_synthetic_overview.png", "synthetic overview")
    else:
        summary = synth.groupby("dataset", as_index=False)["astrolabe_full"].mean()
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(summary, x="dataset", y="astrolabe_full", ax=ax)
        ax.set_title("Synthetic Audit Overview")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(out / "fig1_synthetic_overview.png", dpi=150)
        plt.close(fig)

    if views.empty:
        _save_empty(out, "fig2_rank_flip.png", "rank flip")
    else:
        rank_flip = rank_flip_matrix(rank_views(views))
        if rank_flip.empty:
            _save_empty(out, "fig2_rank_flip.png", "rank flip")
        else:
            pivot = rank_flip.pivot(index="view_left", columns="view_right", values="mean_abs_rank_diff")
            fig, ax = plt.subplots(figsize=(7, 5))
            sns.heatmap(pivot, annot=True, fmt=".2f", cmap="viridis", ax=ax)
            ax.set_title("Mean Absolute Rank Difference")
            fig.tight_layout()
            fig.savefig(out / "fig2_rank_flip.png", dpi=150)
            plt.close(fig)

    norm = normalization_sensitivity(metrics)
    if norm.empty:
        _save_empty(out, "fig3_normalization_sensitivity.png", "normalization sensitivity")
    else:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(norm, x="legacy_point_score_delta", y="astrolabe_full_delta", hue="dataset", ax=ax)
        ax.set_title("Normalization Sensitivity")
        fig.tight_layout()
        fig.savefig(out / "fig3_normalization_sensitivity.png", dpi=150)
        plt.close(fig)

    loss = metrics[metrics["panel"].isin(["loss_audit_real", "loss_audit_synthetic"])] if not metrics.empty else pd.DataFrame()
    if loss.empty:
        _save_empty(out, "fig4_loss_audit.png", "loss audit")
    else:
        summary = loss.groupby(["model", "loss"], as_index=False)["astrolabe_full"].mean()
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(summary, x="loss", y="astrolabe_full", hue="model", ax=ax)
        ax.set_title("Loss Audit")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(out / "fig4_loss_audit.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
