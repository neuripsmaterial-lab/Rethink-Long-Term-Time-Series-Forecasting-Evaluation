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

from audit_loss_bench.analysis import load_table_tree  # noqa: E402
from audit_loss_bench.utils import ensure_dir  # noqa: E402


def _placeholder(path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.text(0.5, 0.5, f"No data for {title}", ha="center", va="center")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    out = ensure_dir(args.output)
    metrics = load_table_tree(args.root, "metrics_agg.csv")
    metamers = load_table_tree(args.root, "metamers.csv")

    if metrics.empty:
        _placeholder(out / "appendix_metric_hist.png", "metric histogram")
    else:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(metrics["astrolabe_full"], kde=True, ax=ax)
        ax.set_title("ASTROLABE-Full Distribution")
        fig.tight_layout()
        fig.savefig(out / "appendix_metric_hist.png", dpi=150)
        plt.close(fig)

    if metamers.empty:
        _placeholder(out / "appendix_metamers.png", "metamers")
    else:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.scatterplot(metamers, x="anchor_diff", y="astrolabe_full_diff", hue="dataset", ax=ax)
        ax.set_title("Metamer Candidates")
        fig.tight_layout()
        fig.savefig(out / "appendix_metamers.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
