#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "paper_artifacts" / "source_tables"
FIG_DIR = ROOT / "paper_artifacts" / "final_figures"

TEAL_DARK = "#1F8E8E"
TEAL_MID = "#79C1C7"
TEAL_LIGHT = "#C8E6EF"
ORANGE_DARK = "#D97908"
ORANGE_LIGHT = "#EFB47A"


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(SOURCE_DIR / name)


def render_combined_audit_results() -> Path:
    disagreement = _read("03_real_metric_disagreement.csv")
    normalization = _read("05_normalization_sensitivity.csv")
    loss = _read("08_loss_best_vs_mse.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4), constrained_layout=True)

    ax = axes[0]
    labels = ["MAE vs\nAST-Full", "Pointwise vs\nProxy", "AST-Full vs\nProxy"]
    means = [
        1.0 - disagreement["ast_matches_mae"].mean(),
        1.0 - disagreement["legacy_matches_proxy"].mean(),
        1.0 - disagreement["ast_matches_proxy"].mean(),
    ]
    bars = ax.bar(labels, means, color=[TEAL_DARK, TEAL_MID, TEAL_LIGHT], edgecolor="white")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Winner disagreement rate")
    ax.set_title("A. Metric view changes winners")
    for bar, value in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.03, f"{value:.2f}", ha="center", va="bottom")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    neural = normalization[normalization["model"].isin(["patchtst", "dlinear"])].copy()
    neural = neural.sort_values("astrolabe_full_delta")
    colors = [
        ORANGE_DARK
        if value < -0.03
        else ORANGE_LIGHT
        if value < 0
        else TEAL_LIGHT
        if value < 0.01
        else TEAL_MID
        if value < 0.03
        else TEAL_DARK
        for value in neural["astrolabe_full_delta"]
    ]
    ax.barh(range(len(neural)), neural["astrolabe_full_delta"], color=colors, edgecolor="white")
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_yticks(
        range(len(neural)),
        [f"{row.dataset.title()} {row.model.upper() if row.model == 'dlinear' else 'PatchTST'}" for row in neural.itertuples()],
    )
    ax.set_xlabel("AST-Full delta: oracle/global minus train-window")
    ax.set_title("B. Future statistics can shift scores")
    ax.grid(axis="x", alpha=0.25)

    ax = axes[2]
    top_loss = loss.sort_values("delta_astrolabe_full_vs_mse", ascending=False).head(5).iloc[::-1]
    ax.barh(
        range(len(top_loss)),
        top_loss["delta_astrolabe_full_vs_mse"],
        color=[TEAL_LIGHT, TEAL_LIGHT, TEAL_LIGHT, TEAL_MID, TEAL_DARK],
        edgecolor="white",
    )
    ax.set_yticks(
        range(len(top_loss)),
        [f"{row.dataset.title()} {row.model} {row.loss.replace('_', '-')}" for row in top_loss.itertuples()],
    )
    ax.set_xlabel("AST-Full improvement over MSE")
    ax.set_title("C. Training loss changes utility view")
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle("Three empirical signals from the compact real-data panel", fontsize=14, fontweight="bold")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "fig2_combined_audit_results.png.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    out = render_combined_audit_results()
    print(out)


if __name__ == "__main__":
    main()
