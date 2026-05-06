from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import *


LOSS_ORDER = [
    "mse",
    "mae",
    "huber",
    "first_diff_mae",
    "hybrid_balanced",
    "hybrid_extreme_sensitive",
]


def _setting_label(dataset: str, model: str) -> str:
    return f"{dataset_label(dataset)} / {model_label(model)}"


def _best_loss_counts(df: pd.DataFrame, rank_col: str) -> pd.Series:
    counts = (
        df.loc[df[rank_col] == 1.0, "loss"]
        .value_counts()
        .reindex(LOSS_ORDER, fill_value=0)
        .astype(int)
    )
    counts.index = [loss_label(v) for v in counts.index]
    return counts


def main():
    loss_seed = load_loss_seed()
    loss_best = load_loss_best()

    dataset_order = [d for d in ["weather", "exchange", "ettm1"] if d in loss_seed["dataset"].unique()]
    model_order = [m for m in ["patchtst", "dlinear"] if m in loss_seed["model"].unique()]
    row_order = [(d, m) for d in dataset_order for m in model_order]

    seed_table = (
        loss_seed.assign(setting=lambda d: d.apply(lambda r: _setting_label(r["dataset"], r["model"]), axis=1))
        .pivot(index="setting", columns="loss", values="astrolabe_full_mean")
        .reindex([_setting_label(d, m) for d, m in row_order])
        .reindex(columns=LOSS_ORDER)
    )
    heat_values = seed_table.to_numpy(dtype=float)
    heat_min = float(np.nanmin(heat_values))
    heat_max = float(np.nanmax(heat_values))

    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.05, 1.0],
        width_ratios=[1.15, 1.0],
        hspace=0.35,
        wspace=0.28,
    )

    # Panel a: seed-averaged ASTROLABE-Full heatmap across loss families.
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(
        heat_values,
        cmap="viridis",
        aspect="auto",
        vmin=heat_min,
        vmax=heat_max,
    )
    ax.set_xticks(range(len(LOSS_ORDER)), [loss_label(v) for v in LOSS_ORDER], rotation=25, ha="right")
    ax.set_yticks(range(len(seed_table.index)), seed_table.index)
    ax.set_title("Seed-averaged ASTROLABE-Full by loss choice")
    ax.set_xlabel("Training loss")
    ax.set_ylabel("Dataset / model")
    soften_axes(ax, grid_axis="both")
    for i, row in enumerate(seed_table.itertuples(index=False)):
        best_j = int(np.nanargmax(np.asarray(row, dtype=float)))
        ax.add_patch(
            plt.Rectangle(
                (best_j - 0.5, i - 0.5),
                1,
                1,
                fill=False,
                edgecolor="#ffffff",
                linewidth=2.0,
            )
        )
        for j, value in enumerate(row):
            if np.isfinite(value):
                ax.text(
                    j,
                    i,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    color="white" if value > heat_min + (heat_max - heat_min) * 0.55 else "black",
                    fontsize=8,
                )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("ASTROLABE-Full mean")
    label_panel(ax, "a")

    # Panel b: delta versus MSE for the best loss per dataset/model in the audit summary.
    ax = fig.add_subplot(gs[0, 1])
    order = loss_best.sort_values("delta_astrolabe_full_vs_mse", ascending=True).reset_index(drop=True)
    y = np.arange(len(order))
    palette = {"weather": "#1f77b4", "exchange": "#ff7f0e", "ettm1": "#2ca02c"}
    markers = {"patchtst": "o", "dlinear": "s"}
    ax.axvline(0, color="#666666", linewidth=1.0)
    ax.axhline(-0.5, color="#e0e0e0", linewidth=0.8)
    for i, row in order.iterrows():
        color = palette.get(row["dataset"], "#444444")
        marker = markers.get(row["model"], "o")
        ax.scatter(
            row["delta_mae_vs_mse"],
            i,
            s=90,
            color=color,
            marker=marker,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        ax.scatter(
            row["delta_astrolabe_full_vs_mse"],
            i,
            s=140,
            color=color,
            marker=marker,
            facecolors="none",
            linewidth=1.8,
            zorder=4,
        )
        ax.text(
            max(row["delta_mae_vs_mse"], row["delta_astrolabe_full_vs_mse"]) + 0.01,
            i,
            f"{dataset_label(row['dataset'])} / {model_label(row['model'])}\n{loss_label(row['loss'])}",
            va="center",
            fontsize=8,
        )
        ax.set_yticks(y)
        ax.set_yticklabels([""] * len(y))
    ax.set_xlabel("Delta versus MSE baseline")
    ax.set_title("Loss choice can help one metric and hurt another")
    soften_axes(ax, grid_axis="x")
    label_panel(ax, "b")
    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#444444", markeredgecolor="white", markersize=8, label="MAE delta"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor="#444444", markersize=10, label="ASTROLABE delta"),
    ]
    ax.legend(handles=legend_handles, frameon=False, loc="lower right")

    # Panel c: weather audit with seed means and standard deviations.
    subgs = gs[1, 0].subgridspec(2, 1, hspace=0.16)
    weather = loss_seed[loss_seed["dataset"] == "weather"].copy()
    for idx, model in enumerate(model_order):
        ax = fig.add_subplot(subgs[idx, 0])
        sub = weather[weather["model"] == model].set_index("loss").reindex(LOSS_ORDER)
        x = np.arange(len(LOSS_ORDER))
        ax.errorbar(
            x,
            sub["astrolabe_full_mean"],
            yerr=sub["astrolabe_full_std"],
            color="#2ca02c",
            marker="o",
            linewidth=2.0,
            capsize=3,
            label="ASTROLABE-Full",
        )
        ax2 = ax.twinx()
        ax2.errorbar(
            x,
            sub["mae_mean"],
            yerr=sub["mae_std"],
            color="#d62728",
            marker="s",
            linestyle="--",
            linewidth=1.8,
            capsize=3,
            label="MAE",
        )
        ax.set_xlim(-0.3, len(LOSS_ORDER) - 0.7)
        ax.set_xticks(x, [loss_label(v) for v in LOSS_ORDER], rotation=25, ha="right")
        if idx == 0:
            ax.tick_params(labelbottom=False)
        ax.set_ylabel("ASTROLABE")
        ax2.set_ylabel("MAE")
        ax.set_title(f"Weather / {model_label(model)}")
        soften_axes(ax, grid_axis="y")
        if idx == 0:
            label_panel(ax, "c")
        if idx == 0:
            handles = [
                Line2D([0], [0], color="#2ca02c", marker="o", linewidth=2.0, label="ASTROLABE-Full"),
                Line2D([0], [0], color="#d62728", marker="s", linestyle="--", linewidth=1.8, label="MAE"),
            ]
            ax.legend(handles=handles, frameon=False, loc="upper right")
    fig.text(
        0.27,
        0.02,
        "Weather shows a seed-averaged case where the ranking is stable but objective-dependent.",
        ha="center",
        va="bottom",
        fontsize=9,
    )

    # Panel d: how often each loss is the best on the 36 audit settings.
    ax = fig.add_subplot(gs[1, 1])
    ast_counts = _best_loss_counts(loss_seed, "astrolabe_rank_within_dataset_model")
    mae_counts = _best_loss_counts(loss_seed, "mae_rank_within_dataset_model")
    x = np.arange(len(ast_counts))
    width = 0.36
    ax.bar(x - width / 2, ast_counts.values, width=width, color="#2ca02c", label="ASTROLABE-Full")
    ax.bar(x + width / 2, mae_counts.values, width=width, color="#d62728", label="MAE")
    ax.set_xticks(x, ast_counts.index, rotation=25, ha="right")
    ax.set_ylabel("Best-loss count")
    ax.set_title("Which loss wins most often across the 36 audited settings?")
    soften_axes(ax, grid_axis="y")
    for i, v in enumerate(ast_counts.values):
        ax.text(i - width / 2, v + 0.15, str(v), ha="center", va="bottom", fontsize=8, color="#1b5e20")
    for i, v in enumerate(mae_counts.values):
        ax.text(i + width / 2, v + 0.15, str(v), ha="center", va="bottom", fontsize=8, color="#8e1b1b")
    ax.legend(frameon=False, loc="upper right")
    label_panel(ax, "d")
    ax.text(
        0.0,
        -0.22,
        "Winner counts shift enough to look like an evaluation prior, not a technical footnote.",
        transform=ax.transAxes,
        fontsize=9,
    )

    fig.suptitle("Figure 5 | Loss choice behaves like a hidden evaluation prior", fontsize=15, y=0.98)
    save_multi(fig, "fig5_loss_hidden_prior")


if __name__ == "__main__":
    main()
