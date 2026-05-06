from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

from common import *


VIEW_LABELS = {
    "MAE": "MAE",
    "legacy_pointwise": "Legacy pointwise",
    "ASTROLABE-Min": "ASTROLABE-Min",
    "ASTROLABE-Full": "ASTROLABE-Full",
}


def _winner_alignment(winners):
    ast = winners["ASTROLABE-Full"]
    mae = winners["MAE"]
    utility = winners["utility"]
    return {
        "both_match": int(((ast == utility) & (mae == utility)).sum()),
        "ast_only": int(((ast == utility) & (mae != utility)).sum()),
        "mae_only": int(((ast != utility) & (mae == utility)).sum()),
        "neither": int(((ast != utility) & (mae != utility)).sum()),
    }


def main():
    real = load_real()
    winners = get_winner_summary(real)
    winners["setting_label"] = [
        f"{dataset_label(d)}\n{scaling_label(s)}" for d, s in winners[["dataset", "scaling"]].itertuples(index=False)
    ]
    table1 = build_table1(real).set_index("view")
    rank = rank_stats(real)
    order = ["MAE", "legacy_pointwise", "ASTROLABE-Min", "ASTROLABE-Full"]

    model_order = ["naive", "seasonal_naive", "ridge", "dlinear", "patchtst"]
    model_to_idx = {model: idx for idx, model in enumerate(model_order)}
    winner_matrix = np.vstack(
        [
            winners["MAE"].map(model_to_idx).to_numpy(),
            winners["ASTROLABE-Full"].map(model_to_idx).to_numpy(),
            winners["utility"].map(model_to_idx).to_numpy(),
        ]
    )
    alignment = _winner_alignment(winners)

    fig = plt.figure(figsize=(13.6, 8.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.3, 1.3, 1.0], wspace=0.36, hspace=0.48)

    ax = fig.add_subplot(gs[:, :2])
    label_panel(ax, "a")
    cmap = ListedColormap([MODEL_COLORS[model] for model in model_order])
    ax.imshow(winner_matrix, aspect="auto", cmap=cmap, vmin=-0.5, vmax=len(model_order) - 0.5)
    ax.set_yticks([0, 1, 2], ["MAE", "ASTROLABE-Full", "Current utility"])
    ax.set_xticks(range(len(winners)), winners["setting_label"], rotation=0)
    ax.tick_params(axis="x", labelsize=9)
    ax.set_title("Winner identity depends on the evaluation view")
    for x in range(len(winners) + 1):
        ax.axvline(x - 0.5, color="white", linewidth=1.2, alpha=0.9)
    for y in range(4):
        ax.axhline(y - 0.5, color="white", linewidth=1.2, alpha=0.9)
    for idx, row in winners.reset_index(drop=True).iterrows():
        if row["ASTROLABE-Full"] == row["utility"] and row["MAE"] != row["utility"]:
            edge = "#1b7f3b"
            linewidth = 2.6
        elif row["MAE"] != row["utility"] and row["ASTROLABE-Full"] != row["utility"]:
            edge = "#c46b00"
            linewidth = 2.2
        else:
            edge = "#4b4b4b"
            linewidth = 1.3
        ax.add_patch(
            plt.Rectangle((idx - 0.5, -0.5), 1.0, 3.0, fill=False, edgecolor=edge, linewidth=linewidth)
        )
    legend_handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=MODEL_COLORS[m], markersize=10, label=model_label(m))
        for m in model_order
    ]
    ax.legend(
        handles=legend_handles,
        bbox_to_anchor=(1.01, 1.02),
        loc="upper left",
        frameon=False,
        title="Winning model",
    )
    ax.text(
        0.0,
        -0.18,
        (
            f"Green outlines: ASTROLABE-Full matches the utility winner while MAE does not ({alignment['ast_only']}/12). "
            f"Amber outlines: neither MAE nor ASTROLABE-Full recovers the utility winner ({alignment['neither']}/12)."
        ),
        transform=ax.transAxes,
        fontsize=9.5,
        color="#333333",
        ha="left",
        va="top",
    )

    ax = fig.add_subplot(gs[0, 2])
    label_panel(ax, "b")
    vals = table1.loc[order, "winner_matches_current_utility"]
    bars = ax.barh(
        range(len(order)),
        vals,
        color=[VIEW_COLORS.get(name, "#666666") for name in order],
        alpha=0.9,
    )
    ax.set_yticks(range(len(order)), [VIEW_LABELS[name] for name in order])
    ax.set_xlim(0, 12)
    ax.set_xticks([0, 3, 6, 9, 12])
    ax.set_xlabel("Settings matched")
    ax.set_title("Winner agreement with utility")
    soften_axes(ax, "x")
    ax.invert_yaxis()
    for patch, value in zip(bars, vals):
        ax.text(value + 0.2, patch.get_y() + patch.get_height() / 2, f"{int(value)}/12", va="center", fontsize=10)

    ax = fig.add_subplot(gs[1, 2])
    label_panel(ax, "c")
    diffs = table1.loc[order, "mean_abs_rank_diff_to_utility"]
    corrs = table1.loc[order, "mean_rank_corr_with_utility"]
    bars = ax.barh(
        range(len(order)),
        diffs,
        color=[VIEW_COLORS.get(name, "#666666") for name in order],
        alpha=0.9,
    )
    ax.set_yticks(range(len(order)), [VIEW_LABELS[name] for name in order])
    ax.set_xlabel("Mean absolute rank difference")
    ax.set_title("Rank similarity to utility")
    soften_axes(ax, "x")
    ax.invert_yaxis()
    xmax = float(max(diffs) * 1.22)
    ax.set_xlim(0, xmax)
    for patch, diff, corr in zip(bars, diffs, corrs):
        ax.text(
            diff + xmax * 0.02,
            patch.get_y() + patch.get_height() / 2,
            f"{diff:.2f} | r={corr:.2f}",
            va="center",
            fontsize=9.5,
        )

    fig.suptitle("Figure 1 | Audit-aware evaluation changes benchmark conclusions", y=0.995)
    save_multi(fig, "fig1_benchmark_conclusions")


if __name__ == "__main__":
    main()
