from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from common import *


def _anchor_label(anchor_metric: str) -> str:
    return "MAE-anchor" if anchor_metric == "mae" else "Legacy-anchor"


def _anchor_margin_column(anchor_metric: str) -> str:
    return "mae_margin_signed" if anchor_metric == "mae" else "legacy_point_score_margin_signed"


def _pair_label(row) -> str:
    return (
        f"{dataset_label(row['dataset'])} {scaling_label(row['scaling'])} | "
        f"{model_label(row['model_left']).replace(chr(10), ' ')} vs {model_label(row['model_right']).replace(chr(10), ' ')}"
    )


def main():
    near = augment_near_ties().copy()
    near["anchor_margin_abs"] = [
        abs(row[_anchor_margin_column(row["anchor_metric"])]) for _, row in near.iterrows()
    ]
    near["ast_margin_abs"] = near["astrolabe_full_margin_signed"].abs()
    near["utility_margin_abs"] = near["proxy_utility_score_margin_signed"].abs()
    near["ast_utility_concordant"] = (
        np.sign(near["astrolabe_full_margin_signed"]) == np.sign(near["proxy_utility_score_margin_signed"])
    )

    fig = plt.figure(figsize=(13.8, 8.8))
    gs = fig.add_gridspec(2, 2, hspace=0.44, wspace=0.34)

    ax = fig.add_subplot(gs[0, 0])
    label_panel(ax, "a")
    for anchor_metric, color in [("mae", VIEW_COLORS["MAE"]), ("legacy_point_score", VIEW_COLORS["legacy_pointwise"])]:
        sub = near[near["anchor_metric"] == anchor_metric]
        ax.scatter(
            sub["anchor_margin_abs"],
            sub["ast_margin_abs"],
            s=60,
            color=color,
            alpha=0.85,
            label=_anchor_label(anchor_metric),
            edgecolor="white",
            linewidth=0.6,
        )
    xmin = float(min(near["anchor_margin_abs"].min(), near["ast_margin_abs"].min()) * 0.7)
    xmax = float(max(near["anchor_margin_abs"].max(), near["ast_margin_abs"].max()) * 1.3)
    ref = np.geomspace(max(xmin, 1e-6), xmax, 200)
    ax.plot(ref, ref, linestyle="--", color="#7a7a7a", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(max(xmin, 1e-6), xmax)
    ax.set_ylim(max(xmin, 1e-6), xmax)
    ax.set_xlabel("Anchor decision margin")
    ax.set_ylabel("ASTROLABE-Full decision margin")
    ax.set_title("Near-ties under the anchor are not near-ties under ASTROLABE")
    soften_axes(ax, "both")
    ax.legend(frameon=False, loc="lower right")

    ax = fig.add_subplot(gs[0, 1])
    label_panel(ax, "b")
    markers = {"mae": "o", "legacy_point_score": "s"}
    for anchor_metric, color in [("mae", VIEW_COLORS["MAE"]), ("legacy_point_score", VIEW_COLORS["legacy_pointwise"])]:
        sub = near[near["anchor_metric"] == anchor_metric]
        ax.scatter(
            sub["astrolabe_full_margin_signed"],
            sub["proxy_utility_score_margin_signed"],
            s=62,
            color=color,
            alpha=0.85,
            marker=markers[anchor_metric],
            label=_anchor_label(anchor_metric),
            edgecolor="white",
            linewidth=0.6,
        )
    ax.axhline(0.0, color="#888888", linewidth=1.0)
    ax.axvline(0.0, color="#888888", linewidth=1.0)
    ax.set_xlabel("ASTROLABE-Full signed margin")
    ax.set_ylabel("Utility signed margin")
    ax.set_title("ASTROLABE resolves near-ties in the same direction as utility")
    soften_axes(ax, "both")
    ax.legend(frameon=False, loc="lower right")
    concordant = int(near["ast_utility_concordant"].sum())
    ax.text(
        0.02,
        0.98,
        f"ASTROLABE and utility agree on sign for {concordant}/{len(near)} pairs",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#d0d0d0"),
    )

    ax = fig.add_subplot(gs[1, 0])
    label_panel(ax, "c")
    table2 = build_table2(near)
    x = np.arange(len(table2))
    width = 0.34
    ast_bars = ax.bar(
        x - width / 2,
        table2["n_astrolabe_utility_concordant"],
        width,
        color=VIEW_COLORS["ASTROLABE-Full"],
        label="ASTROLABE-Full",
    )
    anchor_bars = ax.bar(
        x + width / 2,
        table2["n_anchor_utility_concordant"],
        width,
        color=[VIEW_COLORS["MAE"], VIEW_COLORS["legacy_pointwise"]],
        label="Anchor metric",
    )
    ax.set_xticks(x, ["MAE-anchored pairs", "Legacy-anchored pairs"])
    ax.set_ylabel("Utility-concordant resolutions")
    ax.set_ylim(0, 13)
    ax.set_title("ASTROLABE resolves more local ambiguities than the anchors")
    soften_axes(ax, "y")
    for patch, total in zip(ast_bars, table2["n_astrolabe_utility_concordant"]):
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            patch.get_height() + 0.25,
            f"{int(total)}/12",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    for patch, total in zip(anchor_bars, table2["n_anchor_utility_concordant"]):
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            patch.get_height() + 0.25,
            f"{int(total)}/12",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.legend(frameon=False, loc="upper right")

    ax = fig.add_subplot(gs[1, 1])
    label_panel(ax, "d")
    top = near.sort_values(["utility_margin_abs", "ast_margin_abs"], ascending=False).head(6).copy()
    top = top.iloc[::-1]
    ypos = np.arange(len(top))
    ax.hlines(ypos, top["anchor_margin_abs"], top["utility_margin_abs"], color="#d9d9d9", linewidth=2.0, zorder=1)
    ax.scatter(top["anchor_margin_abs"], ypos, color="#6b6b6b", s=40, marker="s", label="Anchor margin", zorder=3)
    ax.scatter(
        top["ast_margin_abs"],
        ypos,
        color=VIEW_COLORS["ASTROLABE-Full"],
        s=55,
        marker="o",
        label="ASTROLABE-Full margin",
        zorder=4,
    )
    ax.scatter(
        top["utility_margin_abs"],
        ypos,
        color=VIEW_COLORS["utility"],
        s=60,
        marker="D",
        label="Utility margin",
        zorder=5,
    )
    ax.set_xscale("log")
    ax.set_yticks(ypos, [_pair_label(row) for _, row in top.iterrows()])
    ax.set_xlabel("Absolute pairwise margin")
    ax.set_title("Representative pairs: tiny anchor gap, larger ASTROLABE and utility gap")
    soften_axes(ax, "x")
    ax.legend(frameon=False, loc="lower right")

    fig.suptitle("Figure 2 | Pairwise near-tie analysis shows where ASTROLABE is locally decisive", y=0.995)
    save_multi(fig, "fig2_near_tie_resolution")


if __name__ == "__main__":
    main()
