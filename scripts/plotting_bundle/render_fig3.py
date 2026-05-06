from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import *


REGIMES = [
    "smooth_seasonal",
    "trend_dominant",
    "intermittent",
    "regime_break",
    "bursty_event_heavy",
    "heteroskedastic",
]

DISTORTIONS = [
    "bias",
    "scale",
    "lag",
    "smoothing",
    "peak_clipping",
    "noise_burst",
]

SEVERITIES = [0.25, 0.50, 0.75, 1.00, 1.25]
REPO_ROOT = Path(__file__).resolve().parents[2]
WS5 = REPO_ROOT / "artifacts" / "v13_upgrade" / "ws5"


def _clean_frame(df: pd.DataFrame | None) -> pd.DataFrame | None:
    if df is None:
        return None
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].astype(str).str.strip()
    return out


def _as_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _label_distortion(distortion: str, severity: float) -> str:
    return f"{distortion}@{severity:.2f}"


def _pretty_distortion(label: str) -> str:
    distortion, severity = parse_distortion_label(label)
    return f"{distortion.replace('_', ' ')} @ {severity:.2f}"


def _search_overlay_case() -> dict:
    best = None
    fallback = None

    for regime in REGIMES:
        for seed in range(8):
            y_true = generate_regime(regime, seed=seed, length=256)
            candidates = []
            for distortion in DISTORTIONS:
                for severity in SEVERITIES:
                    label = _label_distortion(distortion, severity)
                    y_pred = apply_distortion(y_true, distortion, severity)
                    metrics = compute_metrics_for_pair(y_true, y_pred, y_true)
                    candidates.append(
                        {
                            "label": label,
                            "distortion": distortion,
                            "severity": severity,
                            "y_pred": y_pred,
                            "metrics": metrics,
                        }
                    )

            for left, right in combinations(candidates, 2):
                corr_left = float(left["metrics"]["pearson_r"])
                corr_right = float(right["metrics"]["pearson_r"])
                corr_gap = abs(corr_left - corr_right)
                if fallback is None:
                    fallback = {
                        "score": -np.inf,
                        "regime": regime,
                        "seed": seed,
                        "y_true": y_true,
                        "left": left,
                        "right": right,
                    }

                score = abs(float(left["metrics"]["astrolabe_full"]) - float(right["metrics"]["astrolabe_full"]))
                score += 0.40 * abs(float(left["metrics"]["proxy_utility_score"]) - float(right["metrics"]["proxy_utility_score"]))
                score += 0.15 * abs(float(left["metrics"]["legacy_point_score"]) - float(right["metrics"]["legacy_point_score"]))
                score -= 0.05 * corr_gap

                if min(corr_left, corr_right) >= 0.90 and corr_gap <= 0.02:
                    score += 0.50

                if best is None or score > best["score"]:
                    best = {
                        "score": score,
                        "case_id": f"fallback__{regime}__seed{seed}__{left['label']}__vs__{right['label']}",
                        "regime": regime,
                        "seed": seed,
                        "y_true": y_true,
                        "left": left,
                        "right": right,
                    }

    return best if best is not None else fallback


def _prepare_summary_tables():
    raw = _load_ws5_raw_tables()
    if raw is not None:
        return raw
    metrics, regimes, counter = parse_synthetic_summary()
    regimes = _clean_frame(regimes)
    counter = _clean_frame(counter)

    if regimes is not None:
        regimes = _as_numeric(
            regimes,
            [
                "corr_ast_proxy",
                "corr_legacy_proxy",
                "mean_abs_gap_ast_proxy",
                "mean_abs_gap_legacy_proxy",
            ],
        )
        regimes["gap_reduction"] = regimes["mean_abs_gap_legacy_proxy"] - regimes["mean_abs_gap_ast_proxy"]

    if counter is not None:
        counter = _as_numeric(counter, ["anchor_diff", "astrolabe_full_diff"])

    return metrics, regimes, counter, None, None


def _load_ws5_raw_tables():
    required = {
        "grid": WS5 / "synthetic_metrics_grid.csv",
        "regimes": WS5 / "synthetic_regime_summary.csv",
        "counter": WS5 / "synthetic_equal_anchor_pairs.csv",
        "selected_case": WS5 / "synthetic_fig3_selected_case.csv",
        "selected_series": WS5 / "synthetic_fig3_selected_series.csv",
    }
    if not all(path.exists() for path in required.values()):
        return None

    grid = pd.read_csv(required["grid"])
    regimes = _clean_frame(pd.read_csv(required["regimes"]))
    counter = _clean_frame(pd.read_csv(required["counter"]))
    selected_case = pd.read_csv(required["selected_case"])
    selected_series = pd.read_csv(required["selected_series"])
    metrics = {
        "corr_ast": float(np.corrcoef(grid["astrolabe_full"], grid["proxy_utility_score"])[0, 1]),
        "corr_legacy": float(np.corrcoef(grid["legacy_point_score"], grid["proxy_utility_score"])[0, 1]),
        "gap_ast": float(np.mean(np.abs(grid["astrolabe_full"] - grid["proxy_utility_score"]))),
        "gap_legacy": float(np.mean(np.abs(grid["legacy_point_score"] - grid["proxy_utility_score"]))),
    }
    return metrics, regimes, counter, selected_case, selected_series


def _overlay_from_raw_case(selected_case: pd.DataFrame, selected_series: pd.DataFrame) -> dict:
    row = selected_case.iloc[0]
    series = selected_series.sort_values("t")
    return {
        "case_id": str(row["case_id"]),
        "regime": str(row["regime"]),
        "seed": int(row["seed"]),
        "y_true": series["y_true"].to_numpy(dtype=float),
        "left": {
            "label": str(row["left_label"]),
            "distortion": str(row["left_distortion"]),
            "severity": float(row["left_severity"]),
            "y_pred": series["y_pred_left"].to_numpy(dtype=float),
            "metrics": {
                "pearson_r": float(row["left_pearson_r"]),
                "legacy_point_score": float(row["left_legacy_point_score"]),
                "proxy_utility_score": float(row["left_proxy_utility_score"]),
                "astrolabe_full": float(row["left_astrolabe_full"]),
            },
        },
        "right": {
            "label": str(row["right_label"]),
            "distortion": str(row["right_distortion"]),
            "severity": float(row["right_severity"]),
            "y_pred": series["y_pred_right"].to_numpy(dtype=float),
            "metrics": {
                "pearson_r": float(row["right_pearson_r"]),
                "legacy_point_score": float(row["right_legacy_point_score"]),
                "proxy_utility_score": float(row["right_proxy_utility_score"]),
                "astrolabe_full": float(row["right_astrolabe_full"]),
            },
        },
    }


def main():
    metrics, regimes, counter, selected_case, selected_series = _prepare_summary_tables()
    overlay = _overlay_from_raw_case(selected_case, selected_series) if selected_case is not None else _search_overlay_case()

    y_true = np.asarray(overlay["y_true"], dtype=float)
    left = overlay["left"]
    right = overlay["right"]
    x = np.arange(len(y_true))

    fig = plt.figure(figsize=(15.5, 11.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 0.88, 0.92], hspace=0.42, wspace=0.26)

    # Panel a: actual trajectory overlay
    ax = fig.add_subplot(gs[0, :])
    diff_idx = int(np.argmax(np.abs(left["y_pred"] - right["y_pred"])))
    band_left = max(0, diff_idx - 10)
    band_right = min(len(x) - 1, diff_idx + 10)
    ax.axvspan(band_left, band_right, color="#f2f2f2", alpha=0.85, zorder=0)
    ax.plot(x, y_true, color="#111111", lw=2.2, label="Target")
    ax.plot(x, left["y_pred"], color=MODEL_COLORS["ridge"], lw=1.8, alpha=0.95, label=f"A: {left['label']}")
    ax.plot(x, right["y_pred"], color=MODEL_COLORS["timesfm"], lw=1.8, alpha=0.95, label=f"B: {right['label']}")
    ax.fill_between(x, left["y_pred"], right["y_pred"], color="#d9d9d9", alpha=0.25, zorder=1)
    ax.scatter([diff_idx], [y_true[diff_idx]], s=28, color="#111111", zorder=5)
    ax.set_xlim(0, len(x) - 1)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Value")
    ax.set_title("Controlled synthetic counterexample: matched Pearson r, different structural scores")
    soften_axes(ax, grid_axis="y")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    label_panel(ax, "a")
    text = (
        f"Case: {overlay.get('case_id', 'fallback_search')}\n"
        f"Regime: {dataset_label(overlay['regime'])}  |  seed={overlay['seed']}\n"
        f"A: {_pretty_distortion(left['label'])}  "
        f"r={left['metrics']['pearson_r']:.2f}, AST={left['metrics']['astrolabe_full']:.2f}, "
        f"proxy={left['metrics']['proxy_utility_score']:.2f}\n"
        f"B: {_pretty_distortion(right['label'])}  "
        f"r={right['metrics']['pearson_r']:.2f}, AST={right['metrics']['astrolabe_full']:.2f}, "
        f"proxy={right['metrics']['proxy_utility_score']:.2f}"
    )
    ax.text(
        0.995,
        0.97,
        text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#bbbbbb", alpha=0.92),
    )
    ax.text(
        0.5,
        0.03,
        f"Highlighted window centers on the largest A/B divergence at t={diff_idx}.",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9,
        color="#555555",
    )

    # Panel b: metric contrast for the selected counterexample
    ax = fig.add_subplot(gs[1, 0])
    metrics_order = [
        ("Pearson r", "pearson_r"),
        ("Legacy point", "legacy_point_score"),
        ("Proxy utility", "proxy_utility_score"),
        ("ASTROLABE-Full", "astrolabe_full"),
    ]
    values_a = [float(left["metrics"][key]) for _, key in metrics_order]
    values_b = [float(right["metrics"][key]) for _, key in metrics_order]
    y = np.arange(len(metrics_order))
    h = 0.34
    ax.barh(y - h / 2, values_a, height=h, color=MODEL_COLORS["ridge"], label="A")
    ax.barh(y + h / 2, values_b, height=h, color=MODEL_COLORS["timesfm"], label="B")
    ax.set_yticks(y, [name for name, _ in metrics_order])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Score")
    ax.set_title("Metric contrast")
    soften_axes(ax, grid_axis="x")
    ax.legend(frameon=False, loc="lower right")
    for yi, va, vb in zip(y, values_a, values_b):
        if abs(va - vb) < 0.03:
            ax.text(max(0.02, va - 0.025), yi - h / 2, f"{va:.2f}", va="center", ha="right", fontsize=8)
            ax.text(min(1.03, vb + 0.025), yi + h / 2, f"{vb:.2f}", va="center", ha="left", fontsize=8)
        else:
            ax.text(min(1.02, va + 0.015), yi - h / 2, f"{va:.2f}", va="center", fontsize=8)
            ax.text(min(1.02, vb + 0.015), yi + h / 2, f"{vb:.2f}", va="center", fontsize=8)
    label_panel(ax, "b")
    ax.text(
        0.02,
        -0.28,
        "Pearson can remain high while ASTROLABE changes because it also weights trend, peaks, and volatility.",
        transform=ax.transAxes,
        fontsize=9,
        color="#555555",
    )

    # Panel c: released synthetic summary table, gap reduction view
    ax = fig.add_subplot(gs[1, 1])
    if regimes is not None and not regimes.empty:
        top = regimes.sort_values(["gap_reduction", "corr_ast_proxy"], ascending=[False, False]).head(6).copy()
        labels = [
            f"{dataset_label(r.regime)}\n{r.distortion}"
            for r in top.itertuples(index=False)
        ]
        y = np.arange(len(top))
        ax.barh(y + 0.18, top["mean_abs_gap_legacy_proxy"], height=0.32, color=VIEW_COLORS["legacy_pointwise"], label="Legacy gap")
        ax.barh(y - 0.18, top["mean_abs_gap_ast_proxy"], height=0.32, color=VIEW_COLORS["ASTROLABE-Full"], label="ASTROLABE gap")
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlabel("Mean absolute gap to proxy utility")
        ax.set_title("Raw synthetic grid summary")
        soften_axes(ax, grid_axis="x")
        ax.legend(frameon=False, loc="lower right")
        for yi, red in zip(y, top["gap_reduction"]):
            ax.text(
                1.01,
                yi,
                f"Δ {red:.3f}",
                transform=ax.get_yaxis_transform(),
                va="center",
                fontsize=8,
                color="#555555",
            )
        ax.text(
            0.0,
            -0.25,
            f"From raw synthetic CSV: corr(AST)={metrics.get('corr_ast', np.nan):.3f} vs corr(legacy)={metrics.get('corr_legacy', np.nan):.3f}; "
            f"|gap|={metrics.get('gap_ast', np.nan):.3f} vs {metrics.get('gap_legacy', np.nan):.3f}.",
            transform=ax.transAxes,
            fontsize=8.7,
            color="#555555",
        )
    else:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "Synthetic summary table not available.", ha="center", va="center")
    label_panel(ax, "c")

    # Panel d: equal-anchor counterexamples from released summary
    ax = fig.add_subplot(gs[2, :])
    if counter is not None and not counter.empty:
        top = counter.sort_values("astrolabe_full_diff", ascending=False).head(8).copy()
        labels = [
            f"{r.regime}\n{r.left_label} vs {r.right_label}"
            for r in top.itertuples(index=False)
        ]
        y = np.arange(len(top))
        ax.hlines(y, 0, top["astrolabe_full_diff"], color=VIEW_COLORS["ASTROLABE-Full"], lw=2.2)
        ax.scatter(top["astrolabe_full_diff"], y, s=28, color=VIEW_COLORS["ASTROLABE-Full"], zorder=3)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlabel("ASTROLABE-Full difference when anchor difference = 0")
        ax.set_title("Equal-anchor counterexamples from raw grid")
        soften_axes(ax, grid_axis="x")
        ax.text(
            0.02,
            -0.18,
            f"Top case: {top['astrolabe_full_diff'].iloc[0]:.3f}; all shown cases satisfy Pearson-r anchor diff <= 1e-6.",
            transform=ax.transAxes,
            fontsize=8.7,
            color="#555555",
        )
    else:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "Counterexample table not available.", ha="center", va="center")
    label_panel(ax, "d")

    fig.suptitle("Figure 3 | Controlled synthetic evidence makes the mechanism visible", fontsize=15, y=0.98)
    save_multi(fig, "fig3_synthetic_mechanism")


if __name__ == "__main__":
    main()
