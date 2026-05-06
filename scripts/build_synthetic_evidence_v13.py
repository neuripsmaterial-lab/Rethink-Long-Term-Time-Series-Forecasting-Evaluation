from __future__ import annotations

from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audit_loss_bench.synthetic import DISTORTIONS, apply_distortion, generate_regime
from astrolabe_plotting_bundle_v1.scripts.common import compute_metrics_for_pair

OUTDIR = ROOT / "artifacts" / "v13_upgrade" / "ws5"
REGIMES = [
    "smooth_seasonal",
    "trend_dominant",
    "intermittent",
    "regime_break",
    "bursty_event_heavy",
    "heteroskedastic",
]
SEVERITIES = [0.25, 0.50, 0.75, 1.00, 1.25]
SEEDS = list(range(8))


def label_distortion(distortion: str, severity: float) -> str:
    return f"{distortion}@{severity:.2f}"


def build_grid() -> tuple[pd.DataFrame, dict[tuple[str, int, str, float], dict[str, object]]]:
    rows: list[dict[str, object]] = []
    series_map: dict[tuple[str, int, str, float], dict[str, object]] = {}
    for regime in REGIMES:
        for seed in SEEDS:
            y_true = generate_regime(regime, seed=seed, length=256)
            for distortion in DISTORTIONS:
                for severity in SEVERITIES:
                    y_pred = apply_distortion(y_true, distortion, severity)
                    metrics = compute_metrics_for_pair(y_true, y_pred, y_true)
                    row = {
                        "regime": regime,
                        "seed": seed,
                        "distortion": distortion,
                        "severity": severity,
                        "label": label_distortion(distortion, severity),
                        **metrics,
                    }
                    rows.append(row)
                    series_map[(regime, seed, distortion, severity)] = {
                        "y_true": np.asarray(y_true, dtype=float),
                        "y_pred": np.asarray(y_pred, dtype=float),
                        "metrics": metrics,
                    }
    return pd.DataFrame(rows), series_map


def build_pair_candidates(grid: pd.DataFrame) -> pd.DataFrame:
    pair_rows: list[dict[str, object]] = []
    for (regime, seed), group in grid.groupby(["regime", "seed"], sort=True):
        rows = list(group.to_dict("records"))
        for left, right in combinations(rows, 2):
            left_label = str(left["label"])
            right_label = str(right["label"])
            pair_rows.append(
                {
                    "regime": regime,
                    "seed": seed,
                    "anchor_name": "pearson_r",
                    "left_distortion": left["distortion"],
                    "left_severity": left["severity"],
                    "left_label": left_label,
                    "left_pearson_r": float(left["pearson_r"]),
                    "left_legacy_point_score": float(left["legacy_point_score"]),
                    "left_proxy_utility_score": float(left["proxy_utility_score"]),
                    "left_astrolabe_full": float(left["astrolabe_full"]),
                    "right_distortion": right["distortion"],
                    "right_severity": right["severity"],
                    "right_label": right_label,
                    "right_pearson_r": float(right["pearson_r"]),
                    "right_legacy_point_score": float(right["legacy_point_score"]),
                    "right_proxy_utility_score": float(right["proxy_utility_score"]),
                    "right_astrolabe_full": float(right["astrolabe_full"]),
                    "anchor_diff": abs(float(left["pearson_r"]) - float(right["pearson_r"])),
                    "correlation_gap": abs(float(left["pearson_r"]) - float(right["pearson_r"])),
                    "legacy_point_score_diff": abs(float(left["legacy_point_score"]) - float(right["legacy_point_score"])),
                    "proxy_utility_score_diff": abs(float(left["proxy_utility_score"]) - float(right["proxy_utility_score"])),
                    "astrolabe_full_diff": abs(float(left["astrolabe_full"]) - float(right["astrolabe_full"])),
                }
            )
    return pd.DataFrame(pair_rows)


def make_case_id(row: pd.Series) -> str:
    left = str(row["left_label"]).replace("@", "_").replace(".", "p")
    right = str(row["right_label"]).replace("@", "_").replace(".", "p")
    return f"fig3_case__{row['regime']}__seed{int(row['seed'])}__{left}__vs__{right}"


def build_regime_summary(grid: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (regime, distortion), group in grid.groupby(["regime", "distortion"], sort=True):
        ast = group["astrolabe_full"].to_numpy(dtype=float)
        legacy = group["legacy_point_score"].to_numpy(dtype=float)
        proxy = group["proxy_utility_score"].to_numpy(dtype=float)
        corr_ast = float(np.corrcoef(ast, proxy)[0, 1]) if np.std(ast) > 1e-12 and np.std(proxy) > 1e-12 else np.nan
        corr_legacy = float(np.corrcoef(legacy, proxy)[0, 1]) if np.std(legacy) > 1e-12 and np.std(proxy) > 1e-12 else np.nan
        mean_abs_gap_ast = float(np.mean(np.abs(ast - proxy)))
        mean_abs_gap_legacy = float(np.mean(np.abs(legacy - proxy)))
        rows.append(
            {
                "regime": regime,
                "distortion": distortion,
                "n_cases": int(len(group)),
                "corr_ast_proxy": corr_ast,
                "corr_legacy_proxy": corr_legacy,
                "mean_abs_gap_ast_proxy": mean_abs_gap_ast,
                "mean_abs_gap_legacy_proxy": mean_abs_gap_legacy,
                "gap_reduction": mean_abs_gap_legacy - mean_abs_gap_ast,
            }
        )
    return pd.DataFrame(rows)


def build_selected_case_series(selected: pd.Series, series_map: dict[tuple[str, int, str, float], dict[str, object]]) -> pd.DataFrame:
    left_key = (selected["regime"], int(selected["seed"]), selected["left_distortion"], float(selected["left_severity"]))
    right_key = (selected["regime"], int(selected["seed"]), selected["right_distortion"], float(selected["right_severity"]))
    left = series_map[left_key]
    right = series_map[right_key]
    y_true = left["y_true"]
    if len(y_true) != len(right["y_true"]):
        raise ValueError("Synthetic left/right cases must share the same target length.")
    return pd.DataFrame(
        {
            "case_id": selected["case_id"],
            "t": np.arange(len(y_true)),
            "y_true": y_true,
            "y_pred_left": left["y_pred"],
            "y_pred_right": right["y_pred"],
        }
    )


def build_protocol_markdown(grid: pd.DataFrame, qualified: pd.DataFrame, selected: pd.Series) -> str:
    return "\n".join(
        [
            "# WS5 Synthetic Evidence Locking",
            "",
            "- Search space: `6 regimes × 6 distortions × 5 severities × 8 seeds = 1440 synthetic forecasts`",
            "- Pair space per regime-seed cell: `30 choose 2 = 435`",
            f"- Total pair candidates evaluated: `{len(grid.groupby(['regime', 'seed']).size()) * 435}`",
            "- Anchor fixed for Fig. 3 case selection: `pearson_r`",
            "- Primary filter: `anchor_diff <= 1e-6` and `correlation_gap <= 0.02`",
            "- Since the anchor is `pearson_r`, `correlation_gap` is numerically identical to `anchor_diff`; the explicit `<= 0.02` rule is retained as a reporting guardrail.",
            f"- Qualified equal-anchor pairs: `{len(qualified)}`",
            f"- Selected case ID: `{selected['case_id']}`",
            f"- Selected regime/seed: `{selected['regime']} / {int(selected['seed'])}`",
            f"- Selected pair: `{selected['left_label']}` vs `{selected['right_label']}`",
            f"- Selected metrics: `anchor_diff={selected['anchor_diff']:.6f}`, `astrolabe_full_diff={selected['astrolabe_full_diff']:.6f}`, `proxy_utility_score_diff={selected['proxy_utility_score_diff']:.6f}`",
            "",
            "This package is intended to make Figure 3 reproducible from raw CSV outputs rather than from prose summaries.",
            "",
        ]
    )


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    grid, series_map = build_grid()
    pairs = build_pair_candidates(grid)
    qualified = pairs[(pairs["anchor_diff"] <= 1e-6) & (pairs["correlation_gap"] <= 0.02)].copy()
    if qualified.empty:
        raise RuntimeError("No equal-anchor synthetic pairs satisfied the WS5 selection rule.")

    qualified = qualified.sort_values(
        ["astrolabe_full_diff", "proxy_utility_score_diff", "regime", "seed", "left_label", "right_label"],
        ascending=[False, False, True, True, True, True],
    ).reset_index(drop=True)
    qualified["case_id"] = qualified.apply(make_case_id, axis=1)
    selected = qualified.iloc[0].copy()

    regime_summary = build_regime_summary(grid)
    selected_series = build_selected_case_series(selected, series_map)

    grid.to_csv(OUTDIR / "synthetic_metrics_grid.csv", index=False)
    pairs.to_csv(OUTDIR / "synthetic_pair_candidates.csv", index=False)
    qualified.to_csv(OUTDIR / "synthetic_equal_anchor_pairs.csv", index=False)
    regime_summary.to_csv(OUTDIR / "synthetic_regime_summary.csv", index=False)
    pd.DataFrame([selected]).to_csv(OUTDIR / "synthetic_fig3_selected_case.csv", index=False)
    selected_series.to_csv(OUTDIR / "synthetic_fig3_selected_series.csv", index=False)
    (OUTDIR / "synthetic_protocol.md").write_text(
        build_protocol_markdown(grid, qualified, selected),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
