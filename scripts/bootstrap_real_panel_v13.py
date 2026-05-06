from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audit_loss_bench.metrics import peak_f1, pearson_r, rmse, trend_direction_acc, volatility_similarity

REAL_CLEAN = ROOT / "astrolabe_plotting_bundle_v1" / "data" / "02_real_audit_clean.csv"
OUTDIR = ROOT / "artifacts" / "v13_upgrade" / "ws3"
N_BOOT = 1000
SEED = 20260410

VIEWS = {
    "MAE": ("mae", False),
    "legacy_pointwise": ("legacy_point_score", True),
    "ASTROLABE-Min": ("astrolabe_min", True),
    "ASTROLABE-Full": ("astrolabe_full", True),
    "proxy_utility_construct": ("proxy_utility_construct", True),
}
AGREEMENT_VIEWS = ["MAE", "legacy_pointwise", "ASTROLABE-Min", "ASTROLABE-Full"]
AGREEMENT_METRICS = [
    "winner_matches_proxy_construct",
    "mean_abs_rank_diff_to_proxy_construct",
    "rank_corr_with_proxy_construct",
]


def load_clean_real() -> pd.DataFrame:
    real = pd.read_csv(REAL_CLEAN)
    if "proxy_utility_construct" not in real.columns and "proxy_utility_score" in real.columns:
        real = real.rename(columns={"proxy_utility_score": "proxy_utility_construct"})
    real["predictions_path"] = real["_source_path"].apply(lambda p: str(ROOT / str(p).replace("metrics_agg.csv", "predictions.csv")))
    real["mase_denom"] = real.apply(
        lambda row: 1.0 if (not np.isfinite(row["mase"])) or abs(float(row["mase"])) <= 1e-12 else float(row["mae"]) / float(row["mase"]),
        axis=1,
    )
    return real


def load_prediction_matrices(real: pd.DataFrame) -> dict[tuple[str, str, str], dict[str, object]]:
    out = {}
    for row in real.to_dict("records"):
        pred = pd.read_csv(row["predictions_path"])
        y_true = (
            pred.pivot(index="sample_id", columns="horizon_idx", values="y_true")
            .sort_index(axis=0)
            .sort_index(axis=1)
            .to_numpy(dtype=float)
        )
        y_pred = (
            pred.pivot(index="sample_id", columns="horizon_idx", values="y_pred")
            .sort_index(axis=0)
            .sort_index(axis=1)
            .to_numpy(dtype=float)
        )
        out[(row["dataset"], row["scaling"], row["model"])] = {
            "dataset": row["dataset"],
            "scaling": row["scaling"],
            "model": row["model"],
            "horizon": int(row["horizon"]),
            "mase_denom": float(row["mase_denom"]),
            "y_true": y_true,
            "y_pred": y_pred,
        }
    return out


def compute_boot_metrics(y_true: np.ndarray, y_pred: np.ndarray, mase_denom: float) -> dict[str, float]:
    metric_mae = float(np.mean(np.abs(y_true - y_pred)))
    metric_rmse = float(rmse(y_true, y_pred))
    denom = mase_denom if np.isfinite(mase_denom) and mase_denom > 1e-12 else 1.0
    metric_mase = float(metric_mae / denom)
    metric_corr = float(pearson_r(y_true, y_pred))
    metric_trend = float(trend_direction_acc(y_true, y_pred))
    metric_peak = float(peak_f1(y_true, y_pred))
    metric_vol = float(volatility_similarity(y_true, y_pred))
    e_mae = 1.0 / (1.0 + metric_mae)
    e_rmse = 1.0 / (1.0 + metric_rmse)
    e_mase = 1.0 / (1.0 + metric_mase)
    c_r = max(0.0, min(1.0, 0.5 * (metric_corr + 1.0)))
    return {
        "mae": metric_mae,
        "rmse": metric_rmse,
        "mase": metric_mase,
        "pearson_r": metric_corr,
        "trend_direction_acc": metric_trend,
        "peak_f1": metric_peak,
        "volatility_similarity": metric_vol,
        "legacy_point_score": float(np.mean([e_mae, e_rmse, e_mase])),
        "proxy_utility_construct": float(np.mean([metric_trend, metric_peak, metric_vol])),
        "astrolabe_min": float(np.mean([e_mae, e_rmse, c_r, metric_trend])),
        "astrolabe_full": float(np.mean([e_mae, e_rmse, e_mase, c_r, metric_trend, metric_peak, metric_vol])),
    }


def safe_rank_corr(left: pd.Series, right: pd.Series) -> float:
    l = left.to_numpy(dtype=float)
    r = right.to_numpy(dtype=float)
    if np.std(l) <= 1e-12 and np.std(r) <= 1e-12:
        return 1.0
    if np.std(l) <= 1e-12 or np.std(r) <= 1e-12:
        return 0.0
    return float(np.corrcoef(l, r)[0, 1])


def summarize_agreement_by_view(agreement_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for view, group in agreement_df.groupby("view", sort=True):
        row = {"view": view}
        for metric in AGREEMENT_METRICS:
            row[metric] = float(group[metric].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def compute_view_summary(rep_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    winner_rows = []
    agreement_rows = []
    pair_rows = []
    for (dataset, scaling), group in rep_df.groupby(["dataset", "scaling"], sort=True):
        row = {"dataset": dataset, "scaling": scaling}
        ranks = {}
        for view_name, (column, higher) in VIEWS.items():
            idx = group[column].idxmax() if higher else group[column].idxmin()
            row[view_name] = group.loc[idx, "model"]
            ranks[view_name] = group[column].rank(ascending=not higher, method="average")
        winner_rows.append(row)
        util_ranks = ranks["proxy_utility_construct"]
        for view_name in AGREEMENT_VIEWS:
            agreement_rows.append(
                {
                    "dataset": dataset,
                    "scaling": scaling,
                    "view": view_name,
                    "winner_matches_proxy_construct": int(row[view_name] == row["proxy_utility_construct"]),
                    "mean_abs_rank_diff_to_proxy_construct": float(np.mean(np.abs(ranks[view_name] - util_ranks))),
                    "rank_corr_with_proxy_construct": safe_rank_corr(ranks[view_name], util_ranks),
                }
            )
        pair_rows.append(
            {
                "dataset": dataset,
                "scaling": scaling,
                "ast_vs_mae_winner_disagreement": int(row["ASTROLABE-Full"] != row["MAE"]),
            }
        )
    winners_df = pd.DataFrame(winner_rows)
    agreement_df = pd.DataFrame(agreement_rows)
    pair_df = pd.DataFrame(pair_rows)
    agreement_summary = summarize_agreement_by_view(agreement_df)
    pair_summary = pd.DataFrame(
        [
            {
                "ast_vs_mae_winner_disagreement_count": int(pair_df["ast_vs_mae_winner_disagreement"].sum()),
                "ast_vs_mae_winner_disagreement_share": float(pair_df["ast_vs_mae_winner_disagreement"].mean()),
            }
        ]
    )
    return winners_df, agreement_df, pair_df, agreement_summary, pair_summary


def summarize_winner_stability(winners_long: pd.DataFrame) -> pd.DataFrame:
    counts = (
        winners_long.groupby(["dataset", "scaling", "view", "winner_model"], sort=True)
        .size()
        .reset_index(name="count")
    )
    totals = winners_long.groupby(["dataset", "scaling", "view"], sort=True).size().reset_index(name="total")
    merged = counts.merge(totals, on=["dataset", "scaling", "view"], how="left")
    merged["winner_probability"] = merged["count"] / merged["total"]
    return merged.sort_values(["dataset", "scaling", "view", "winner_probability", "winner_model"], ascending=[True, True, True, False, True])


def summarize_rank_agreement(agreement_by_replicate: pd.DataFrame, point_agreement: pd.DataFrame) -> pd.DataFrame:
    rows = []
    point_lookup = point_agreement.set_index("view")
    for view, group in agreement_by_replicate.groupby("view", sort=True):
        for metric in AGREEMENT_METRICS:
            vals = group[metric].to_numpy(dtype=float)
            rows.append(
                {
                    "view": view,
                    "metric": metric,
                    "point_estimate_real_panel": float(point_lookup.loc[view, metric]),
                    "bootstrap_mean": float(vals.mean()),
                    "ci_lower_2p5": float(np.quantile(vals, 0.025)),
                    "ci_upper_97p5": float(np.quantile(vals, 0.975)),
                    "replicates_ge_0p75_share": float(np.mean(vals >= 0.75)) if metric == "winner_matches_proxy_construct" else np.nan,
                }
            )
    return pd.DataFrame(rows)


def summarize_ast_vs_mae_flip(pair_by_replicate: pd.DataFrame, point_pair_summary: pd.DataFrame) -> pd.DataFrame:
    vals = pair_by_replicate["ast_vs_mae_winner_disagreement_count"].to_numpy(dtype=float)
    shares = pair_by_replicate["ast_vs_mae_winner_disagreement_share"].to_numpy(dtype=float)
    point_count = int(point_pair_summary.iloc[0]["ast_vs_mae_winner_disagreement_count"])
    return pd.DataFrame(
        [
            {
                "point_estimate_real_panel": point_count,
                "bootstrap_mean": float(vals.mean()),
                "ci_lower_2p5": float(np.quantile(vals, 0.025)),
                "ci_upper_97p5": float(np.quantile(vals, 0.975)),
                "replicates_ge_point_estimate_share": float(np.mean(vals >= point_count)),
                "replicates_ge_75pct_cells_share": float(np.mean(shares >= 0.75)),
            }
        ]
    )


def build_summary_markdown(
    winner_stability: pd.DataFrame,
    rank_agreement: pd.DataFrame,
    pair_summary: pd.DataFrame,
    agreement_by_replicate: pd.DataFrame,
) -> str:
    point_flip = int(pair_summary.iloc[0]["point_estimate_real_panel"])
    ast_mae_mean = float(pair_summary.iloc[0]["bootstrap_mean"])
    ast_mae_q025 = float(pair_summary.iloc[0]["ci_lower_2p5"])
    ast_mae_q975 = float(pair_summary.iloc[0]["ci_upper_97p5"])
    ge_point = float(pair_summary.iloc[0]["replicates_ge_point_estimate_share"])
    ge_75pct = float(pair_summary.iloc[0]["replicates_ge_75pct_cells_share"])
    agreement_lookup = {view: group for view, group in agreement_by_replicate.groupby("view", sort=True)}
    ast_vals = agreement_lookup["ASTROLABE-Full"].sort_values("replicate").reset_index(drop=True)
    mae_vals = agreement_lookup["MAE"].sort_values("replicate").reset_index(drop=True)
    legacy_vals = agreement_lookup["legacy_pointwise"].sort_values("replicate").reset_index(drop=True)
    lines = [
        "# WS3 Bootstrap Summary",
        "",
        f"- Bootstrap replicates: `{N_BOOT}`",
        f"- Random seed: `{SEED}`",
        f"- Point-estimate AST-vs-MAE winner disagreements: `{point_flip}/12`",
        f"- Bootstrap AST-vs-MAE disagreement count: mean `{ast_mae_mean:.2f}/12`, 95% CI `[{ast_mae_q025:.0f}, {ast_mae_q975:.0f}]`",
        f"- Share of replicates with disagreement count at least the point estimate: `{ge_point:.3f}`",
        f"- Share of replicates with AST-vs-MAE disagreement in at least 75% of cells: `{ge_75pct:.3f}`",
        f"- ASTROLABE-Full beats MAE on winner-match rate in `{np.mean(ast_vals['winner_matches_proxy_construct'] > mae_vals['winner_matches_proxy_construct']):.3f}` of replicates",
        f"- ASTROLABE-Full beats legacy on winner-match rate in `{np.mean(ast_vals['winner_matches_proxy_construct'] > legacy_vals['winner_matches_proxy_construct']):.3f}` of replicates",
        f"- ASTROLABE-Full has smaller mean rank gap than MAE in `{np.mean(ast_vals['mean_abs_rank_diff_to_proxy_construct'] < mae_vals['mean_abs_rank_diff_to_proxy_construct']):.3f}` of replicates",
        f"- ASTROLABE-Full has smaller mean rank gap than legacy in `{np.mean(ast_vals['mean_abs_rank_diff_to_proxy_construct'] < legacy_vals['mean_abs_rank_diff_to_proxy_construct']):.3f}` of replicates",
        "",
        "## Winner stability highlights",
        "",
    ]
    top = winner_stability.sort_values("winner_probability", ascending=False).groupby(["dataset", "scaling", "view"], sort=True).head(1)
    for row in top.itertuples(index=False):
        if row.view in {"MAE", "ASTROLABE-Full", "proxy_utility_construct"}:
            lines.append(
                f"- `{row.dataset} / {row.scaling} / {row.view}` modal winner: `{row.winner_model}` with probability `{row.winner_probability:.3f}`"
            )
    lines.extend(["", "## Rank-agreement CI highlights", ""])
    for row in rank_agreement.itertuples(index=False):
        lines.append(
            f"- `{row.view} / {row.metric}`: point estimate `{row.point_estimate_real_panel:.3f}`, bootstrap mean `{row.bootstrap_mean:.3f}`, 95% CI `[{row.ci_lower_2p5:.3f}, {row.ci_upper_97p5:.3f}]`"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    real = load_clean_real()
    pred_map = load_prediction_matrices(real)
    rng = np.random.default_rng(SEED)

    metrics_rows = []
    winners_long_rows = []
    agreement_rows: list[dict[str, object]] = []
    agreement_by_replicate_rows: list[dict[str, object]] = []
    pair_cell_rows: list[dict[str, object]] = []
    pair_by_replicate_rows: list[dict[str, object]] = []

    for replicate in range(N_BOOT):
        replicate_rows = []
        for key, info in pred_map.items():
            y_true = info["y_true"]
            y_pred = info["y_pred"]
            sample_ids = np.arange(y_true.shape[0])
            boot_ids = rng.choice(sample_ids, size=len(sample_ids), replace=True)
            boot_true = y_true[boot_ids]
            boot_pred = y_pred[boot_ids]
            metrics = compute_boot_metrics(boot_true, boot_pred, float(info["mase_denom"]))
            row = {
                "replicate": replicate,
                "dataset": info["dataset"],
                "scaling": info["scaling"],
                "model": info["model"],
                "horizon": int(info["horizon"]),
                **metrics,
            }
            replicate_rows.append(row)
            metrics_rows.append(row)

        rep_df = pd.DataFrame(replicate_rows)
        winners_df, agreement_block, pair_block, agreement_summary_block, pair_summary_block = compute_view_summary(rep_df)
        for row in winners_df.to_dict("records"):
            for view in VIEWS:
                winners_long_rows.append(
                    {
                        "replicate": replicate,
                        "dataset": row["dataset"],
                        "scaling": row["scaling"],
                        "view": view,
                        "winner_model": row[view],
                    }
                )
        for row in agreement_block.to_dict("records"):
            row["replicate"] = replicate
            agreement_rows.append(row)
        for row in agreement_summary_block.to_dict("records"):
            row["replicate"] = replicate
            agreement_by_replicate_rows.append(row)
        for row in pair_block.to_dict("records"):
            row["replicate"] = replicate
            pair_cell_rows.append(row)
        for row in pair_summary_block.to_dict("records"):
            row["replicate"] = replicate
            pair_by_replicate_rows.append(row)

    metrics_long = pd.DataFrame(metrics_rows)
    winners_long = pd.DataFrame(winners_long_rows)
    agreement_df = pd.DataFrame(agreement_rows)
    agreement_by_replicate = pd.DataFrame(agreement_by_replicate_rows)
    pair_cell_df = pd.DataFrame(pair_cell_rows)
    pair_by_replicate = pd.DataFrame(pair_by_replicate_rows)

    winner_stability = summarize_winner_stability(winners_long)
    _, point_agreement_df, _, point_agreement_summary, point_pair_summary = compute_view_summary(real)
    rank_agreement = summarize_rank_agreement(agreement_by_replicate, point_agreement_summary)
    pair_summary = summarize_ast_vs_mae_flip(pair_by_replicate, point_pair_summary)

    metrics_long.to_csv(OUTDIR / "bootstrap_metrics_long.csv", index=False)
    winner_stability.to_csv(OUTDIR / "bootstrap_winner_stability.csv", index=False)
    rank_agreement.to_csv(OUTDIR / "bootstrap_rank_agreement.csv", index=False)
    agreement_df.to_csv(OUTDIR / "bootstrap_agreement_cellwise.csv", index=False)
    agreement_by_replicate.to_csv(OUTDIR / "bootstrap_agreement_by_replicate.csv", index=False)
    pair_cell_df.to_csv(OUTDIR / "bootstrap_ast_vs_mae_winner_flip_cellwise.csv", index=False)
    pair_summary.to_csv(OUTDIR / "bootstrap_ast_vs_mae_winner_flip.csv", index=False)
    (OUTDIR / "bootstrap_summary.md").write_text(
        build_summary_markdown(winner_stability, rank_agreement, pair_summary, agreement_by_replicate),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
