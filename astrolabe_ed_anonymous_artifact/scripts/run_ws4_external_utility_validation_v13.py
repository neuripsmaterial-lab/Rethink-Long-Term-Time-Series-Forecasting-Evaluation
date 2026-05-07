from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


CLEAN_REAL = ROOT / "astrolabe_plotting_bundle_v1" / "data" / "02_real_audit_clean.csv"
REAL_ROOT = ROOT / "artifacts" / "real_audit_core"
MODERN_ROOT = ROOT / "artifacts" / "modern_sanity_slice"
OUTDIR = ROOT / "artifacts" / "v13_upgrade" / "ws4"
MODERN_EXCLUDE = {"weather_probe", "weather_probe2"}
TIE_TOL = 1e-12
REFERENCE_VIEWS = {
    "MAE": ("mae", False),
    "legacy_point_score": ("legacy_point_score", True),
    "ASTROLABE-Full": ("astrolabe_full", True),
}
NATIVE_TASKS = ("alert", "turning_point")
ALL_TASKS = ("alert", "turning_point", "combined")


def quantile_linear(values: np.ndarray, q: float) -> float:
    arr = np.asarray(values, dtype=float)
    try:
        return float(np.quantile(arr, q, method="linear"))
    except TypeError:
        return float(np.quantile(arr, q, interpolation="linear"))


def safe_rank_corr(left: pd.Series, right: pd.Series) -> float:
    l = left.to_numpy(dtype=float)
    r = right.to_numpy(dtype=float)
    if np.std(l) <= 1e-12 and np.std(r) <= 1e-12:
        return 1.0
    if np.std(l) <= 1e-12 or np.std(r) <= 1e-12:
        return 0.0
    return float(np.corrcoef(l, r)[0, 1])


def make_segments(values: np.ndarray) -> list[dict[str, float]]:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError("Turning-point utilities expect 1D window arrays.")
    if len(arr) == 0:
        return []
    segments: list[dict[str, float]] = []
    start = 0
    for idx in range(1, len(arr) + 1):
        if idx < len(arr) and abs(float(arr[idx]) - float(arr[idx - 1])) <= 1e-12:
            continue
        end = idx - 1
        segments.append(
            {
                "start": start,
                "end": end,
                "value": float(arr[start]),
            }
        )
        start = idx
    return segments


def extract_turn_candidates(values: np.ndarray) -> list[dict[str, float]]:
    segments = make_segments(values)
    if len(segments) < 3:
        return []
    candidates: list[dict[str, float]] = []
    for idx in range(1, len(segments) - 1):
        prev_seg = segments[idx - 1]
        cur_seg = segments[idx]
        next_seg = segments[idx + 1]
        cur_value = float(cur_seg["value"])
        prev_value = float(prev_seg["value"])
        next_value = float(next_seg["value"])
        point_type: str | None = None
        if cur_value > prev_value and cur_value > next_value:
            point_type = "peak"
        elif cur_value < prev_value and cur_value < next_value:
            point_type = "trough"
        if point_type is None:
            continue
        midpoint = int((int(cur_seg["start"]) + int(cur_seg["end"])) // 2)
        prominence = min(abs(cur_value - prev_value), abs(cur_value - next_value))
        candidates.append(
            {
                "idx": midpoint,
                "type": point_type,
                "prominence": float(prominence),
            }
        )
    return candidates


def select_major_turns(candidates: list[dict[str, float]], horizon: int) -> list[dict[str, float]]:
    target_count = max(1, int(round(horizon / 12)))
    ordered = sorted(
        candidates,
        key=lambda row: (-float(row["prominence"]), int(row["idx"]), str(row["type"])),
    )
    selected: list[dict[str, float]] = []
    for row in ordered:
        idx = int(row["idx"])
        if any(abs(idx - int(existing["idx"])) <= 1 for existing in selected):
            continue
        selected.append(row)
        if len(selected) >= target_count:
            break
    return sorted(selected, key=lambda row: (int(row["idx"]), str(row["type"])))


def match_turns(
    true_turns: list[dict[str, float]],
    pred_turns: list[dict[str, float]],
    tolerance: int = 1,
) -> tuple[int, list[tuple[int, int]]]:
    pairs: list[tuple[int, int, int]] = []
    for t_idx, true_row in enumerate(true_turns):
        for p_idx, pred_row in enumerate(pred_turns):
            if str(true_row["type"]) != str(pred_row["type"]):
                continue
            distance = abs(int(true_row["idx"]) - int(pred_row["idx"]))
            if distance <= tolerance:
                pairs.append((distance, t_idx, p_idx))
    pairs.sort(key=lambda row: (row[0], row[1], row[2]))
    matched_true: set[int] = set()
    matched_pred: set[int] = set()
    accepted: list[tuple[int, int]] = []
    for _, t_idx, p_idx in pairs:
        if t_idx in matched_true or p_idx in matched_pred:
            continue
        matched_true.add(t_idx)
        matched_pred.add(p_idx)
        accepted.append((t_idx, p_idx))
    return len(accepted), accepted


def compute_alert_window_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tau = quantile_linear(y_true, 0.90)
    alert_true = np.asarray(y_true, dtype=float) >= tau
    alert_pred = np.asarray(y_pred, dtype=float) >= tau
    tp = int(np.logical_and(alert_true, alert_pred).sum())
    fp = int(np.logical_and(~alert_true, alert_pred).sum())
    tn = int(np.logical_and(~alert_true, ~alert_pred).sum())
    fn = int(np.logical_and(alert_true, ~alert_pred).sum())
    alert_f1 = 0.0 if tp == 0 else float(2 * tp / (2 * tp + fp + fn))
    if tp + fn > 0:
        tpr = float(tp / (tp + fn))
    else:
        tpr = 1.0 if fp == 0 else 0.0
    if tn + fp > 0:
        tnr = float(tn / (tn + fp))
    else:
        tnr = 1.0 if fn == 0 else 0.0
    return {
        "tau": float(tau),
        "alert_f1": alert_f1,
        "alert_balanced_accuracy": float(0.5 * (tpr + tnr)),
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
    }


def compute_turn_window_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    horizon = int(len(y_true))
    true_turns = select_major_turns(extract_turn_candidates(y_true), horizon)
    pred_turns = select_major_turns(extract_turn_candidates(y_pred), horizon)
    matched_count, _ = match_turns(true_turns, pred_turns, tolerance=1)
    n_true = len(true_turns)
    n_pred = len(pred_turns)
    if n_true > 0:
        hit_rate = float(matched_count / n_true)
    else:
        hit_rate = 1.0 if n_pred == 0 else 0.0
    if n_pred > 0:
        precision = float(matched_count / n_pred)
    else:
        precision = 1.0 if n_true == 0 else 0.0
    return {
        "turn_k": float(max(1, int(round(horizon / 12)))),
        "turn_tolerance": 1.0,
        "turn_hit_rate": hit_rate,
        "turn_precision": precision,
        "true_turns_selected": float(n_true),
        "pred_turns_selected": float(n_pred),
        "matched_turns": float(matched_count),
    }


def tolerant_average_ranks(df: pd.DataFrame, score_col: str, higher_is_better: bool) -> pd.Series:
    ordered = df[["model", score_col]].copy()
    ordered["__idx__"] = df.index
    ordered = ordered.sort_values(
        [score_col, "model"],
        ascending=[not higher_is_better, True],
        kind="mergesort",
    ).reset_index(drop=True)
    ranks: dict[int, float] = {}
    start_rank = 1
    pos = 0
    while pos < len(ordered):
        end = pos + 1
        base = float(ordered.loc[pos, score_col])
        while end < len(ordered) and abs(float(ordered.loc[end, score_col]) - base) <= TIE_TOL:
            end += 1
        avg_rank = float((start_rank + (start_rank + (end - pos) - 1)) / 2.0)
        for offset in range(pos, end):
            ranks[int(ordered.loc[offset, "__idx__"])] = avg_rank
        start_rank += end - pos
        pos = end
    return pd.Series(ranks).reindex(df.index)


def choose_winner(df: pd.DataFrame, score_col: str, higher_is_better: bool) -> str:
    values = df[score_col].to_numpy(dtype=float)
    best = float(np.max(values) if higher_is_better else np.min(values))
    mask = np.abs(values - best) <= TIE_TOL
    return sorted(df.loc[mask, "model"].astype(str).tolist())[0]


def load_clean_real(clean_path: Path) -> pd.DataFrame:
    real = pd.read_csv(clean_path)
    if "proxy_utility_construct" not in real.columns and "proxy_utility_score" in real.columns:
        real = real.rename(columns={"proxy_utility_score": "proxy_utility_construct"})
    real["predictions_path"] = real["_source_path"].apply(
        lambda p: str(ROOT / str(p).replace("metrics_agg.csv", "predictions.csv"))
    )
    return real


def load_prediction_matrix(path: Path) -> tuple[np.ndarray, np.ndarray]:
    pred = pd.read_csv(path)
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
    return y_true, y_pred


def evaluate_prediction_file(
    *,
    panel: str,
    dataset: str,
    scaling: str,
    model: str,
    predictions_path: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    y_true, y_pred = load_prediction_matrix(predictions_path)
    alert_rows = [compute_alert_window_metrics(y_true[i], y_pred[i]) for i in range(len(y_true))]
    turn_rows = [compute_turn_window_metrics(y_true[i], y_pred[i]) for i in range(len(y_true))]
    alert_df = pd.DataFrame(alert_rows)
    turn_df = pd.DataFrame(turn_rows)
    alert_record = {
        "panel": panel,
        "dataset": dataset,
        "scaling": scaling,
        "model": model,
        "horizon": int(y_true.shape[1]),
        "n_samples": int(y_true.shape[0]),
        "alert_threshold_quantile": 0.90,
        "alert_f1_macro": float(alert_df["alert_f1"].mean()),
        "alert_balanced_accuracy_macro": float(alert_df["alert_balanced_accuracy"].mean()),
        "alert_score": float(np.mean([alert_df["alert_f1"].mean(), alert_df["alert_balanced_accuracy"].mean()])),
        "alert_tp_total": int(alert_df["tp"].sum()),
        "alert_fp_total": int(alert_df["fp"].sum()),
        "alert_tn_total": int(alert_df["tn"].sum()),
        "alert_fn_total": int(alert_df["fn"].sum()),
        "source_predictions_path": str(predictions_path),
    }
    turn_record = {
        "panel": panel,
        "dataset": dataset,
        "scaling": scaling,
        "model": model,
        "horizon": int(y_true.shape[1]),
        "n_samples": int(y_true.shape[0]),
        "turn_k": int(turn_df["turn_k"].iloc[0]),
        "turn_tolerance": int(turn_df["turn_tolerance"].iloc[0]),
        "turn_hit_rate_macro": float(turn_df["turn_hit_rate"].mean()),
        "turn_precision_macro": float(turn_df["turn_precision"].mean()),
        "turning_point_score": float(np.mean([turn_df["turn_hit_rate"].mean(), turn_df["turn_precision"].mean()])),
        "true_turns_selected_total": int(turn_df["true_turns_selected"].sum()),
        "pred_turns_selected_total": int(turn_df["pred_turns_selected"].sum()),
        "matched_turns_total": int(turn_df["matched_turns"].sum()),
        "source_predictions_path": str(predictions_path),
    }
    return alert_record, turn_record


def collect_modern_rows(modern_root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for pred_path in sorted(modern_root.glob("*/*/predictions.csv")):
        parts = pred_path.relative_to(modern_root).parts
        if len(parts) != 3:
            continue
        model, dataset, filename = parts
        if filename != "predictions.csv":
            continue
        if dataset in MODERN_EXCLUDE:
            continue
        rows.append(
            {
                "panel": "modern_sanity_slice",
                "dataset": dataset,
                "scaling": "not_applicable",
                "model": model,
                "predictions_path": str(pred_path),
            }
        )
    return rows


def ensure_real_targets_consistent(real: pd.DataFrame) -> None:
    for (dataset, scaling), group in real.groupby(["dataset", "scaling"], sort=True):
        reference: np.ndarray | None = None
        for path in group["predictions_path"].astype(str):
            y_true, _ = load_prediction_matrix(Path(path))
            if reference is None:
                reference = y_true
                continue
            if reference.shape != y_true.shape or not np.allclose(reference, y_true, atol=1e-12, rtol=0.0):
                raise ValueError(f"Inconsistent y_true across models for {dataset} / {scaling}")


def build_rank_alignment(
    real: pd.DataFrame,
    alert_df: pd.DataFrame,
    turn_df: pd.DataFrame,
) -> pd.DataFrame:
    external = alert_df.merge(
        turn_df[
            [
                "panel",
                "dataset",
                "scaling",
                "model",
                "horizon",
                "turning_point_score",
            ]
        ],
        on=["panel", "dataset", "scaling", "model", "horizon"],
        how="inner",
    )
    external = external[external["panel"] == "real_audit_core"].copy()
    external["external_combined_score"] = np.mean(
        external[["alert_score", "turning_point_score"]].to_numpy(dtype=float),
        axis=1,
    )
    merged = real.merge(
        external[
            [
                "dataset",
                "scaling",
                "model",
                "horizon",
                "alert_score",
                "turning_point_score",
                "external_combined_score",
            ]
        ],
        on=["dataset", "scaling", "model", "horizon"],
        how="inner",
        validate="one_to_one",
    )
    rows: list[dict[str, object]] = []
    for (dataset, scaling), group in merged.groupby(["dataset", "scaling"], sort=True):
        task_columns = {
            "alert": "alert_score",
            "turning_point": "turning_point_score",
            "combined": "external_combined_score",
        }
        for task_name, external_col in task_columns.items():
            external_ranks = tolerant_average_ranks(group, external_col, higher_is_better=True)
            external_winner = choose_winner(group, external_col, higher_is_better=True)
            for reference_view, (reference_col, higher_is_better) in REFERENCE_VIEWS.items():
                reference_ranks = tolerant_average_ranks(group, reference_col, higher_is_better=higher_is_better)
                reference_winner = choose_winner(group, reference_col, higher_is_better=higher_is_better)
                rows.append(
                    {
                        "row_type": "cell",
                        "panel": "real_audit_core",
                        "dataset": dataset,
                        "scaling": scaling,
                        "external_task": task_name,
                        "reference_view": reference_view,
                        "n_models": int(len(group)),
                        "external_winner_model": external_winner,
                        "reference_winner_model": reference_winner,
                        "winner_match": int(external_winner == reference_winner),
                        "mean_abs_rank_diff": float(np.mean(np.abs(external_ranks - reference_ranks))),
                        "rank_corr": safe_rank_corr(external_ranks, reference_ranks),
                    }
                )
    cell_df = pd.DataFrame(rows)
    summary_rows: list[dict[str, object]] = []
    for (task_name, reference_view), group in cell_df.groupby(["external_task", "reference_view"], sort=True):
        summary_rows.append(
            {
                "row_type": "panel_summary",
                "panel": "real_audit_core",
                "dataset": "__all__",
                "scaling": "__all__",
                "external_task": task_name,
                "reference_view": reference_view,
                "n_models": np.nan,
                "external_winner_model": "",
                "reference_winner_model": "",
                "winner_match": np.nan,
                "mean_abs_rank_diff": np.nan,
                "rank_corr": np.nan,
                "n_cells": int(len(group)),
                "winner_match_rate": float(group["winner_match"].mean()),
                "mean_abs_rank_diff_mean": float(group["mean_abs_rank_diff"].mean()),
                "rank_corr_mean": float(group["rank_corr"].mean()),
            }
        )
    return pd.concat([cell_df, pd.DataFrame(summary_rows)], ignore_index=True, sort=False)


def comparison_counts(ast_row: pd.Series, base_row: pd.Series) -> dict[str, int]:
    return {
        "winner_match": int(float(ast_row["winner_match_rate"]) < float(base_row["winner_match_rate"])),
        "mean_abs_rank_diff": int(float(ast_row["mean_abs_rank_diff_mean"]) > float(base_row["mean_abs_rank_diff_mean"])),
        "rank_corr": int(float(ast_row["rank_corr_mean"]) < float(base_row["rank_corr_mean"])),
    }


def determine_verdict(summary_df: pd.DataFrame) -> tuple[str, dict[str, object]]:
    panel_summary = summary_df[summary_df["row_type"] == "panel_summary"].copy().set_index(["external_task", "reference_view"])
    strong = False
    native_loss_flags: list[bool] = []
    for task_name in NATIVE_TASKS:
        ast = panel_summary.loc[(task_name, "ASTROLABE-Full")]
        mae = panel_summary.loc[(task_name, "MAE")]
        legacy = panel_summary.loc[(task_name, "legacy_point_score")]
        ast_not_worse_both = (
            float(ast.winner_match_rate) >= float(mae.winner_match_rate) - TIE_TOL
            and float(ast.winner_match_rate) >= float(legacy.winner_match_rate) - TIE_TOL
            and float(ast.mean_abs_rank_diff_mean) <= float(mae.mean_abs_rank_diff_mean) + TIE_TOL
            and float(ast.mean_abs_rank_diff_mean) <= float(legacy.mean_abs_rank_diff_mean) + TIE_TOL
            and float(ast.rank_corr_mean) >= float(mae.rank_corr_mean) - TIE_TOL
            and float(ast.rank_corr_mean) >= float(legacy.rank_corr_mean) - TIE_TOL
        )
        strong = strong or ast_not_worse_both
        ast_vs_mae_losses = sum(comparison_counts(ast, mae).values())
        ast_vs_legacy_losses = sum(comparison_counts(ast, legacy).values())
        native_loss_flags.append(ast_vs_mae_losses >= 2 or ast_vs_legacy_losses >= 2)

    combined_ast = panel_summary.loc[("combined", "ASTROLABE-Full")]
    combined_mae = panel_summary.loc[("combined", "MAE")]
    combined_legacy = panel_summary.loc[("combined", "legacy_point_score")]
    combined_vs_mae = comparison_counts(combined_ast, combined_mae)
    combined_vs_legacy = comparison_counts(combined_ast, combined_legacy)
    combined_not_worse_than_both = not (sum(combined_vs_mae.values()) == 3 and sum(combined_vs_legacy.values()) == 3)

    if strong and combined_not_worse_than_both:
        verdict = "strong"
    elif all(native_loss_flags):
        verdict = "weak"
    else:
        verdict = "mixed"
    details = {
        "native_loss_flags": native_loss_flags,
        "combined_vs_mae_loss_count": int(sum(combined_vs_mae.values())),
        "combined_vs_legacy_loss_count": int(sum(combined_vs_legacy.values())),
    }
    return verdict, details


def manuscript_paragraph(verdict: str) -> str:
    if verdict == "strong":
        return (
            "External downstream validation based on exceedance-alert detection and major turning-point recovery "
            "showed that ASTROLABE-Full matched or exceeded MAE and the legacy pointwise score on ranking agreement, "
            "with the clearest advantage on the more event-sensitive task."
        )
    if verdict == "weak":
        return (
            "External downstream tasks did not confirm superior utility alignment for ASTROLABE-Full. The main "
            "contribution of ASTROLABE is therefore methodological: it reveals benchmark dependence on evaluation "
            "structure, preprocessing, and optimization prior without claiming downstream superiority."
        )
    return (
        "External downstream tasks did not support a single universally dominant evaluation view. ASTROLABE-Full "
        "remained competitive, particularly on event-sensitive structure, but is best interpreted as an audit layer "
        "rather than as a uniformly superior utility metric."
    )


def build_summary_markdown(
    alert_df: pd.DataFrame,
    turn_df: pd.DataFrame,
    rank_df: pd.DataFrame,
    verdict: str,
    verdict_details: dict[str, object],
) -> str:
    real_rows = int((alert_df["panel"] == "real_audit_core").sum())
    modern_rows = int((alert_df["panel"] == "modern_sanity_slice").sum())
    panel_summary = rank_df[rank_df["row_type"] == "panel_summary"].copy()
    lines = [
        "# WS4 External Utility Summary",
        "",
        f"- Real-panel evaluated files: `{real_rows}`",
        f"- Supplementary modern files: `{modern_rows}`",
        f"- Verdict: `{verdict}`",
        f"- Combined-task loss counts vs MAE / legacy: `{verdict_details['combined_vs_mae_loss_count']}` / `{verdict_details['combined_vs_legacy_loss_count']}`",
        "",
        "## Panel summaries",
        "",
    ]
    for task_name in ALL_TASKS:
        lines.append(f"### {task_name}")
        task_block = panel_summary[panel_summary["external_task"] == task_name].copy()
        for reference_view in ["MAE", "legacy_point_score", "ASTROLABE-Full"]:
            row = task_block[task_block["reference_view"] == reference_view].iloc[0]
            lines.append(
                f"- `{reference_view}`: winner match `{row['winner_match_rate']:.3f}`, "
                f"mean abs rank diff `{row['mean_abs_rank_diff_mean']:.3f}`, rank corr `{row['rank_corr_mean']:.3f}`"
            )
        lines.append("")
    lines.extend(
        [
            "## Manuscript-ready wording",
            "",
            manuscript_paragraph(verdict),
            "",
            "## Notes",
            "",
            "- `weather_probe` and `weather_probe2` were excluded from the supplementary modern slice.",
            "- Modern supplementary rows are not pooled into the 12-cell real-panel decision summary.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run WS4 external utility validation for ASTROLABE v13.")
    parser.add_argument("--clean", type=Path, default=CLEAN_REAL)
    parser.add_argument("--real-root", type=Path, default=REAL_ROOT)
    parser.add_argument("--modern-root", type=Path, default=MODERN_ROOT)
    parser.add_argument("--output", type=Path, default=OUTDIR)
    parser.add_argument("--skip-modern", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    real = load_clean_real(args.clean)
    ensure_real_targets_consistent(real)

    alert_records: list[dict[str, object]] = []
    turn_records: list[dict[str, object]] = []

    for row in real.to_dict("records"):
        alert_record, turn_record = evaluate_prediction_file(
            panel="real_audit_core",
            dataset=str(row["dataset"]),
            scaling=str(row["scaling"]),
            model=str(row["model"]),
            predictions_path=Path(str(row["predictions_path"])),
        )
        alert_records.append(alert_record)
        turn_records.append(turn_record)

    if not args.skip_modern and args.modern_root.exists():
        for row in collect_modern_rows(args.modern_root):
            alert_record, turn_record = evaluate_prediction_file(
                panel=str(row["panel"]),
                dataset=str(row["dataset"]),
                scaling=str(row["scaling"]),
                model=str(row["model"]),
                predictions_path=Path(str(row["predictions_path"])),
            )
            alert_records.append(alert_record)
            turn_records.append(turn_record)

    alert_df = pd.DataFrame(alert_records).sort_values(["panel", "dataset", "scaling", "model"]).reset_index(drop=True)
    turn_df = pd.DataFrame(turn_records).sort_values(["panel", "dataset", "scaling", "model"]).reset_index(drop=True)
    rank_df = build_rank_alignment(real, alert_df, turn_df)
    verdict, verdict_details = determine_verdict(rank_df)

    alert_df.to_csv(args.output / "external_alert_utility.csv", index=False)
    turn_df.to_csv(args.output / "external_turning_point_utility.csv", index=False)
    rank_df.to_csv(args.output / "external_utility_rank_alignment.csv", index=False)
    (args.output / "external_utility_summary.md").write_text(
        build_summary_markdown(alert_df, turn_df, rank_df, verdict, verdict_details),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
