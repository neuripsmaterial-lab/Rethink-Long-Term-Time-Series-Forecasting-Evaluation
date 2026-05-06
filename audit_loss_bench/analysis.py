from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import anchor_column


def load_table_tree(root: str | Path, filename: str) -> pd.DataFrame:
    frames = []
    for path in Path(root).rglob(filename):
        try:
            frame = pd.read_csv(path)
        except Exception:
            continue
        frame["_source_path"] = str(path)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def rank_views(view_df: pd.DataFrame, group_cols: list[str] | None = None) -> pd.DataFrame:
    if view_df.empty:
        return view_df
    groups = group_cols or ["dataset", "scaling", "metric_view"]
    ranked = view_df.copy()
    ranked["rank"] = ranked.groupby(groups)["score"].rank(method="dense", ascending=False)
    return ranked


def rank_flip_matrix(ranked_views: pd.DataFrame) -> pd.DataFrame:
    if ranked_views.empty:
        return pd.DataFrame()
    pivot = ranked_views.pivot_table(
        index=[col for col in ["dataset", "scaling", "model"] if col in ranked_views.columns],
        columns="metric_view",
        values="rank",
    )
    views = list(pivot.columns)
    rows = []
    for left, right in combinations(views, 2):
        diff = np.abs(pivot[left] - pivot[right]).dropna()
        rows.append(
            {
                "view_left": left,
                "view_right": right,
                "mean_abs_rank_diff": float(diff.mean()) if not diff.empty else 0.0,
                "max_abs_rank_diff": float(diff.max()) if not diff.empty else 0.0,
            }
        )
    return pd.DataFrame(rows)


def normalization_sensitivity(metrics_df: pd.DataFrame) -> pd.DataFrame:
    if metrics_df.empty or "scaling" not in metrics_df.columns:
        return pd.DataFrame()
    subset = metrics_df[metrics_df["scaling"].isin(["train_frozen", "oracle_global"])].copy()
    if subset.empty:
        return pd.DataFrame()
    pivot = subset.pivot_table(
        index=[col for col in ["dataset", "model", "horizon"] if col in subset.columns],
        columns="scaling",
        values=["astrolabe_full", "legacy_point_score", "proxy_utility_score"],
    )
    rows = []
    keys = [col for col in ["dataset", "model", "horizon"] if col in subset.columns]
    for idx, row in pivot.iterrows():
        entry = {}
        if isinstance(idx, tuple):
            for key, value in zip(keys, idx):
                entry[key] = value
        else:
            entry[keys[0]] = idx
        for metric_name in ["astrolabe_full", "legacy_point_score", "proxy_utility_score"]:
            try:
                train_frozen = row[(metric_name, "train_frozen")]
                oracle_global = row[(metric_name, "oracle_global")]
            except KeyError:
                continue
            entry[f"{metric_name}_delta"] = float(oracle_global - train_frozen)
        rows.append(entry)
    return pd.DataFrame(rows)


def proxy_correlations(metrics_df: pd.DataFrame) -> pd.DataFrame:
    if metrics_df.empty:
        return pd.DataFrame()
    rows = []
    proxy = metrics_df["proxy_utility_score"]
    for column in ["legacy_point_score", "astrolabe_min", "astrolabe_full"]:
        if column not in metrics_df.columns:
            continue
        corr = metrics_df[column].corr(proxy)
        rows.append({"metric_view": column, "proxy_corr": float(corr) if pd.notna(corr) else 0.0})
    return pd.DataFrame(rows)


def metamer_candidates(metrics_df: pd.DataFrame, anchor: str, top_k: int = 20) -> pd.DataFrame:
    if metrics_df.empty:
        return pd.DataFrame()
    anchor_col = anchor_column(anchor)
    if anchor_col not in metrics_df.columns:
        return pd.DataFrame()
    rows = []
    join_cols = [col for col in ["dataset", "scaling", "horizon"] if col in metrics_df.columns]
    for _, group in metrics_df.groupby(join_cols):
        records = group.to_dict("records")
        for left, right in combinations(records, 2):
            diff = abs(float(left[anchor_col]) - float(right[anchor_col]))
            ast_diff = abs(float(left.get("astrolabe_full", 0.0)) - float(right.get("astrolabe_full", 0.0)))
            rows.append(
                {
                    **{col: left.get(col) for col in join_cols},
                    "anchor_metric": anchor_col,
                    "model_left": left.get("model"),
                    "model_right": right.get("model"),
                    "anchor_diff": diff,
                    "astrolabe_full_diff": ast_diff,
                    "left_source": left.get("_source_path", ""),
                    "right_source": right.get("_source_path", ""),
                }
            )
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    return frame.sort_values(["anchor_diff", "astrolabe_full_diff"], ascending=[True, False]).head(top_k)
