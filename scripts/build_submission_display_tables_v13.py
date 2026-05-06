#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE_TABLE_DIR = ROOT / "paper_artifacts" / "source_tables"
EVIDENCE_DIR = ROOT / "paper_artifacts" / "evidence"
ARTIFACT_DIR = ROOT / "paper_artifacts" / "submission_tables"
RENDERED_TABLE_PATH = ARTIFACT_DIR / "rendered_main_text_tables_v13.md"


def _winner_frame(real: pd.DataFrame) -> pd.DataFrame:
    views = {
        "MAE": ("mae", True),
        "legacy_point_score": ("legacy_point_score", False),
        "ASTROLABE-Min": ("astrolabe_min", False),
        "ASTROLABE-Full": ("astrolabe_full", False),
        "proxy_utility_construct": ("proxy_utility_construct", False),
    }
    rows: list[dict[str, object]] = []
    for (dataset, scaling), group in real.groupby(["dataset", "scaling"], sort=True):
        row: dict[str, object] = {"dataset": dataset, "scaling": scaling}
        for view, (column, lower_is_better) in views.items():
            ranked = group[["model", column]].sort_values(
                [column, "model"],
                ascending=[lower_is_better, True],
            )
            row[f"winner_{view}"] = ranked.iloc[0]["model"]
        rows.append(row)
    return pd.DataFrame(rows)


def _cell_ranks(group: pd.DataFrame, column: str, lower_is_better: bool) -> pd.DataFrame:
    ranked = group[["model", column]].sort_values(
        [column, "model"],
        ascending=[lower_is_better, True],
    ).reset_index(drop=True)
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    return ranked[["model", "rank"]]


def build_table1(real: pd.DataFrame) -> pd.DataFrame:
    views = {
        "MAE": ("mae", True),
        "legacy_point_score": ("legacy_point_score", False),
        "ASTROLABE-Min": ("astrolabe_min", False),
        "ASTROLABE-Full": ("astrolabe_full", False),
    }
    winners = _winner_frame(real)
    proxy_winners = winners["winner_proxy_utility_construct"]
    mae_winners = winners["winner_MAE"]

    rows: list[dict[str, object]] = []
    for view, (column, lower_is_better) in views.items():
        view_winners = winners[f"winner_{view}"]
        corrs: list[float] = []
        gaps: list[float] = []
        for _, group in real.groupby(["dataset", "scaling"], sort=True):
            proxy_ranks = _cell_ranks(group, "proxy_utility_construct", False).rename(
                columns={"rank": "proxy_rank"}
            )
            view_ranks = _cell_ranks(group, column, lower_is_better).rename(columns={"rank": "view_rank"})
            merged = proxy_ranks.merge(view_ranks, on="model")
            corrs.append(float(merged["proxy_rank"].corr(merged["view_rank"], method="pearson")))
            gaps.append(float((merged["proxy_rank"] - merged["view_rank"]).abs().mean()))
        rows.append(
            {
                "view": view,
                "winner_matches_proxy_construct": int((view_winners == proxy_winners).sum()),
                "winner_disagrees_with_MAE": int((view_winners != mae_winners).sum()),
                "mean_rank_corr_with_proxy_construct": round(float(np.mean(corrs)), 3),
                "mean_abs_rank_diff_to_proxy_construct": round(float(np.mean(gaps)), 3),
            }
        )
    return pd.DataFrame(rows)


def build_table_r1(real: pd.DataFrame, alignment: pd.DataFrame) -> pd.DataFrame:
    winners = _winner_frame(real)
    combined = alignment[
        (alignment["row_type"] == "cell")
        & (alignment["external_task"] == "combined")
        & (alignment["reference_view"] == "ASTROLABE-Full")
    ][["dataset", "scaling", "external_winner_model"]].rename(
        columns={"external_winner_model": "winner_external_combined"}
    )
    rendered = winners.merge(combined, on=["dataset", "scaling"], how="left")
    return rendered[
        [
            "dataset",
            "scaling",
            "winner_MAE",
            "winner_ASTROLABE-Full",
            "winner_proxy_utility_construct",
            "winner_external_combined",
        ]
    ].rename(
        columns={
            "winner_MAE": "winner_mae",
            "winner_ASTROLABE-Full": "winner_astrolabe_full",
            "winner_proxy_utility_construct": "winner_proxy_utility_construct",
        }
    )


def build_table3(norm: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "dataset",
        "model",
        "astrolabe_full_train_frozen",
        "astrolabe_full_oracle_global",
        "astrolabe_full_delta",
        "proxy_utility_score_delta",
    ]
    return norm.sort_values(
        ["abs_astrolabe_full_delta", "dataset", "model"],
        ascending=[False, True, True],
    ).head(8)[columns]


def df_to_markdown(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def build_markdown(table1: pd.DataFrame, table_r1: pd.DataFrame, table3: pd.DataFrame) -> str:
    bn1 = pd.DataFrame(
        [
            {
                "component": "matched real panel",
                "currently_present_in_this_paper": "Yes",
                "evidence_or_asset": "six audited datasets, two scaling regimes, five model families",
                "why_it_matters": "provides the real matched comparison core of the nucleus",
                "not_yet_complete": "family coverage is still too narrow for a finished general benchmark",
            },
            {
                "component": "multi-view benchmark auditing",
                "currently_present_in_this_paper": "Yes",
                "evidence_or_asset": "MAE, legacy_point_score, ASTROLABE-Min, ASTROLABE-Full",
                "why_it_matters": "exposes evaluation-family dependence directly",
                "not_yet_complete": "broader task families still need to be integrated into the future benchmark",
            },
            {
                "component": "protocol sensitivity",
                "currently_present_in_this_paper": "Yes",
                "evidence_or_asset": "normalization sensitivity, near-tie protocol, loss audit",
                "why_it_matters": "makes benchmark conclusions conditional on protocol assumptions rather than hiding them",
                "not_yet_complete": "wide/panel and exogenous regimes are not yet comparably activated",
            },
            {
                "component": "bounded external-task validation",
                "currently_present_in_this_paper": "Yes",
                "evidence_or_asset": "alert and turning-point tasks with strong WS4 alignment summary",
                "why_it_matters": "shows that the nucleus is not only metric-internal",
                "not_yet_complete": "not a deployment-level utility evaluation",
            },
            {
                "component": "benchmark blueprint",
                "currently_present_in_this_paper": "Yes",
                "evidence_or_asset": "V1 blueprint plus machine-readable registries",
                "why_it_matters": "turns the benchmark implication into a protocol-explicit future design",
                "not_yet_complete": "blueprint is design-level, not a completed evaluated benchmark release",
            },
            {
                "component": "broader acquisition layer",
                "currently_present_in_this_paper": "Yes",
                "evidence_or_asset": "60 local dataset entries and 4 remaining explicit candidates",
                "why_it_matters": "shows that benchmark expansion is concrete and already underway",
                "not_yet_complete": "downloaded assets are not yet harmonized into matched benchmark cells",
            },
        ]
    )
    return f"""# Rendered Main-Text Tables (v13)

This file contains manuscript-ready markdown renderings of the current main-text table set and one additional raw-view anchor table requested by the simulated review process.

## Table 1 | Benchmark agreement and disagreement across evaluation views in the clean real-data panel

{df_to_markdown(table1)}

Caption: The same `12` real `dataset × scaling` cells were re-ranked under `MAE`, `legacy_point_score`, `ASTROLABE-Min`, and `ASTROLABE-Full`. `ASTROLABE-Full` agrees with the `proxy utility construct` winner more often than the pointwise baselines and also disagrees with `MAE` in a material subset of cells, showing that benchmark conclusions depend on the evaluation view. Because the proxy construct overlaps with `ASTROLABE-Full` through shared trend, peak, and volatility components, these summary columns should be interpreted as construct-level evidence rather than as independent external utility validation.

## Table R1 | Cellwise winners under pointwise, audit, proxy-construct, and bounded external-task views

{df_to_markdown(table_r1)}

Caption: Raw winner identities for the `12` real `dataset × scaling` cells. The last column uses the equal-weight combined external downstream score from `WS4`, which averages alert utility and turning-point utility. This table is intended as a compact raw-results anchor for the main story: it shows directly where `MAE`, `ASTROLABE-Full`, the `proxy utility construct`, and the bounded external task agree or diverge.

## Table BN1 | What the current paper already establishes as a benchmark nucleus, and what remains for a finished benchmark

{df_to_markdown(bn1)}

Caption: The current package goes beyond a metric audit because it combines a matched real panel, protocol-sensitivity evidence, bounded external-task validation, a protocol-explicit benchmark blueprint, and a concrete acquisition layer. At the same time, it does not yet constitute a finished general benchmark: family coverage is incomplete, wide/panel and exogenous regimes are not yet fully activated, and the broader downloaded assets have not yet been harmonized into matched benchmark cells.

## Table 3 | Normalization sensitivity in the clean real-data panel

{df_to_markdown(table3)}

Caption: Main-text slice of the normalization audit, ordered by absolute `ASTROLABE-Full` shift between `train_frozen` and `oracle_global`. PatchTST shows the clearest sign-changing dependence on preprocessing regime, with positive movement on `traffic` and negative movement on `weather`, whereas the remaining large-magnitude shifts are more modest.
"""


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    real = pd.read_csv(SOURCE_TABLE_DIR / "02_real_audit_clean.csv").rename(
        columns={"proxy_utility_score": "proxy_utility_construct"}
    )
    alignment = pd.read_csv(EVIDENCE_DIR / "ws4_external_utility" / "external_utility_rank_alignment.csv")
    norm = pd.read_csv(SOURCE_TABLE_DIR / "05_normalization_sensitivity.csv")

    table1 = build_table1(real)
    table_r1 = build_table_r1(real, alignment)
    table3 = build_table3(norm)

    table1.to_csv(ARTIFACT_DIR / "table1_summary.csv", index=False)
    table_r1.to_csv(ARTIFACT_DIR / "table_r1_raw_winners.csv", index=False)
    table3.to_csv(ARTIFACT_DIR / "table3_main_text_slice.csv", index=False)

    markdown = build_markdown(table1, table_r1, table3)
    RENDERED_TABLE_PATH.write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
