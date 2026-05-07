from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REAL_CLEAN = ROOT / "astrolabe_plotting_bundle_v1" / "data" / "02_real_audit_clean.csv"
OUTDIR = ROOT / "artifacts" / "v13_upgrade" / "ws2"

ANCHORS = [
    ("mae", False),
    ("legacy_point_score", True),
]

RULE_ORDER = [
    "primary",
    "pct10",
    "pct25",
    "pct40",
    "range2p5",
    "range5",
    "range10",
]


def signed_margin(left: float, right: float, higher_is_better: bool) -> float:
    return left - right if higher_is_better else right - left


def build_all_candidates(real: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["dataset", "scaling", "horizon"]
    for (dataset, scaling, horizon), group in real.groupby(group_cols, sort=True):
        records = group.to_dict("records")
        for anchor_metric, higher_is_better in ANCHORS:
            anchor_values = group[anchor_metric].astype(float)
            cell_range = float(anchor_values.max() - anchor_values.min())
            base_pairs = []
            for left, right in itertools.combinations(records, 2):
                anchor_gap = abs(float(left[anchor_metric]) - float(right[anchor_metric]))
                base_pairs.append(
                    {
                        "dataset": dataset,
                        "scaling": scaling,
                        "horizon": int(horizon),
                        "anchor_metric": anchor_metric,
                        "anchor_higher_is_better": higher_is_better,
                        "model_left": left["model"],
                        "model_right": right["model"],
                        "left_anchor_value": float(left[anchor_metric]),
                        "right_anchor_value": float(right[anchor_metric]),
                        "anchor_diff": float(anchor_gap),
                        "within_cell_anchor_range": cell_range,
                        "left_astrolabe_full": float(left["astrolabe_full"]),
                        "right_astrolabe_full": float(right["astrolabe_full"]),
                        "left_proxy_utility_score": float(left["proxy_utility_score"]),
                        "right_proxy_utility_score": float(right["proxy_utility_score"]),
                        "left_legacy_point_score": float(left["legacy_point_score"]),
                        "right_legacy_point_score": float(right["legacy_point_score"]),
                        "left_mae": float(left["mae"]),
                        "right_mae": float(right["mae"]),
                    }
                )
            pair_df = pd.DataFrame(base_pairs)
            q10, q25, q40 = pair_df["anchor_diff"].quantile([0.10, 0.25, 0.40]).tolist()
            thresholds = {
                "primary": min(0.05 * cell_range, q25),
                "pct10": q10,
                "pct25": q25,
                "pct40": q40,
                "range2p5": 0.025 * cell_range,
                "range5": 0.05 * cell_range,
                "range10": 0.10 * cell_range,
            }
            for row in base_pairs:
                row["anchor_margin_signed"] = signed_margin(
                    row["left_anchor_value"], row["right_anchor_value"], higher_is_better
                )
                row["astrolabe_full_margin_signed"] = signed_margin(
                    row["left_astrolabe_full"], row["right_astrolabe_full"], True
                )
                row["proxy_utility_margin_signed"] = signed_margin(
                    row["left_proxy_utility_score"], row["right_proxy_utility_score"], True
                )
                row["legacy_point_score_margin_signed"] = signed_margin(
                    row["left_legacy_point_score"], row["right_legacy_point_score"], True
                )
                row["mae_margin_signed"] = signed_margin(row["left_mae"], row["right_mae"], False)
                for name, threshold in thresholds.items():
                    row[f"threshold_{name}"] = float(threshold)
                    row[f"qualifies_{name}"] = bool(row["anchor_diff"] <= threshold + 1e-12)
            rows.extend(base_pairs)
    frame = pd.DataFrame(rows)
    frame["anchor_rule_description"] = frame["anchor_metric"].map(
        {
            "mae": "lower is better",
            "legacy_point_score": "higher is better",
        }
    )
    return frame


def build_primary_rule(candidates: pd.DataFrame) -> pd.DataFrame:
    primary = candidates[candidates["qualifies_primary"]].copy()
    primary["ast_proxy_sign_match"] = (
        np.sign(primary["astrolabe_full_margin_signed"]) == np.sign(primary["proxy_utility_margin_signed"])
    ) & (np.sign(primary["proxy_utility_margin_signed"]) != 0)
    primary["anchor_proxy_sign_match"] = (
        np.sign(primary["anchor_margin_signed"]) == np.sign(primary["proxy_utility_margin_signed"])
    ) & (np.sign(primary["proxy_utility_margin_signed"]) != 0)
    return primary.sort_values(["anchor_metric", "dataset", "scaling", "anchor_diff", "astrolabe_full_margin_signed"])


def summarize_rule(sub: pd.DataFrame, rule: str, scope: str, dataset: str | None, scaling: str | None) -> dict[str, object]:
    proxy_sign = np.sign(sub["proxy_utility_margin_signed"])
    ast_sign = np.sign(sub["astrolabe_full_margin_signed"])
    anchor_sign = np.sign(sub["anchor_margin_signed"])
    non_zero = proxy_sign != 0
    ast_conc = int(((ast_sign == proxy_sign) & non_zero).sum())
    anchor_conc = int(((anchor_sign == proxy_sign) & non_zero).sum())
    count = int(len(sub))
    return {
        "scope": scope,
        "dataset": dataset or "",
        "scaling": scaling or "",
        "anchor_metric": str(sub["anchor_metric"].iloc[0]) if count else "",
        "rule": rule,
        "threshold_mean": float(sub[f"threshold_{rule}"].mean()) if count else 0.0,
        "n_pairs": count,
        "n_proxy_nonzero": int(non_zero.sum()),
        "ast_concordant": ast_conc,
        "anchor_concordant": anchor_conc,
        "ast_concordance_rate": float(ast_conc / max(int(non_zero.sum()), 1)),
        "anchor_concordance_rate": float(anchor_conc / max(int(non_zero.sum()), 1)),
        "concordance_advantage": float(ast_conc - anchor_conc),
        "median_abs_anchor_margin": float(sub["anchor_margin_signed"].abs().median()) if count else 0.0,
        "median_abs_astrolabe_margin": float(sub["astrolabe_full_margin_signed"].abs().median()) if count else 0.0,
        "median_abs_proxy_margin": float(sub["proxy_utility_margin_signed"].abs().median()) if count else 0.0,
    }


def build_sensitivity_summary(candidates: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for anchor_metric, _ in ANCHORS:
        anchor_sub = candidates[candidates["anchor_metric"] == anchor_metric].copy()
        for rule in RULE_ORDER:
            qualified = anchor_sub[anchor_sub[f"qualifies_{rule}"]].copy()
            if not qualified.empty:
                rows.append(summarize_rule(qualified, rule, "overall", None, None))
                for (dataset, scaling), cell in qualified.groupby(["dataset", "scaling"], sort=True):
                    rows.append(summarize_rule(cell, rule, "cell", dataset, scaling))
    frame = pd.DataFrame(rows)
    return frame.sort_values(["anchor_metric", "rule", "scope", "dataset", "scaling"]).reset_index(drop=True)


def build_protocol_markdown(candidates: pd.DataFrame, primary: pd.DataFrame, sensitivity: pd.DataFrame) -> str:
    overall = sensitivity[sensitivity["scope"] == "overall"].copy()
    primary_rows = overall[overall["rule"] == "primary"].copy().set_index("anchor_metric")

    lines = [
        "# WS2 Near-Tie Protocol",
        "",
        "## Rule definition",
        "",
        "For each `dataset × scaling × anchor` cell, all unordered model pairs are enumerated.",
        "",
        "The **primary near-tie rule** is:",
        "",
        "`abs(anchor gap) <= min(5% of within-cell anchor range, 25th percentile of all pairwise anchor gaps in that cell)`",
        "",
        "Sensitivity settings are also computed under:",
        "",
        "- `pct10`, `pct25`, `pct40` over pairwise anchor gaps",
        "- `range2p5`, `range5`, `range10` over within-cell anchor range",
        "",
        "Sign conventions:",
        "",
        "- Positive anchor margin means the `left` model is better under the anchor.",
        "- Positive ASTROLABE or proxy margin means the `left` model is better under that view.",
        "",
        "## Primary-rule results",
        "",
    ]
    for anchor in ["mae", "legacy_point_score"]:
        row = primary_rows.loc[anchor]
        lines.extend(
            [
                f"### `{anchor}`",
                "",
                f"- Qualified pairs: `{int(row['n_pairs'])}`",
                f"- ASTROLABE/proxy concordant: `{int(row['ast_concordant'])}/{int(row['n_proxy_nonzero'])}`",
                f"- Anchor/proxy concordant: `{int(row['anchor_concordant'])}/{int(row['n_proxy_nonzero'])}`",
                f"- Median |anchor margin|: `{row['median_abs_anchor_margin']:.6f}`",
                f"- Median |ASTROLABE margin|: `{row['median_abs_astrolabe_margin']:.6f}`",
                "",
            ]
        )

    lines.extend(
        [
            "## Sensitivity decision",
            "",
            "The near-tie claim is retained only if ASTROLABE shows a concordance advantage under the primary rule and at least two sensitivity settings.",
            "",
        ]
    )
    for anchor in ["mae", "legacy_point_score"]:
        sub = overall[overall["anchor_metric"] == anchor].copy()
        good_rules = sub[sub["concordance_advantage"] > 0]["rule"].tolist()
        lines.extend(
            [
                f"### `{anchor}`",
                "",
                f"- Rules with positive ASTROLABE concordance advantage: `{', '.join(good_rules)}`",
                f"- Primary-rule retained: `{'primary' in good_rules}`",
                f"- At least two sensitivity rules retained: `{sum(r != 'primary' for r in good_rules) >= 2}`",
                "",
            ]
        )

    lines.extend(
        [
            "## Output files",
            "",
            f"- Exhaustive candidates: `{OUTDIR / 'all_pair_candidates.csv'}`",
            f"- Primary-rule subset: `{OUTDIR / 'near_tie_primary_rule.csv'}`",
            f"- Sensitivity summary: `{OUTDIR / 'near_tie_sensitivity_summary.csv'}`",
            "",
            f"Total exhaustive candidate rows: `{len(candidates)}`",
            f"Primary-rule rows exported: `{len(primary)}`",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    real = pd.read_csv(REAL_CLEAN)
    candidates = build_all_candidates(real)
    primary = build_primary_rule(candidates)
    sensitivity = build_sensitivity_summary(candidates)

    candidates.to_csv(OUTDIR / "all_pair_candidates.csv", index=False)
    primary.to_csv(OUTDIR / "near_tie_primary_rule.csv", index=False)
    sensitivity.to_csv(OUTDIR / "near_tie_sensitivity_summary.csv", index=False)
    (OUTDIR / "near_tie_protocol.md").write_text(
        build_protocol_markdown(candidates, primary, sensitivity),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
