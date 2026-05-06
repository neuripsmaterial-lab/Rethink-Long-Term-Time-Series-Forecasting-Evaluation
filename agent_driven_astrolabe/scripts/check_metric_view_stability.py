from __future__ import annotations

import argparse

from common import (
    group_rows,
    is_higher_better,
    load_protocol,
    ranking,
    read_csv_rows,
    run_label,
    to_float,
    winner,
    write_csv_rows,
)


DEFAULT_VIEWS = ["mae", "legacy_point_score", "astrolabe_min", "astrolabe_full", "proxy_utility_score"]


def max_rank_shift(rows: list[dict], reference_view: str, views: list[str], protocol: dict) -> int:
    reference = ranking(rows, reference_view, is_higher_better(protocol, reference_view))
    shifts = []
    for view in views:
        ranks = ranking(rows, view, is_higher_better(protocol, view))
        for label, ref_rank in reference.items():
            if label in ranks:
                shifts.append(abs(ranks[label] - ref_rank))
    return max(shifts) if shifts else 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    protocol = load_protocol(args.config)
    rows = read_csv_rows(args.metrics)
    if not rows:
        raise SystemExit("Metric input is empty.")

    group_cols = protocol["grouping"]["metric_view_group"]
    headline = protocol["metric_views"].get("headline_view", "astrolabe_full")
    anchor = protocol["metric_views"].get("anchor_view", "mae")
    views = DEFAULT_VIEWS

    out_rows = []
    for key, group in group_rows(rows, group_cols).items():
        winners = {view: winner(group, view, is_higher_better(protocol, view)) for view in views}
        winner_set = {value for value in winners.values() if value}
        best_headline = winners.get(headline, "")
        best_anchor = winners.get(anchor, "")
        headline_score = ""
        anchor_score = ""
        for row in group:
            if run_label(row) == best_headline:
                headline_score = to_float(row.get(headline))
            if run_label(row) == best_anchor:
                anchor_score = to_float(row.get(anchor))
        out_row = {column: value for column, value in zip(group_cols, key)}
        out_row.update(
            {
                "n_variants": len(group),
                "anchor_view": anchor,
                "headline_view": headline,
                "anchor_winner": best_anchor,
                "headline_winner": best_headline,
                "same_anchor_headline_winner": str(best_anchor == best_headline).lower(),
                "view_winner_count": len(winner_set),
                "max_rank_shift_vs_headline": max_rank_shift(group, headline, views, protocol),
                "anchor_winner_score": anchor_score,
                "headline_winner_score": headline_score,
                "mae_winner": winners.get("mae", ""),
                "legacy_point_score_winner": winners.get("legacy_point_score", ""),
                "astrolabe_min_winner": winners.get("astrolabe_min", ""),
                "astrolabe_full_winner": winners.get("astrolabe_full", ""),
                "proxy_utility_score_winner": winners.get("proxy_utility_score", ""),
                "status": "unstable" if len(winner_set) > 1 else "stable",
            }
        )
        out_rows.append(out_row)

    fieldnames = group_cols + [
        "n_variants",
        "anchor_view",
        "headline_view",
        "anchor_winner",
        "headline_winner",
        "same_anchor_headline_winner",
        "view_winner_count",
        "max_rank_shift_vs_headline",
        "anchor_winner_score",
        "headline_winner_score",
        "mae_winner",
        "legacy_point_score_winner",
        "astrolabe_min_winner",
        "astrolabe_full_winner",
        "proxy_utility_score_winner",
        "status",
    ]
    write_csv_rows(args.out, out_rows, fieldnames)


if __name__ == "__main__":
    main()

