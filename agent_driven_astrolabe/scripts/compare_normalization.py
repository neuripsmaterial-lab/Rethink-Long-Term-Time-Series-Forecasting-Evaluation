from __future__ import annotations

import argparse

from common import group_rows, load_protocol, read_csv_rows, to_float, write_csv_rows


METRICS = ["mae", "rmse", "astrolabe_full", "trend_direction_acc", "peak_f1", "volatility_similarity"]


def relative_delta(new: float, base: float) -> float:
    if abs(base) <= 1e-12:
        return 0.0
    return (new - base) / abs(base)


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

    group_cols = protocol["grouping"]["normalization_group"]
    base_norm = protocol["normalization"]["base"]
    alt_norm = protocol["normalization"]["alternate"]
    ast_threshold = float(protocol["normalization"].get("sensitive_astrolabe_full_abs_delta", 0.05))
    mae_rel_threshold = float(protocol["normalization"].get("sensitive_mae_relative_delta", 0.1))

    out_rows = []
    for key, group in group_rows(rows, group_cols).items():
        by_norm = {row.get("normalization", ""): row for row in group}
        out_row = {column: value for column, value in zip(group_cols, key)}
        out_row["base_normalization"] = base_norm
        out_row["alternate_normalization"] = alt_norm
        if base_norm not in by_norm or alt_norm not in by_norm:
            out_row["status"] = "missing_pair"
            out_rows.append(out_row)
            continue

        base = by_norm[base_norm]
        alternate = by_norm[alt_norm]
        for metric in METRICS:
            base_value = to_float(base.get(metric))
            alt_value = to_float(alternate.get(metric))
            out_row[f"{metric}_{base_norm}"] = base_value
            out_row[f"{metric}_{alt_norm}"] = alt_value
            out_row[f"delta_{metric}_{alt_norm}_minus_{base_norm}"] = alt_value - base_value
            out_row[f"relative_delta_{metric}"] = relative_delta(alt_value, base_value)

        ast_delta = abs(to_float(out_row[f"delta_astrolabe_full_{alt_norm}_minus_{base_norm}"]))
        mae_rel = abs(to_float(out_row["relative_delta_mae"]))
        out_row["status"] = "sensitive" if ast_delta >= ast_threshold or mae_rel >= mae_rel_threshold else "stable"
        out_rows.append(out_row)

    fieldnames = group_cols + [
        "base_normalization",
        "alternate_normalization",
        "status",
    ]
    for metric in METRICS:
        fieldnames.extend(
            [
                f"{metric}_{base_norm}",
                f"{metric}_{alt_norm}",
                f"delta_{metric}_{alt_norm}_minus_{base_norm}",
                f"relative_delta_{metric}",
            ]
        )
    write_csv_rows(args.out, out_rows, fieldnames)


if __name__ == "__main__":
    main()

