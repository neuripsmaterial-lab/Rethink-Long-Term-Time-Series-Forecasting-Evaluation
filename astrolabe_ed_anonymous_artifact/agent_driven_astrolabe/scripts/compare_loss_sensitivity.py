from __future__ import annotations

import argparse

from common import group_rows, load_protocol, mean, ranking, read_csv_rows, run_label, sample_stdev, to_float, write_csv_rows


METRICS = ["mae", "rmse", "astrolabe_full", "astrolabe_min", "legacy_point_score", "proxy_utility_score"]


def relative_delta(new: float, base: float) -> float:
    if abs(base) <= 1e-12:
        return 0.0
    return (new - base) / abs(base)


def aggregate_by_loss(rows: list[dict], group_cols: list[str]) -> list[dict]:
    loss_rows = []
    for key, group in group_rows(rows, group_cols + ["loss"]).items():
        out = {column: value for column, value in zip(group_cols + ["loss"], key)}
        out["n_seeds"] = len({row.get("seed", "") for row in group})
        for metric in METRICS:
            values = [to_float(row.get(metric)) for row in group]
            out[metric] = mean(values)
            out[f"{metric}_seed_sd"] = sample_stdev(values)
        loss_rows.append(out)
    return loss_rows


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

    group_cols = protocol["grouping"]["loss_group"]
    reference_loss = str(protocol["loss"].get("reference", "mse"))
    ast_threshold = float(protocol["loss"].get("material_astrolabe_full_delta", 0.03))
    mae_threshold = float(protocol["loss"].get("material_mae_relative_delta", 0.05))

    loss_means = aggregate_by_loss(rows, group_cols)
    out_rows = []
    for key, group in group_rows(loss_means, group_cols).items():
        by_loss = {row.get("loss", ""): row for row in group}
        ref = by_loss.get(reference_loss)
        rank_map = ranking(group, "astrolabe_full", True)
        if ref is None:
            for row in group:
                out = dict(row)
                out["reference_loss"] = reference_loss
                out["rank_astrolabe_full"] = rank_map.get(run_label(row), "")
                out["status"] = "missing_reference"
                out_rows.append(out)
            continue

        ref_mae = to_float(ref.get("mae"))
        ref_ast = to_float(ref.get("astrolabe_full"))
        for row in group:
            out = dict(row)
            delta_ast = to_float(row.get("astrolabe_full")) - ref_ast
            delta_mae = to_float(row.get("mae")) - ref_mae
            rel_mae = relative_delta(to_float(row.get("mae")), ref_mae)
            out["reference_loss"] = reference_loss
            out["delta_astrolabe_full_vs_reference"] = delta_ast
            out["delta_mae_vs_reference"] = delta_mae
            out["relative_delta_mae_vs_reference"] = rel_mae
            out["rank_astrolabe_full"] = rank_map.get(run_label(row), "")
            if row.get("loss") == reference_loss:
                out["status"] = "reference"
            elif delta_ast >= ast_threshold or rel_mae <= -mae_threshold:
                out["status"] = "material_improvement"
            elif delta_ast <= -ast_threshold or rel_mae >= mae_threshold:
                out["status"] = "material_degradation"
            else:
                out["status"] = "similar"
            out_rows.append(out)

    fieldnames = group_cols + [
        "loss",
        "reference_loss",
        "n_seeds",
        "rank_astrolabe_full",
    ]
    for metric in METRICS:
        fieldnames.extend([metric, f"{metric}_seed_sd"])
    fieldnames.extend(
        [
            "delta_astrolabe_full_vs_reference",
            "delta_mae_vs_reference",
            "relative_delta_mae_vs_reference",
            "status",
        ]
    )
    write_csv_rows(args.out, out_rows, fieldnames)


if __name__ == "__main__":
    main()
