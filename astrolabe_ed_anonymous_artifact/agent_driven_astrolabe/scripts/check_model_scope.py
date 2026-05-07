from __future__ import annotations

import argparse

from common import group_rows, load_protocol, read_csv_rows, write_csv_rows


def normalize(value: str) -> str:
    return str(value).strip().lower()


def complete_rows(rows: list[dict], complete_status_values: set[str]) -> list[dict]:
    return [row for row in rows if normalize(row.get("status", "")) in complete_status_values]


def row_key(row: dict, columns: list[str]) -> tuple[str, ...]:
    return tuple(normalize(row.get(column, "")) for column in columns)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-manifest", required=True)
    parser.add_argument("--metrics", default="", help="Optional metric_views.csv used to verify completed manifest rows.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    protocol = load_protocol(args.config)
    rows = read_csv_rows(args.run_manifest)
    if not rows:
        raise SystemExit("Run manifest is empty.")

    cfg = protocol["model_scope"]
    complete_values = {normalize(value) for value in cfg.get("complete_status_values", [])}
    required_baselines = {normalize(value) for value in cfg.get("required_baselines", [])}
    required_core = {normalize(value) for value in cfg.get("required_core_models", [])}
    optional_modern = {normalize(value) for value in cfg.get("optional_modern_models", [])}

    group_cols = protocol["grouping"]["model_scope_group"]
    evidence_cols = group_cols + ["model", "normalization", "loss", "seed"]
    metric_keys: set[tuple[str, ...]] | None = None
    if args.metrics:
        metric_rows = read_csv_rows(args.metrics)
        metric_keys = {row_key(row, evidence_cols) for row in metric_rows}

    out_rows = []
    for key, group in group_rows(rows, group_cols).items():
        complete = complete_rows(group, complete_values)
        if metric_keys is None:
            verified_complete = complete
            missing_outputs: list[dict] = []
        else:
            verified_complete = [row for row in complete if row_key(row, evidence_cols) in metric_keys]
            missing_outputs = [row for row in complete if row_key(row, evidence_cols) not in metric_keys]

        models = {normalize(row.get("model", "")) for row in verified_complete}
        missing_baselines = sorted(required_baselines - models)
        missing_core = sorted(required_core - models)
        missing_modern = sorted(optional_modern - models)

        if missing_outputs:
            status = "fail"
            claim_scope = "manifest has completed rows without matching metric outputs"
        elif missing_baselines or missing_core:
            status = "fail"
            claim_scope = "audit incomplete; do not make ranking claims"
        elif missing_modern:
            status = "warn"
            claim_scope = "classic-model audit; modern-model claims are out of scope"
        else:
            status = "pass"
            claim_scope = "observed model panel supports bounded comparison claims"

        out = {column: value for column, value in zip(group_cols, key)}
        out.update(
            {
                "declared_completed_run_count": len(complete),
                "verified_completed_run_count": len(verified_complete),
                "missing_completed_outputs": ";".join(
                    "/".join(row.get(column, "") for column in evidence_cols) for row in missing_outputs
                ),
                "completed_models": ";".join(sorted(models)),
                "missing_required_baselines": ";".join(missing_baselines),
                "missing_required_core_models": ";".join(missing_core),
                "missing_optional_modern_models": ";".join(missing_modern),
                "status": status,
                "claim_scope": claim_scope,
            }
        )
        out_rows.append(out)

    fieldnames = group_cols + [
        "declared_completed_run_count",
        "verified_completed_run_count",
        "missing_completed_outputs",
        "completed_models",
        "missing_required_baselines",
        "missing_required_core_models",
        "missing_optional_modern_models",
        "status",
        "claim_scope",
    ]
    write_csv_rows(args.out, out_rows, fieldnames)


if __name__ == "__main__":
    main()
