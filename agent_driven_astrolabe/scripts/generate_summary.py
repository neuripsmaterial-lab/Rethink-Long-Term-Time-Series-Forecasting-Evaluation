#!/usr/bin/env python3
"""Generate a compact Markdown summary from ASTROLABE script outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from common import ScriptError, die, format_float, read_csv_dicts, write_text


KNOWN_FILES = {
    "validation": "validation_report.json",
    "stability_summary": "view_stability_summary.csv",
    "cell_stability": "cell_stability.csv",
    "normalization_summary": "normalization_summary.csv",
    "loss_best": "loss_metric_best.csv",
    "loss_disagreement": "loss_rank_disagreement.csv",
}


def find_known_files(root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for label, filename in KNOWN_FILES.items():
        matches = sorted(root.rglob(filename), key=lambda path: str(path))
        if matches:
            found[label] = matches[0]
    return found


def load_single_csv_row(path: Path) -> dict[str, str] | None:
    rows, _ = read_csv_dicts(path)
    return rows[0] if rows else None


def top_csv_rows(path: Path, limit: int = 5) -> tuple[list[dict[str, str]], list[str]]:
    rows, fields = read_csv_dicts(path)
    return rows[:limit], fields


def validation_section(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    lines = [
        "## Validation",
        "",
        f"- Valid: `{payload.get('valid')}`",
        f"- Task cards: `{payload.get('task_card_count', 0)}`",
        f"- Errors: `{len(payload.get('errors', []))}`",
        f"- Warnings: `{len(payload.get('warnings', []))}`",
    ]
    for error in payload.get("errors", [])[:5]:
        lines.append(f"- Error: `{error}`")
    for warning in payload.get("warnings", [])[:5]:
        lines.append(f"- Warning: `{warning}`")
    return lines


def stability_section(path: Path) -> list[str]:
    row = load_single_csv_row(path)
    lines = ["## Metric-View Stability", ""]
    if not row:
        return [*lines, "- No stability summary rows found."]
    lines.extend(
        [
            f"- Cells: `{row.get('cells', '')}`",
            f"- Views: `{row.get('views', '')}`",
            f"- Baseline view: `{row.get('baseline_view', '')}`",
            f"- All-view same-winner fraction: `{row.get('all_views_same_winner_fraction', '')}`",
            f"- Mean winner-match rate vs baseline: `{row.get('mean_winner_match_rate_vs_baseline', '')}`",
            f"- Mean rank tau vs baseline: `{row.get('mean_rank_tau_vs_baseline', '')}`",
        ]
    )
    return lines


def cell_stability_section(path: Path) -> list[str]:
    rows, _ = read_csv_dicts(path)
    if not rows:
        return ["## Unstable Cells", "", "- No cell stability rows found."]
    ranked = sorted(
        rows,
        key=lambda row: (
            float(row.get("winner_match_rate_vs_baseline") or 1.0),
            float(row.get("mean_rank_tau_vs_baseline") or 1.0),
            str(row),
        ),
    )
    lines = ["## Unstable Cells", ""]
    for row in ranked[:5]:
        labels = [f"{key}={value}" for key, value in row.items() if key not in {"baseline_view", "baseline_winner", "views_evaluated", "unique_winners", "all_views_same_winner", "winner_match_rate_vs_baseline", "mean_rank_tau_vs_baseline"}]
        lines.append(
            f"- `{', '.join(labels)}`: baseline winner `{row.get('baseline_winner', '')}`, "
            f"unique winners `{row.get('unique_winners', '')}`, match rate `{row.get('winner_match_rate_vs_baseline', '')}`"
        )
    return lines


def normalization_section(path: Path) -> list[str]:
    rows, _ = read_csv_dicts(path)
    lines = ["## Normalization Comparison", ""]
    if not rows:
        return [*lines, "- No normalization summary rows found."]
    ranked = sorted(rows, key=lambda row: (-float(row.get("mean_abs_delta") or 0.0), row.get("metric", "")))
    for row in ranked[:5]:
        lines.append(
            f"- `{row.get('metric', '')}`: mean abs delta `{row.get('mean_abs_delta', '')}`, "
            f"max abs delta `{row.get('max_abs_delta', '')}` at `{row.get('max_abs_delta_key', '')}`"
        )
    return lines


def loss_section(best_path: Path | None, disagreement_path: Path | None) -> list[str]:
    lines = ["## Loss Comparison", ""]
    if best_path is None:
        return [*lines, "- No loss best-by-metric output found."]
    best_rows, _ = read_csv_dicts(best_path)
    if not best_rows:
        lines.append("- No loss best-by-metric rows found.")
    else:
        for row in best_rows[:8]:
            group = [f"{key}={value}" for key, value in row.items() if key not in {"metric", "direction", "best_loss", "best_value", "baseline_loss", "baseline_value", "best_improvement_vs_baseline", "losses_compared"}]
            lines.append(
                f"- `{row.get('metric', '')}` for `{', '.join(group)}`: best `{row.get('best_loss', '')}` "
                f"with improvement vs `{row.get('baseline_loss', '')}` `{row.get('best_improvement_vs_baseline', '')}`"
            )
    if disagreement_path is not None:
        rows, _ = read_csv_dicts(disagreement_path)
        disagreements = [row for row in rows if int(row.get("unique_metric_winners") or 0) > 1]
        lines.append(f"- Groups with metric-winner disagreement: `{len(disagreements)}`")
    return lines


def build_summary(root: Path, found: dict[str, Path]) -> str:
    lines = [
        "# Agent-Driven ASTROLABE Summary",
        "",
        f"Input directory: `{root}`",
        "",
    ]
    if "validation" in found:
        lines.extend(validation_section(found["validation"]))
        lines.append("")
    if "stability_summary" in found:
        lines.extend(stability_section(found["stability_summary"]))
        lines.append("")
    if "cell_stability" in found:
        lines.extend(cell_stability_section(found["cell_stability"]))
        lines.append("")
    if "normalization_summary" in found:
        lines.extend(normalization_section(found["normalization_summary"]))
        lines.append("")
    if "loss_best" in found or "loss_disagreement" in found:
        lines.extend(loss_section(found.get("loss_best"), found.get("loss_disagreement")))
        lines.append("")

    lines.extend(["## Source Files", ""])
    if found:
        for label, path in sorted(found.items()):
            lines.append(f"- {label}: `{path}`")
    else:
        lines.append("- No recognized ASTROLABE output files found.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Directory containing script outputs.")
    parser.add_argument("--output", required=True, help="Markdown summary path.")
    args = parser.parse_args(argv)

    try:
        root = Path(args.input_dir)
        if not root.exists():
            raise ScriptError(f"input directory does not exist: {root}")
        found = find_known_files(root)
        output_path = write_text(args.output, build_summary(root, found))
        print(f"Wrote Markdown summary: {output_path}")
        return 0
    except (ScriptError, json.JSONDecodeError, ValueError) as exc:
        die(str(exc))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
