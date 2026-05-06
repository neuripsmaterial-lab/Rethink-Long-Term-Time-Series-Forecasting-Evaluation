#!/usr/bin/env python3
"""Validate ASTROLABE configs and task cards.

Two interfaces are supported:
- New reusable mode: --config CONFIG [--cards GLOB,...] [--report REPORT.json]
- Legacy mode: --task-cards DIR --out validation.csv
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path
from typing import Any

from common import ScriptError, die, dump_json, load_structured, parse_csv_list, write_csv_rows


LEGACY_REQUIRED_TOP_LEVEL = [
    "task_id",
    "decision_context",
    "target_variable",
    "action_triggered_by_forecast",
    "horizon",
    "data",
    "utility",
    "protocol",
    "claim_boundary",
]

CONFIG_REQUIRED = {
    "project": str,
    "prediction_schema": dict,
    "metric_views": dict,
    "normalization": dict,
    "loss_audit": dict,
    "outputs": dict,
}

TASK_REQUIRED_SCALARS = ("id", "agent", "panel")
CONFIRMATION_REQUIRED = ("status", "reviewer_role", "confirmed_date", "locked_config_hash")
CONFIRMED_STATUSES = {"confirmed", "locked", "approved"}


def nested_get(data: dict, path: str):
    current = data
    for part in path.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current


def validate_human_confirmation(card: dict, source: str) -> list[str]:
    errors: list[str] = []
    gate = card.get("human_confirmation")
    if not isinstance(gate, dict):
        return [f"{source}: missing human_confirmation gate"]

    for key in CONFIRMATION_REQUIRED:
        value = gate.get(key)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{source}: human_confirmation.{key} must be a non-empty string")

    status = str(gate.get("status", "")).strip().lower()
    if status and status not in CONFIRMED_STATUSES:
        errors.append(
            f"{source}: human_confirmation.status must be one of "
            f"{sorted(CONFIRMED_STATUSES)}, got {status!r}"
        )

    confirmed_date = str(gate.get("confirmed_date", "")).strip()
    if confirmed_date and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", confirmed_date):
        errors.append(f"{source}: human_confirmation.confirmed_date must use YYYY-MM-DD")

    role = str(gate.get("reviewer_role", "")).strip().lower()
    if role in {"agent", "code_agent", "llm", "model"}:
        errors.append(f"{source}: human_confirmation.reviewer_role must identify a human role")

    return errors


def validate_legacy_card(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        card = json.load(handle)

    rows: list[dict] = []
    task_id = str(card.get("task_id", path.stem))

    for field in LEGACY_REQUIRED_TOP_LEVEL:
        value = card.get(field)
        ok = value not in (None, "", [], {})
        rows.append(
            {
                "task_id": task_id,
                "card_path": str(path),
                "check": f"required:{field}",
                "status": "pass" if ok else "fail",
                "message": "" if ok else f"Missing top-level field `{field}`.",
            }
        )

    nested_checks = {
        "horizon.steps": lambda value: isinstance(value, int) and value > 0,
        "horizon.unit": lambda value: isinstance(value, str) and bool(value.strip()),
        "horizon.real_need": lambda value: isinstance(value, str) and len(value.strip()) >= 20,
        "horizon.why_not_shorter": lambda value: isinstance(value, str) and len(value.strip()) >= 20,
        "horizon.why_not_longer": lambda value: isinstance(value, str) and len(value.strip()) >= 20,
        "data.dataset": lambda value: isinstance(value, str) and bool(value.strip()),
        "data.context_length": lambda value: isinstance(value, int) and value > 0,
        "protocol.normalizations": lambda value: isinstance(value, list) and len(value) >= 1,
        "protocol.run_matrix": lambda value: isinstance(value, list) and len(value) >= 1,
        "protocol.seeds": lambda value: isinstance(value, list) and len(value) >= 1,
    }

    for field, predicate in nested_checks.items():
        value = nested_get(card, field)
        ok = predicate(value)
        rows.append(
            {
                "task_id": task_id,
                "card_path": str(path),
                "check": f"required:{field}",
                "status": "pass" if ok else "fail",
                "message": "" if ok else f"Missing or invalid `{field}`.",
            }
        )

    confirmation_errors = validate_human_confirmation(card, str(path))
    if confirmation_errors:
        for message in confirmation_errors:
            rows.append(
                {
                    "task_id": task_id,
                    "card_path": str(path),
                    "check": "human_confirmation",
                    "status": "fail",
                    "message": message,
                }
            )
    else:
        rows.append(
            {
                "task_id": task_id,
                "card_path": str(path),
                "check": "human_confirmation",
                "status": "pass",
                "message": "Task card is human-confirmed and locked.",
            }
        )

    action = str(card.get("action_triggered_by_forecast", "")).strip()
    real_need = str(nested_get(card, "horizon.real_need") or "").strip()
    horizon_ok = len(action) >= 20 and len(real_need) >= 20
    rows.append(
        {
            "task_id": task_id,
            "card_path": str(path),
            "check": "horizon_to_real_need_alignment",
            "status": "pass" if horizon_ok else "fail",
            "message": "" if horizon_ok else "Horizon must be tied to a concrete forecast-triggered action.",
        }
    )
    return rows


def run_legacy_mode(task_cards: str, out: str) -> int:
    card_dir = Path(task_cards)
    paths = sorted(card_dir.glob("*.json"))
    if not paths:
        raise SystemExit(f"No task-card JSON files found in {card_dir}")

    rows: list[dict] = []
    for path in paths:
        rows.extend(validate_legacy_card(path))

    failures = sum(1 for row in rows if row["status"] == "fail")
    for row in rows:
        row["hard_failures"] = failures

    write_csv_rows(
        out,
        rows,
        ["task_id", "card_path", "check", "status", "message", "hard_failures"],
    )
    if failures:
        raise SystemExit(f"Task-card validation failed with {failures} hard failures.")
    return 0


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def require_string_list(
    container: dict[str, Any],
    key: str,
    errors: list[str],
    *,
    context: str,
    allow_empty: bool = False,
) -> list[str]:
    value = container.get(key)
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        errors.append(f"{context}.{key} must be a list of non-empty strings")
        return []
    if not allow_empty and not value:
        errors.append(f"{context}.{key} must not be empty")
    return value


def validate_config(config: Any) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(config, dict):
        return ["config root must be a mapping"], warnings

    for key, expected_type in CONFIG_REQUIRED.items():
        if key not in config:
            errors.append(f"config missing required key: {key}")
        elif not isinstance(config[key], expected_type):
            errors.append(f"config.{key} must be {expected_type.__name__}")

    prediction = config.get("prediction_schema", {})
    if isinstance(prediction, dict):
        for key in ("model_column", "truth_column", "prediction_column"):
            if not isinstance(prediction.get(key), str) or not prediction.get(key):
                errors.append(f"config.prediction_schema.{key} must be a non-empty string")
        require_string_list(prediction, "cell_columns", errors, context="config.prediction_schema")

    metric_views = config.get("metric_views", {})
    if isinstance(metric_views, dict):
        views = require_string_list(metric_views, "views", errors, context="config.metric_views")
        baseline = metric_views.get("baseline_view")
        if not isinstance(baseline, str) or not baseline:
            errors.append("config.metric_views.baseline_view must be a non-empty string")
        elif views and baseline not in views:
            errors.append("config.metric_views.baseline_view must be present in config.metric_views.views")

    normalization = config.get("normalization", {})
    if isinstance(normalization, dict):
        require_string_list(normalization, "key_columns", errors, context="config.normalization")

    loss_audit = config.get("loss_audit", {})
    if isinstance(loss_audit, dict):
        require_string_list(loss_audit, "group_columns", errors, context="config.loss_audit")
        if not isinstance(loss_audit.get("loss_column"), str) or not loss_audit.get("loss_column"):
            errors.append("config.loss_audit.loss_column must be a non-empty string")
        if not isinstance(loss_audit.get("baseline_loss"), str) or not loss_audit.get("baseline_loss"):
            warnings.append("config.loss_audit.baseline_loss is empty; scripts will default to mse")
        metrics = loss_audit.get("metrics")
        if not isinstance(metrics, list) or not metrics:
            errors.append("config.loss_audit.metrics must be a non-empty list")
        else:
            for index, metric in enumerate(metrics):
                if isinstance(metric, str):
                    continue
                if not isinstance(metric, dict):
                    errors.append(f"config.loss_audit.metrics[{index}] must be a string or mapping")
                    continue
                column = metric.get("column")
                direction = metric.get("direction")
                if not isinstance(column, str) or not column:
                    errors.append(f"config.loss_audit.metrics[{index}].column must be a non-empty string")
                if direction not in {"higher", "lower"}:
                    errors.append(f"config.loss_audit.metrics[{index}].direction must be higher or lower")

    outputs = config.get("outputs", {})
    if isinstance(outputs, dict):
        if not isinstance(outputs.get("root"), str) or not outputs.get("root"):
            errors.append("config.outputs.root must be a non-empty string")

    task_card_globs = config.get("task_card_globs", [])
    if task_card_globs is not None:
        if not isinstance(task_card_globs, list) or not all(isinstance(item, str) for item in task_card_globs):
            errors.append("config.task_card_globs must be a list of strings when present")

    return errors, warnings


def load_task_cards(paths: list[Path]) -> tuple[list[dict[str, Any]], list[str]]:
    cards: list[dict[str, Any]] = []
    errors: list[str] = []
    for path in paths:
        try:
            loaded = load_structured(path)
        except ScriptError as exc:
            errors.append(str(exc))
            continue
        if isinstance(loaded, dict) and isinstance(loaded.get("tasks"), list):
            raw_cards = loaded["tasks"]
        else:
            raw_cards = as_list(loaded)
        for index, card in enumerate(raw_cards):
            if not isinstance(card, dict):
                errors.append(f"{path}: task card {index} must be a mapping")
                continue
            card = dict(card)
            card["_source_path"] = str(path)
            cards.append(card)
    return cards, errors


def validate_general_task_cards(cards: list[dict[str, Any]], *, strict_paths: bool = False) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    seen_ids: dict[str, str] = {}

    for card in cards:
        source = str(card.get("_source_path", "<memory>"))
        card_id = str(card.get("id", "")).strip()
        for key in TASK_REQUIRED_SCALARS:
            if not isinstance(card.get(key), str) or not str(card.get(key)).strip():
                errors.append(f"{source}: task card missing non-empty scalar key: {key}")
        if card_id:
            if card_id in seen_ids:
                errors.append(f"{source}: duplicate task id {card_id!r}; first seen in {seen_ids[card_id]}")
            seen_ids[card_id] = source

        inputs = card.get("inputs")
        outputs = card.get("outputs")
        if not isinstance(inputs, (list, dict)):
            errors.append(f"{source}: task {card_id or '<unknown>'} inputs must be a list or mapping")
        if not isinstance(outputs, (list, dict)):
            errors.append(f"{source}: task {card_id or '<unknown>'} outputs must be a list or mapping")

        command = card.get("command")
        script = card.get("script")
        if not isinstance(command, str) and not isinstance(script, str):
            errors.append(f"{source}: task {card_id or '<unknown>'} must define command or script")

        depends_on = card.get("depends_on", [])
        if depends_on is not None and not isinstance(depends_on, list):
            errors.append(f"{source}: task {card_id or '<unknown>'} depends_on must be a list when present")

        if strict_paths and isinstance(inputs, (list, dict)):
            input_values = inputs.values() if isinstance(inputs, dict) else inputs
            for value in input_values:
                if isinstance(value, str) and value and not Path(value).exists():
                    warnings.append(f"{source}: input path does not exist yet: {value}")

        errors.extend(validate_human_confirmation(card, source))

    known_ids = {str(card.get("id", "")).strip() for card in cards if card.get("id")}
    for card in cards:
        card_id = str(card.get("id", "")).strip()
        for dependency in as_list(card.get("depends_on", [])):
            if str(dependency) not in known_ids:
                warnings.append(f"task {card_id}: depends_on references unknown task id {dependency!r}")

    return errors, warnings


def expand_card_paths(config: Any, explicit_patterns: list[str]) -> list[Path]:
    patterns: list[str] = list(explicit_patterns)
    if isinstance(config, dict):
        patterns.extend(str(item) for item in as_list(config.get("task_card_globs", [])) if item)
    paths: list[Path] = []
    for pattern in patterns:
        matched = [Path(item) for item in glob.glob(pattern)]
        if not matched and Path(pattern).exists():
            matched = [Path(pattern)]
        paths.extend(matched)
    return sorted(set(paths), key=lambda path: str(path))


def build_report(
    config_path: Path,
    config_errors: list[str],
    config_warnings: list[str],
    card_paths: list[Path],
    cards: list[dict[str, Any]],
    card_errors: list[str],
    card_warnings: list[str],
) -> dict[str, Any]:
    return {
        "config_path": str(config_path),
        "task_card_paths": [str(path) for path in card_paths],
        "task_card_count": len(cards),
        "errors": sorted(config_errors + card_errors),
        "warnings": sorted(config_warnings + card_warnings),
        "valid": not (config_errors or card_errors),
    }


def run_config_mode(args: argparse.Namespace) -> int:
    config_path = Path(args.config)
    config = load_structured(config_path)
    config_errors, config_warnings = validate_config(config)
    card_paths = expand_card_paths(config, parse_csv_list(args.cards))
    cards, load_errors = load_task_cards(card_paths)
    card_errors, card_warnings = validate_general_task_cards(cards, strict_paths=args.strict_paths)
    report = build_report(
        config_path,
        config_errors,
        config_warnings,
        card_paths,
        cards,
        load_errors + card_errors,
        card_warnings,
    )
    if args.report:
        dump_json(args.report, report)
    print(
        f"Config valid: {report['valid']} | task cards: {report['task_card_count']} | "
        f"errors: {len(report['errors'])} | warnings: {len(report['warnings'])}"
    )
    for warning in report["warnings"]:
        print(f"WARNING: {warning}", file=sys.stderr)
    for error in report["errors"]:
        print(f"ERROR: {error}", file=sys.stderr)
    return 0 if report["valid"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="", help="YAML or JSON reusable ASTROLABE config to validate.")
    parser.add_argument("--cards", default="", help="Comma-separated task-card paths or globs for config mode.")
    parser.add_argument("--strict-paths", action="store_true", help="Warn when declared input paths do not exist.")
    parser.add_argument("--report", default="", help="Optional config-mode JSON report path.")
    parser.add_argument("--task-cards", default="", help="Legacy mode: directory containing task-card JSON files.")
    parser.add_argument("--out", default="", help="Legacy mode: output validation CSV path.")
    args = parser.parse_args(argv)

    try:
        if args.config:
            return run_config_mode(args)
        if args.task_cards and args.out:
            return run_legacy_mode(args.task_cards, args.out)
        parser.error("pass --config for reusable mode, or --task-cards DIR --out CSV for legacy mode")
    except ScriptError as exc:
        die(str(exc))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
