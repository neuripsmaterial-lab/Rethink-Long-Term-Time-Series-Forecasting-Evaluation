from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


class ScriptError(Exception):
    """User-facing error raised by reusable ASTROLABE command line tools."""


def die(message: str, code: int = 2) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(code)


PREDICTION_COLUMNS = [
    "task_id",
    "dataset",
    "horizon",
    "context_length",
    "model",
    "normalization",
    "loss",
    "seed",
    "window_id",
    "step",
    "y_true",
    "y_pred",
]

DEFAULT_PROTOCOL = {
    "metric_views": {
        "lower_is_better": ["mae", "rmse", "mase"],
        "higher_is_better": [
            "pearson_r",
            "trend_direction_acc",
            "peak_f1",
            "volatility_similarity",
            "legacy_point_score",
            "proxy_utility_score",
            "astrolabe_min",
            "astrolabe_full",
        ],
        "headline_view": "astrolabe_full",
        "anchor_view": "mae",
        "peak_quantile": 0.8,
    },
    "grouping": {
        "run_key": [
            "task_id",
            "dataset",
            "horizon",
            "context_length",
            "model",
            "normalization",
            "loss",
            "seed",
        ],
        "metric_view_group": ["task_id", "dataset", "horizon", "normalization", "seed"],
        "normalization_group": ["task_id", "dataset", "horizon", "model", "loss", "seed"],
        "loss_group": ["task_id", "dataset", "horizon", "model", "normalization"],
        "model_scope_group": ["task_id", "dataset", "horizon"],
    },
    "normalization": {
        "base": "train_frozen",
        "alternate": "oracle_global",
        "sensitive_astrolabe_full_abs_delta": 0.05,
        "sensitive_mae_relative_delta": 0.1,
    },
    "loss": {
        "reference": "mse",
        "material_astrolabe_full_delta": 0.03,
        "material_mae_relative_delta": 0.05,
    },
    "model_scope": {
        "required_baselines": ["naive", "seasonal_naive"],
        "required_core_models": ["dlinear"],
        "optional_modern_models": ["timesfm"],
        "complete_status_values": ["complete", "completed", "done", "ok"],
    },
    "report": {"max_rows_per_section": 8},
}


def read_json(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_structured(path: str | Path) -> Any:
    structured_path = Path(path)
    if not structured_path.exists():
        raise ScriptError(f"Structured file does not exist: {structured_path}")
    text = structured_path.read_text(encoding="utf-8")
    suffix = structured_path.suffix.lower()
    if suffix == ".json":
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise ScriptError(f"Invalid JSON in {structured_path}: {exc}") from exc
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except ImportError:
            return parse_simple_yaml(text, source=str(structured_path))
        try:
            return yaml.safe_load(text)
        except Exception as exc:  # pragma: no cover - depends on optional PyYAML
            raise ScriptError(f"Invalid YAML in {structured_path}: {exc}") from exc
    raise ScriptError(f"Unsupported file extension for {structured_path}; use .json, .yaml, or .yml")


def parse_simple_yaml(text: str, *, source: str = "<yaml>") -> Any:
    """Parse a small YAML subset for configs/task cards when PyYAML is absent."""

    lines: list[tuple[int, str, int]] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if "\t" in raw[: len(raw) - len(raw.lstrip())]:
            raise ScriptError(f"{source}:{lineno}: tabs are not supported by the fallback YAML parser")
        stripped = _strip_yaml_comment(raw).rstrip()
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        lines.append((indent, stripped.strip(), lineno))
    if not lines:
        return None
    value, index = _parse_yaml_block(lines, 0, lines[0][0], source)
    if index != len(lines):
        _, _, lineno = lines[index]
        raise ScriptError(f"{source}:{lineno}: could not parse trailing YAML content")
    return value


def _strip_yaml_comment(raw: str) -> str:
    quote: str | None = None
    escaped = False
    result: list[str] = []
    for char in raw:
        if escaped:
            result.append(char)
            escaped = False
            continue
        if char == "\\" and quote == '"':
            result.append(char)
            escaped = True
            continue
        if char in {"'", '"'}:
            if quote is None:
                quote = char
            elif quote == char:
                quote = None
            result.append(char)
            continue
        if char == "#" and quote is None:
            break
        result.append(char)
    return "".join(result)


def _parse_yaml_block(
    lines: list[tuple[int, str, int]],
    index: int,
    indent: int,
    source: str,
) -> tuple[Any, int]:
    if index >= len(lines):
        return None, index
    line_indent, content, lineno = lines[index]
    if line_indent != indent:
        raise ScriptError(f"{source}:{lineno}: unexpected indentation")
    if content.startswith("- "):
        return _parse_yaml_list(lines, index, indent, source)
    return _parse_yaml_mapping(lines, index, indent, source)


def _parse_yaml_list(
    lines: list[tuple[int, str, int]],
    index: int,
    indent: int,
    source: str,
) -> tuple[list[Any], int]:
    items: list[Any] = []
    while index < len(lines):
        line_indent, content, lineno = lines[index]
        if line_indent < indent:
            break
        if line_indent > indent:
            raise ScriptError(f"{source}:{lineno}: unexpected indentation inside list")
        if not content.startswith("- "):
            break
        rest = content[2:].strip()
        index += 1
        if not rest:
            if index < len(lines) and lines[index][0] > indent:
                item, index = _parse_yaml_block(lines, index, lines[index][0], source)
            else:
                item = None
        elif _looks_like_key_value(rest):
            key, raw_value = _split_yaml_key_value(rest, source, lineno)
            item: dict[str, Any] = {}
            if raw_value == "":
                if index < len(lines) and lines[index][0] > indent:
                    item[key], index = _parse_yaml_block(lines, index, lines[index][0], source)
                else:
                    item[key] = None
            else:
                item[key] = _parse_yaml_scalar(raw_value)
            if index < len(lines) and lines[index][0] > indent:
                extra, index = _parse_yaml_block(lines, index, lines[index][0], source)
                if not isinstance(extra, dict):
                    raise ScriptError(f"{source}:{lineno}: list item continuation must be a mapping")
                item.update(extra)
        else:
            item = _parse_yaml_scalar(rest)
        items.append(item)
    return items, index


def _parse_yaml_mapping(
    lines: list[tuple[int, str, int]],
    index: int,
    indent: int,
    source: str,
) -> tuple[dict[str, Any], int]:
    mapping: dict[str, Any] = {}
    while index < len(lines):
        line_indent, content, lineno = lines[index]
        if line_indent < indent:
            break
        if line_indent > indent:
            raise ScriptError(f"{source}:{lineno}: unexpected indentation inside mapping")
        if content.startswith("- "):
            break
        key, raw_value = _split_yaml_key_value(content, source, lineno)
        index += 1
        if raw_value == "":
            if index < len(lines) and lines[index][0] > indent:
                value, index = _parse_yaml_block(lines, index, lines[index][0], source)
            else:
                value = None
        else:
            value = _parse_yaml_scalar(raw_value)
        mapping[key] = value
    return mapping, index


def _looks_like_key_value(text: str) -> bool:
    if ":" not in text:
        return False
    key = text.split(":", 1)[0].strip()
    return bool(key) and not key.startswith(("http", "https"))


def _split_yaml_key_value(text: str, source: str, lineno: int) -> tuple[str, str]:
    if ":" not in text:
        raise ScriptError(f"{source}:{lineno}: expected 'key: value'")
    key, value = text.split(":", 1)
    key = key.strip()
    if not key:
        raise ScriptError(f"{source}:{lineno}: empty mapping key")
    return key, value.strip()


def _parse_yaml_scalar(text: str) -> Any:
    if text == "":
        return ""
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        return text[1:-1]
    lower = text.lower()
    if lower in {"true", "false"}:
        return lower == "true"
    if lower in {"null", "none", "~"}:
        return None
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(part.strip()) for part in inner.split(",")]
    try:
        if any(char in text for char in [".", "e", "E"]):
            return float(text)
        return int(text)
    except ValueError:
        return text


def load_protocol(path: str | Path | None) -> dict:
    if not path:
        return DEFAULT_PROTOCOL
    protocol = DEFAULT_PROTOCOL.copy()
    loaded = read_json(path)
    for key, value in loaded.items():
        if isinstance(value, dict) and isinstance(protocol.get(key), dict):
            merged = protocol[key].copy()
            merged.update(value)
            protocol[key] = merged
        else:
            protocol[key] = value
    return protocol


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(path: str | Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = fieldnames_union(rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def read_csv_dicts(path: str | Path) -> tuple[list[dict[str, str]], list[str]]:
    csv_path = Path(path)
    if not csv_path.exists():
        raise ScriptError(f"CSV file does not exist: {csv_path}")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ScriptError(f"CSV file has no header row: {csv_path}")
        rows = [dict(row) for row in reader]
    return rows, list(reader.fieldnames)


def format_cell(value: object) -> str:
    if isinstance(value, float):
        return format_float(value, digits=10)
    if value is None:
        return ""
    return str(value)


def write_csv_dicts(path: str | Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> Path:
    csv_path = Path(path)
    ensure_dir(csv_path.parent)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: format_cell(row.get(name, "")) for name in fieldnames})
    return csv_path


def write_text(path: str | Path, text: str) -> Path:
    text_path = Path(path)
    ensure_dir(text_path.parent)
    text_path.write_text(text.rstrip() + "\n", encoding="utf-8")
    return text_path


def parse_csv_list(value: str | None, default: list[str] | None = None) -> list[str]:
    if value is None:
        return list(default or [])
    return [part.strip() for part in value.split(",") if part.strip()]


def infer_numeric_columns(
    rows: list[dict[str, str]],
    fieldnames: list[str],
    *,
    exclude: Iterable[str] = (),
    min_fraction: float = 0.8,
) -> list[str]:
    excluded = set(exclude)
    numeric: list[str] = []
    for name in fieldnames:
        if name in excluded:
            continue
        seen = 0
        valid = 0
        for row in rows:
            value = row.get(name, "")
            if str(value).strip() == "":
                continue
            seen += 1
            try:
                parsed = float(str(value))
            except ValueError:
                continue
            if math.isfinite(parsed):
                valid += 1
        if seen and valid / seen >= min_fraction:
            numeric.append(name)
    return numeric


def stable_row_sort(rows: Iterable[dict[str, Any]], columns: list[str]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: tuple(str(row.get(col, "")) for col in columns))


def dump_json(path: str | Path, payload: Any) -> Path:
    json_path = Path(path)
    ensure_dir(json_path.parent)
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return json_path


def fieldnames_union(rows: list[dict]) -> list[str]:
    names: list[str] = []
    seen = set()
    for row in rows:
        for name in row:
            if name not in seen:
                seen.add(name)
                names.append(name)
    return names


def group_rows(rows: Iterable[dict], columns: list[str]) -> dict[tuple[str, ...], list[dict]]:
    groups: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    for row in rows:
        groups[tuple(str(row.get(column, "")) for column in columns)].append(row)
    return dict(groups)


def to_float(value: object, default: float = 0.0, *, column: str | None = None) -> float | None:
    try:
        if value is None or value == "":
            return None if column is not None else default
        parsed = float(value)
        if math.isfinite(parsed):
            return parsed
        return None if column is not None else default
    except (TypeError, ValueError):
        if column is not None:
            raise ScriptError(f"Could not parse numeric {column!r}: {value!r}")
        return default


def to_int(value: object, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def mean(values: Iterable[float | None], default: float = 0.0) -> float:
    values = [value for value in values if value is not None and math.isfinite(value)]
    if not values:
        return default
    return sum(values) / len(values)


def sample_stdev(values: Iterable[float]) -> float:
    values = list(values)
    if len(values) < 2:
        return 0.0
    return statistics.stdev(values)


def quantile(values: Iterable[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    q = max(0.0, min(1.0, q))
    pos = q * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    mx = mean(xs)
    my = mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mx) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - my) ** 2 for y in ys))
    if den_x <= 1e-12 or den_y <= 1e-12:
        return 0.0
    return num / (den_x * den_y)


def error_score(value: float) -> float:
    return 1.0 / (1.0 + max(0.0, value))


def signed_score(value: float) -> float:
    return max(0.0, min(1.0, 0.5 * (value + 1.0)))


def run_label(row: dict) -> str:
    model = str(row.get("model", "")).strip()
    loss = str(row.get("loss", "")).strip()
    if not loss or loss.lower() in {"none", "na", "n/a", "null"}:
        return model
    return f"{model}/{loss}"


def ranking(rows: list[dict], value_column: str, higher_is_better: bool) -> dict[str, int]:
    ordered = sorted(
        rows,
        key=lambda row: to_float(row.get(value_column), float("-inf") if higher_is_better else float("inf")),
        reverse=higher_is_better,
    )
    ranks: dict[str, int] = {}
    last_value: float | None = None
    current_rank = 0
    for index, row in enumerate(ordered, start=1):
        value = to_float(row.get(value_column))
        if last_value is None or abs(value - last_value) > 1e-12:
            current_rank = index
            last_value = value
        ranks[run_label(row)] = current_rank
    return ranks


def winner(rows: list[dict], value_column: str, higher_is_better: bool) -> str:
    if not rows:
        return ""
    ordered = sorted(
        rows,
        key=lambda row: to_float(row.get(value_column), float("-inf") if higher_is_better else float("inf")),
        reverse=higher_is_better,
    )
    return run_label(ordered[0])


def metric_direction(protocol: dict, metric: str) -> str:
    if metric in protocol["metric_views"].get("lower_is_better", []):
        return "lower"
    return "higher"


def is_higher_better(protocol: dict, metric: str) -> bool:
    return metric_direction(protocol, metric) == "higher"


def as_percent(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def format_float(value: object, digits: int = 6) -> str:
    parsed = to_float(value, default=float("nan"))
    if not math.isfinite(parsed):
        return ""
    return f"{parsed:.{digits}g}"


def require_columns(rows: list[dict] | list[str], required: list[str], source: str) -> None:
    if rows and isinstance(rows[0], dict):
        available = set(rows[0].keys())
        raise_type = "system_exit"
    else:
        available = set(str(row) for row in rows)
        raise_type = "script_error"
    missing = [column for column in required if column not in available]
    if missing:
        joined = ", ".join(missing)
        message = f"{source} is missing required columns: {joined}"
        if raise_type == "script_error":
            raise ScriptError(message)
        raise SystemExit(message)


def natural_key(row: dict) -> tuple:
    def part(value: object) -> tuple[int, object]:
        text = str(value)
        try:
            return (0, int(float(text)))
        except ValueError:
            return (1, text)

    return tuple(part(row.get(name, "")) for name in ("window_id", "step"))
