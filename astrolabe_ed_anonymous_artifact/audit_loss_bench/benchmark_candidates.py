from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_ROOT = ROOT / "data" / "benchmark_candidates"


@dataclass
class TSFSeries:
    attributes: dict[str, object]
    values: np.ndarray

    @property
    def series_name(self) -> str:
        raw = self.attributes.get("series_name")
        return str(raw) if raw is not None else "unknown_series"

    @property
    def start_timestamp(self) -> pd.Timestamp | None:
        raw = self.attributes.get("start_timestamp")
        if raw is None or (isinstance(raw, float) and not np.isfinite(raw)):
            return None
        return pd.Timestamp(raw)

    @property
    def non_missing_length(self) -> int:
        return int(np.isfinite(self.values).sum())

    @property
    def missing_count(self) -> int:
        return int(np.isnan(self.values).sum())

    @property
    def variability(self) -> float:
        if self.non_missing_length == 0:
            return float("-inf")
        return float(np.nanstd(self.values))


@dataclass
class TSFDataset:
    relation: str
    frequency: str
    missing: bool
    equallength: bool
    attributes: list[tuple[str, str]]
    series: list[TSFSeries]
    source_path: Path

    @property
    def has_start_timestamp(self) -> bool:
        return any(name == "start_timestamp" for name, _ in self.attributes)


def candidate_local_paths(slug: str) -> dict[str, Path]:
    base = CANDIDATE_ROOT / slug
    return {
        "base": base,
        "raw": base / "raw",
        "unpacked": base / "unpacked",
    }


def discover_candidate_file(slug: str) -> Path:
    paths = candidate_local_paths(slug)
    raw_csvs = sorted(paths["raw"].glob("*.csv"))
    if raw_csvs:
        return raw_csvs[0]
    unpacked_csvs = sorted(paths["unpacked"].glob("*.csv"))
    if unpacked_csvs:
        return unpacked_csvs[0]
    tsf_files = sorted(paths["unpacked"].glob("*.tsf"))
    if tsf_files:
        return tsf_files[0]
    raise FileNotFoundError(f"Could not find a candidate file for '{slug}' under {paths['base']}")


def _parse_bool_token(value: str) -> bool:
    key = value.strip().lower()
    if key in {"true", "yes"}:
        return True
    if key in {"false", "no"}:
        return False
    raise ValueError(f"Unsupported TSF boolean token: {value}")


def _parse_date_token(value: str) -> pd.Timestamp:
    token = value.strip()
    if " " in token:
        date_part, time_part = token.split(" ", 1)
        token = f"{date_part} {time_part.replace('-', ':')}"
    return pd.Timestamp(token)


def _parse_attribute_value(raw: str, type_name: str) -> object:
    kind = type_name.strip().lower()
    if raw == "?":
        return np.nan
    if kind in {"numeric", "real", "integer"}:
        return float(raw)
    if kind == "date":
        return _parse_date_token(raw)
    return raw


def parse_tsf_file(path: str | Path) -> TSFDataset:
    source = Path(path)
    relation = source.stem
    frequency = "unknown"
    missing = False
    equallength = False
    attributes: list[tuple[str, str]] = []
    series_rows: list[TSFSeries] = []
    in_data = False

    with source.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            lower = line.lower()
            if lower.startswith("@relation"):
                relation = line.split(maxsplit=1)[1].strip()
                continue
            if lower.startswith("@attribute"):
                _, name, type_name = line.split(maxsplit=2)
                attributes.append((name.strip(), type_name.strip()))
                continue
            if lower.startswith("@frequency"):
                frequency = line.split(maxsplit=1)[1].strip().lower()
                continue
            if lower.startswith("@missing"):
                missing = _parse_bool_token(line.split(maxsplit=1)[1])
                continue
            if lower.startswith("@equallength"):
                equallength = _parse_bool_token(line.split(maxsplit=1)[1])
                continue
            if lower.startswith("@data"):
                in_data = True
                continue
            if not in_data:
                continue

            parts = line.split(":")
            if len(parts) != len(attributes) + 1:
                raise ValueError(
                    f"Malformed TSF data row in {source}: expected {len(attributes) + 1} fields, got {len(parts)}"
                )
            attr_tokens = parts[:-1]
            values_token = parts[-1]
            attr_values = {
                name: _parse_attribute_value(token, type_name)
                for (name, type_name), token in zip(attributes, attr_tokens)
            }
            values = np.array(
                [np.nan if token == "?" else float(token) for token in values_token.split(",")],
                dtype=float,
            )
            series_rows.append(TSFSeries(attributes=attr_values, values=values))

    if not series_rows:
        raise ValueError(f"No TSF data rows found in {source}")

    return TSFDataset(
        relation=relation,
        frequency=frequency,
        missing=missing,
        equallength=equallength,
        attributes=attributes,
        series=series_rows,
        source_path=source,
    )


def choose_representative_series(dataset: TSFDataset) -> TSFSeries:
    ranked = sorted(
        dataset.series,
        key=lambda item: (
            item.non_missing_length,
            item.variability,
            item.series_name,
        ),
        reverse=True,
    )
    return ranked[0]


def timestamp_step_for_frequency(frequency: str) -> str | pd.DateOffset:
    mapping: dict[str, str | pd.DateOffset] = {
        "hourly": "1h",
        "half_hourly": "30min",
        "daily": "1D",
        "weekly": "7D",
        "monthly": pd.DateOffset(months=1),
        "quarterly": pd.DateOffset(months=3),
        "yearly": pd.DateOffset(years=1),
        "10_minutes": "10min",
        "minutely": "1min",
        "4_seconds": "4s",
    }
    if frequency not in mapping:
        raise ValueError(f"Unsupported TSF frequency for timestamp generation: {frequency}")
    return mapping[frequency]


def build_series_frame(dataset: TSFDataset, series: TSFSeries) -> pd.DataFrame:
    if series.start_timestamp is None:
        raise ValueError(f"TSF dataset '{dataset.source_path}' lacks a start timestamp for series '{series.series_name}'")
    step = timestamp_step_for_frequency(dataset.frequency)
    timestamps = pd.date_range(start=series.start_timestamp, periods=len(series.values), freq=step)
    return pd.DataFrame({"timestamp": timestamps, "target": series.values.astype(float)})


def copy_candidate_csv(source: str | Path, target: str | Path) -> Path:
    src = Path(source)
    dst = Path(target)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def infer_candidate_format(slug: str) -> str:
    suffix = discover_candidate_file(slug).suffix.lower()
    if suffix == ".csv":
        return "csv"
    if suffix == ".tsf":
        return "tsf"
    raise ValueError(f"Unsupported candidate file type for '{slug}': {suffix}")
