from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .benchmark_candidates import (
    TSFDataset,
    TSFSeries,
    candidate_local_paths,
    parse_tsf_file,
    timestamp_step_for_frequency,
)
from .utils import write_json


ROOT = Path(__file__).resolve().parents[1]
BENCH_ROOT = ROOT / "artifacts" / "v13_upgrade" / "benchmark_v1"
PREVIEW_LOCK_DIR = BENCH_ROOT / "supporting_panel_preview_round1"
PREVIEW_EXEC_DIR = BENCH_ROOT / "supporting_panel_preview_execution_round1"


@dataclass
class PanelPreviewSpec:
    dataset_slug: str
    preview_track: str
    cohort_rule: str
    alignment_mode: str
    index_mode: str
    frequency: str
    selected_entity_count: int
    preview_length: int
    min_non_missing_length: int
    max_non_missing_length: int
    estimated_point_count: int
    recommended_horizon_steps: int
    recommended_context_steps: int
    recommended_stride_steps: int
    materialization_mode: str
    boundary: str
    source_path: str
    cohort_manifest_path: str


@dataclass
class PanelEntitySplit:
    dataset_slug: str
    entity_id: str
    alignment_mode: str
    context_length: int
    horizon: int
    stride: int
    train_history: np.ndarray
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def preview_lock_manifest_path() -> Path:
    return PREVIEW_LOCK_DIR / "panel_preview_lock_manifest.csv"


def preview_cohort_path(dataset_slug: str) -> Path:
    return PREVIEW_LOCK_DIR / f"{dataset_slug}_preview_cohort.csv"


def preview_execution_manifest_path() -> Path:
    return PREVIEW_EXEC_DIR / "panel_preview_execution_manifest.csv"


def _preview_tsf_path(dataset_slug: str) -> Path:
    unpacked = candidate_local_paths(dataset_slug)["unpacked"]
    tsf_files = sorted(unpacked.glob("*.tsf"))
    if not tsf_files:
        raise FileNotFoundError(f"No TSF file found for preview dataset '{dataset_slug}' under {unpacked}")
    return tsf_files[0]


def load_preview_locks() -> pd.DataFrame:
    path = preview_lock_manifest_path()
    if not path.exists():
        raise FileNotFoundError(f"Preview lock manifest is missing: {path}")
    return pd.read_csv(path)


def load_preview_execution_manifest() -> pd.DataFrame:
    path = preview_execution_manifest_path()
    if not path.exists():
        raise FileNotFoundError(f"Preview execution manifest is missing: {path}")
    return pd.read_csv(path)


def load_preview_lock(dataset_slug: str) -> dict[str, object]:
    locks = load_preview_locks()
    match = locks[locks["dataset_slug"] == dataset_slug]
    if match.empty:
        raise KeyError(f"No preview lock found for '{dataset_slug}'")
    return match.iloc[0].to_dict()


def load_preview_execution_row(dataset_slug: str) -> dict[str, object]:
    manifest = load_preview_execution_manifest()
    match = manifest[manifest["dataset_slug"] == dataset_slug]
    if match.empty:
        raise KeyError(f"No preview execution row found for '{dataset_slug}'")
    return match.iloc[0].to_dict()


def load_preview_cohort(dataset_slug: str) -> pd.DataFrame:
    path = preview_cohort_path(dataset_slug)
    if not path.exists():
        raise FileNotFoundError(f"Preview cohort file is missing: {path}")
    return pd.read_csv(path)


def load_materialized_preview_frame(dataset_slug: str) -> pd.DataFrame:
    row = load_preview_execution_row(dataset_slug)
    def _normalize_path_token(value: object) -> str:
        if value is None:
            return ""
        if isinstance(value, float) and pd.isna(value):
            return ""
        token = str(value).strip()
        if token.lower() == "nan":
            return ""
        return token

    full_path = _normalize_path_token(row.get("materialized_asset_path", ""))
    snapshot_path = _normalize_path_token(row.get("snapshot_asset_path", ""))
    path_token = full_path or snapshot_path
    if not path_token:
        raise FileNotFoundError(f"No materialized preview asset found for '{dataset_slug}'")
    path = ROOT / path_token
    if not path.exists():
        raise FileNotFoundError(f"Materialized preview asset is missing on disk: {path}")
    return pd.read_csv(path, index_col=0)


def resolve_preview_dataset(dataset_slug: str) -> TSFDataset:
    return parse_tsf_file(_preview_tsf_path(dataset_slug))


def _recommended_horizon_steps(frequency: str) -> int:
    mapping = {
        "hourly": 24,
        "half_hourly": 48,
        "daily": 14,
        "weekly": 8,
        "monthly": 12,
    }
    return mapping.get(frequency, 24)


def _recommended_context_steps(frequency: str) -> int:
    return _recommended_horizon_steps(frequency) * 2


def _alignment_mode(cohort_rule: str) -> tuple[str, str]:
    if cohort_rule == "all_entities_aligned":
        return "timestamp_aligned", "timestamp"
    if cohort_rule.startswith("end_aligned"):
        return "end_aligned", "relative_step_from_end"
    raise ValueError(f"Unsupported preview cohort rule: {cohort_rule}")


def _selected_series(dataset: TSFDataset, cohort: pd.DataFrame) -> list[TSFSeries]:
    keep = set(cohort["series_name"].astype(str).tolist())
    selected = [series for series in dataset.series if series.series_name in keep]
    if not selected:
        raise ValueError(f"Preview cohort for '{dataset.source_path}' did not match any TSF series")
    return selected


def build_panel_preview_spec(
    dataset_slug: str,
    full_materialization_limit_points: int = 20_000_000,
    dataset: TSFDataset | None = None,
    cohort: pd.DataFrame | None = None,
) -> PanelPreviewSpec:
    lock = load_preview_lock(dataset_slug)
    if str(lock["panel_preview_status"]) != "ready":
        raise ValueError(f"Preview dataset '{dataset_slug}' is not preview-ready")
    cohort = load_preview_cohort(dataset_slug) if cohort is None else cohort.copy()
    dataset = resolve_preview_dataset(dataset_slug) if dataset is None else dataset
    selected = _selected_series(dataset, cohort)
    raw_lengths = np.array([len(series.values) for series in selected], dtype=int)
    non_missing_lengths = np.array([series.non_missing_length for series in selected], dtype=int)
    preview_length = int(raw_lengths.min())
    selected_entity_count = int(len(selected))
    estimated_points = int(preview_length * selected_entity_count)
    alignment_mode, index_mode = _alignment_mode(str(lock["cohort_rule"]))
    materialization_mode = (
        "full_panel_csv_gz"
        if alignment_mode == "timestamp_aligned" and estimated_points <= full_materialization_limit_points
        else "entity_manifest_plus_snapshot"
    )
    frequency = str(dataset.frequency)
    return PanelPreviewSpec(
        dataset_slug=dataset_slug,
        preview_track=str(lock["preview_track"]),
        cohort_rule=str(lock["cohort_rule"]),
        alignment_mode=alignment_mode,
        index_mode=index_mode,
        frequency=frequency,
        selected_entity_count=selected_entity_count,
        preview_length=preview_length,
        min_non_missing_length=int(non_missing_lengths.min()),
        max_non_missing_length=int(non_missing_lengths.max()),
        estimated_point_count=estimated_points,
        recommended_horizon_steps=_recommended_horizon_steps(frequency),
        recommended_context_steps=_recommended_context_steps(frequency),
        recommended_stride_steps=_recommended_horizon_steps(frequency),
        materialization_mode=materialization_mode,
        boundary=str(lock["preview_boundary"]),
        source_path=str(dataset.source_path.relative_to(ROOT)),
        cohort_manifest_path=str(preview_cohort_path(dataset_slug).relative_to(ROOT)),
    )


def _tail_values(series: TSFSeries, length: int) -> np.ndarray:
    return np.asarray(series.values[-length:], dtype=float)


def _absolute_tail_timestamps(series: TSFSeries, total_length: int, preview_length: int, frequency: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    if series.start_timestamp is None:
        raise ValueError(f"Series '{series.series_name}' is missing a start timestamp")
    step = timestamp_step_for_frequency(frequency)
    preview_start_offset = total_length - preview_length
    offset = pd.tseries.frequencies.to_offset(step)
    preview_start = pd.Timestamp(series.start_timestamp + offset * preview_start_offset)
    preview_end = pd.Timestamp(series.start_timestamp + offset * (total_length - 1))
    return preview_start, preview_end


def build_entity_manifest(
    dataset_slug: str,
    spec: PanelPreviewSpec | None = None,
    dataset: TSFDataset | None = None,
    cohort: pd.DataFrame | None = None,
) -> pd.DataFrame:
    cohort = load_preview_cohort(dataset_slug) if cohort is None else cohort.copy()
    dataset = resolve_preview_dataset(dataset_slug) if dataset is None else dataset
    spec = build_panel_preview_spec(dataset_slug, dataset=dataset, cohort=cohort) if spec is None else spec
    series_lookup = {series.series_name: series for series in dataset.series}
    rows: list[dict[str, object]] = []
    for _, raw in cohort.sort_values(["start_timestamp", "series_name"]).iterrows():
        series = series_lookup[str(raw["series_name"])]
        raw_length = len(series.values)
        preview_start, preview_end = _absolute_tail_timestamps(series, raw_length, spec.preview_length, dataset.frequency)
        rows.append(
            {
                "dataset_slug": dataset_slug,
                "series_name": series.series_name,
                "start_timestamp": str(series.start_timestamp) if series.start_timestamp is not None else "",
                "raw_length": raw_length,
                "non_missing_length": series.non_missing_length,
                "missing_count": series.missing_count,
                "preview_alignment_mode": spec.alignment_mode,
                "preview_index_mode": spec.index_mode,
                "preview_window_length": spec.preview_length,
                "preview_window_start_offset": raw_length - spec.preview_length,
                "preview_window_start_timestamp": str(preview_start),
                "preview_window_end_timestamp": str(preview_end),
            }
        )
    return pd.DataFrame(rows)


def build_panel_frame(
    dataset_slug: str,
    entity_limit: int | None = None,
    step_limit: int | None = None,
    spec: PanelPreviewSpec | None = None,
    dataset: TSFDataset | None = None,
    cohort: pd.DataFrame | None = None,
) -> pd.DataFrame:
    cohort = load_preview_cohort(dataset_slug) if cohort is None else cohort.copy()
    dataset = resolve_preview_dataset(dataset_slug) if dataset is None else dataset
    spec = build_panel_preview_spec(dataset_slug, dataset=dataset, cohort=cohort) if spec is None else spec
    cohort = cohort.sort_values(["start_timestamp", "series_name"]).reset_index(drop=True)
    if entity_limit is not None:
        cohort = cohort.head(entity_limit).copy()
    selected = _selected_series(dataset, cohort)
    series_lookup = {series.series_name: series for series in selected}
    window_length = spec.preview_length if step_limit is None else min(spec.preview_length, int(step_limit))
    if window_length <= 0:
        raise ValueError(f"Invalid preview window length for '{dataset_slug}': {window_length}")

    data: dict[str, np.ndarray] = {}
    for name in cohort["series_name"].astype(str):
        data[name] = _tail_values(series_lookup[name], window_length)

    if spec.index_mode == "timestamp":
        first_series = series_lookup[str(cohort.iloc[0]["series_name"])]
        preview_start, _ = _absolute_tail_timestamps(first_series, len(first_series.values), window_length, dataset.frequency)
        index = pd.date_range(start=preview_start, periods=window_length, freq=timestamp_step_for_frequency(dataset.frequency))
        frame = pd.DataFrame(data, index=index)
        frame.index.name = "timestamp"
        return frame

    index = pd.Index(np.arange(-window_length + 1, 1), name="relative_step_from_end")
    return pd.DataFrame(data, index=index)


def write_preview_spec(path: str | Path, spec: PanelPreviewSpec) -> None:
    write_json(path, asdict(spec))


def _make_windows_1d(series: np.ndarray, context_length: int, horizon: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    upper = len(series) - context_length - horizon + 1
    for start in range(0, max(0, upper), max(1, stride)):
        x = series[start : start + context_length]
        y = series[start + context_length : start + context_length + horizon]
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            continue
        xs.append(x.astype(float))
        ys.append(y.astype(float))
    if not xs:
        raise ValueError("No finite windows available for panel preview entity")
    return np.stack(xs), np.stack(ys)


def build_panel_entity_splits(
    dataset_slug: str,
    max_test_windows_per_entity: int = 8,
    min_train_windows_per_entity: int = 16,
) -> list[PanelEntitySplit]:
    spec = build_panel_preview_spec(dataset_slug)
    frame = load_materialized_preview_frame(dataset_slug)
    splits: list[PanelEntitySplit] = []
    for entity_id in frame.columns.astype(str):
        series = pd.to_numeric(frame[entity_id], errors="coerce").to_numpy(dtype=float)
        X_all, y_all = _make_windows_1d(
            series,
            context_length=spec.recommended_context_steps,
            horizon=spec.recommended_horizon_steps,
            stride=spec.recommended_stride_steps,
        )
        total_windows = X_all.shape[0]
        test_windows = min(max_test_windows_per_entity, max(1, total_windows // 4))
        train_windows = total_windows - test_windows
        if train_windows < min_train_windows_per_entity:
            continue
        first_test_idx = train_windows
        train_cutoff = first_test_idx * spec.recommended_stride_steps + spec.recommended_context_steps
        train_history = series[:train_cutoff]
        splits.append(
            PanelEntitySplit(
                dataset_slug=dataset_slug,
                entity_id=entity_id,
                alignment_mode=spec.alignment_mode,
                context_length=spec.recommended_context_steps,
                horizon=spec.recommended_horizon_steps,
                stride=spec.recommended_stride_steps,
                train_history=train_history.astype(float),
                X_train=X_all[:train_windows],
                y_train=y_all[:train_windows],
                X_test=X_all[train_windows:],
                y_test=y_all[train_windows:],
            )
        )
    if not splits:
        raise ValueError(f"No valid panel entity splits built for '{dataset_slug}'")
    return splits
