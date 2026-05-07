from __future__ import annotations

from pathlib import Path


DEFAULT_DATA_ROOT = Path("data/raw")
DEFAULT_ARTIFACT_ROOT = Path("artifacts")
DEFAULT_CONTEXT_LENGTH = 48
DEFAULT_TEST_SIZE = 128
DEFAULT_TEST_STRIDE = 24

DATASET_DEFAULTS = {
    "etth1": {"canonical_horizon": 24, "small_horizon": 12, "seasonality": 24, "context_length": 48, "test_size": 128},
    "etth2": {"canonical_horizon": 24, "small_horizon": 12, "seasonality": 24, "context_length": 48, "test_size": 128},
    "ettm1": {"canonical_horizon": 24, "small_horizon": 12, "seasonality": 24, "context_length": 48, "test_size": 128},
    "ettm2": {"canonical_horizon": 24, "small_horizon": 12, "seasonality": 24, "context_length": 48, "test_size": 128},
    "weather": {"canonical_horizon": 24, "small_horizon": 12, "seasonality": 24, "context_length": 48, "test_size": 128},
    "electricity": {"canonical_horizon": 24, "small_horizon": 12, "seasonality": 24, "context_length": 48, "test_size": 128},
    "traffic": {"canonical_horizon": 24, "small_horizon": 12, "seasonality": 24, "context_length": 48, "test_size": 128},
    "exchange": {"canonical_horizon": 12, "small_horizon": 6, "seasonality": 7, "context_length": 48, "test_size": 128},
    "pedestrian_counts": {"canonical_horizon": 24, "small_horizon": 12, "seasonality": 24, "context_length": 48, "test_size": 128},
    "pedestrian_counts_hourly": {"canonical_horizon": 24, "small_horizon": 12, "seasonality": 24, "context_length": 48, "test_size": 128},
    "smart_meters": {"canonical_horizon": 24, "small_horizon": 12, "seasonality": 24, "context_length": 48, "test_size": 128},
    "electricity_hourly": {"canonical_horizon": 24, "small_horizon": 12, "seasonality": 24, "context_length": 48, "test_size": 128},
    "san_francisco_traffic_hourly": {"canonical_horizon": 24, "small_horizon": 12, "seasonality": 24, "context_length": 48, "test_size": 128},
    "london_smart_meters_without_missing": {"canonical_horizon": 48, "small_horizon": 24, "seasonality": 48, "context_length": 96, "test_size": 256},
    "london_smart_meters_with_missing": {"canonical_horizon": 48, "small_horizon": 24, "seasonality": 48, "context_length": 96, "test_size": 256},
    "covid_deaths_daily": {"canonical_horizon": 24, "small_horizon": 12, "seasonality": 7, "context_length": 48, "test_size": 64},
    "hospital_monthly": {"canonical_horizon": 12, "small_horizon": 6, "seasonality": 12, "context_length": 24, "test_size": 24},
    "dominick_sales": {"canonical_horizon": 12, "small_horizon": 6, "seasonality": 7, "context_length": 24, "test_size": 24},
    "dominick_weekly": {"canonical_horizon": 12, "small_horizon": 6, "seasonality": 7, "context_length": 24, "test_size": 24},
}


def normalize_dataset_name(name: str) -> str:
    return name.strip().lower().replace("-", "_")


def dataset_config(dataset: str) -> dict[str, int]:
    key = normalize_dataset_name(dataset)
    return DATASET_DEFAULTS.get(
        key,
        {
            "canonical_horizon": 24,
            "small_horizon": 12,
            "seasonality": 24,
            "context_length": DEFAULT_CONTEXT_LENGTH,
            "test_size": DEFAULT_TEST_SIZE,
        },
    )


def resolve_horizon(horizon: str | int, dataset: str) -> int:
    if isinstance(horizon, int):
        return horizon
    if str(horizon).isdigit():
        return int(horizon)
    cfg = dataset_config(dataset)
    if horizon == "canonical":
        return cfg["canonical_horizon"]
    if horizon == "demand_aligned_small":
        return cfg["small_horizon"]
    raise ValueError(f"Unknown horizon specifier: {horizon}")


def seasonality_for(dataset: str) -> int:
    return dataset_config(dataset)["seasonality"]


def default_context_length_for(dataset: str) -> int:
    return dataset_config(dataset)["context_length"]


def default_test_size_for(dataset: str) -> int:
    return dataset_config(dataset)["test_size"]
