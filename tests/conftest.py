from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest


DATASETS = ["etth1", "ettm1", "weather", "electricity", "traffic", "exchange"]
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture()
def toy_data_root(tmp_path: Path) -> Path:
    data_root = tmp_path / "data" / "raw"
    data_root.mkdir(parents=True, exist_ok=True)
    length = 320
    base = np.linspace(0.0, 12.0, num=length)
    for idx, name in enumerate(DATASETS):
        signal = np.sin(base + idx * 0.3) + 0.1 * idx + np.linspace(0.0, 0.8, num=length)
        frame = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=length, freq="h"),
                "target": signal,
            }
        )
        frame.to_csv(data_root / f"{name}.csv", index=False)
    return data_root
