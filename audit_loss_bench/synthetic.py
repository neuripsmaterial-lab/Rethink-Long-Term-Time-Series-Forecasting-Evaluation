from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


DISTORTIONS = [
    "bias",
    "scale",
    "lag",
    "smoothing",
    "peak_clipping",
    "noise_burst",
]


@dataclass
class SyntheticCase:
    regime: str
    distortion: str
    severity: float
    y_true: np.ndarray
    y_pred: np.ndarray


def generate_regime(regime: str, length: int = 256, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 8 * np.pi, num=length)
    if regime == "smooth_seasonal":
        return np.sin(t) + 0.2 * np.sin(0.5 * t)
    if regime == "trend_dominant":
        return np.linspace(-1.0, 2.0, num=length) + 0.2 * np.sin(0.75 * t)
    if regime == "bursty_event_heavy":
        base = 0.3 * np.sin(t)
        spikes = np.zeros(length)
        idx = rng.choice(length, size=max(8, length // 20), replace=False)
        spikes[idx] = rng.normal(2.5, 0.7, size=len(idx))
        return base + spikes
    if regime == "intermittent":
        series = np.zeros(length)
        idx = rng.choice(length, size=max(10, length // 16), replace=False)
        series[idx] = rng.uniform(0.8, 2.0, size=len(idx))
        return pd.Series(series).rolling(3, min_periods=1).mean().to_numpy()
    if regime == "heteroskedastic":
        sigma = np.linspace(0.05, 0.6, num=length)
        return np.sin(t) + rng.normal(0.0, sigma)
    if regime == "regime_break":
        half = length // 2
        first = np.sin(t[:half])
        second = 0.4 * np.sin(2.0 * t[half:]) + 1.0
        return np.concatenate([first, second])
    raise ValueError(f"Unsupported synthetic regime: {regime}")


def apply_distortion(y_true: np.ndarray, distortion: str, severity: float) -> np.ndarray:
    y = np.asarray(y_true, dtype=float).copy()
    if distortion == "bias":
        return y + severity
    if distortion == "scale":
        return y * (1.0 + 0.25 * severity)
    if distortion == "lag":
        steps = max(1, int(round(severity * 3)))
        return np.roll(y, steps)
    if distortion == "smoothing":
        width = max(2, int(round(2 + severity * 4)))
        return pd.Series(y).rolling(width, min_periods=1).mean().to_numpy()
    if distortion == "peak_clipping":
        clip = np.quantile(y, max(0.55, 0.95 - 0.1 * severity))
        return np.clip(y, np.min(y), clip)
    if distortion == "noise_burst":
        rng = np.random.default_rng(int(severity * 10_000) + len(y))
        scale = 0.15 + 0.25 * severity
        return y + rng.normal(0.0, scale, size=len(y))
    raise ValueError(f"Unsupported distortion: {distortion}")


def distortion_grid() -> list[tuple[str, float]]:
    severities = [0.25, 0.5, 0.75, 1.0, 1.25]
    return [(dist, sev) for dist in DISTORTIONS for sev in severities]
