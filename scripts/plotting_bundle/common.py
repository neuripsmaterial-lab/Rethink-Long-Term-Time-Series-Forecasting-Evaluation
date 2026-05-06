
from __future__ import annotations
import re
from io import StringIO
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTFIG = ROOT / "outputs" / "figures"
OUTTAB = ROOT / "outputs" / "tables"

MODEL_COLORS = {
    "naive": "#7f7f7f",
    "seasonal_naive": "#bcbd22",
    "ridge": "#1f77b4",
    "dlinear": "#ff7f0e",
    "patchtst": "#2ca02c",
    "timesfm": "#d62728",
}

VIEW_COLORS = {
    "MAE": "#7f7f7f",
    "legacy_pointwise": "#1f77b4",
    "ASTROLABE-Min": "#ff7f0e",
    "ASTROLABE-Full": "#2ca02c",
    "utility": "#d62728",
}

MODEL_LABELS = {
    "naive": "Naive",
    "seasonal_naive": "Seasonal\nnaive",
    "ridge": "Ridge",
    "dlinear": "DLinear",
    "patchtst": "PatchTST",
    "timesfm": "TimesFM",
}

DATASET_LABELS = {
    "electricity": "Electricity",
    "etth1": "ETTh1",
    "ettm1": "ETTm1",
    "exchange": "Exchange",
    "traffic": "Traffic",
    "weather": "Weather",
    "smooth_seasonal": "Smooth seasonal",
    "trend_dominant": "Trend dominant",
    "intermittent": "Intermittent",
    "regime_break": "Regime break",
    "bursty_event_heavy": "Bursty event-heavy",
    "heteroskedastic": "Heteroskedastic",
}

SCALING_LABELS = {
    "oracle_global": "OG",
    "train_frozen": "TF",
}

LOSS_LABELS = {
    "mse": "MSE",
    "mae": "MAE",
    "huber": "Huber",
    "first_diff_mae": "First-diff MAE",
    "hybrid_balanced": "Hybrid balanced",
    "hybrid_extreme_sensitive": "Hybrid extreme",
}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "semibold",
        "axes.labelsize": 10,
        "figure.titlesize": 16,
        "figure.titleweight": "semibold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 1.0,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "grid.color": "#d9d9d9",
        "grid.linewidth": 0.8,
        "grid.alpha": 0.8,
    }
)


def label_panel(ax, label: str) -> None:
    ax.text(
        -0.14,
        1.07,
        label,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        va="top",
        ha="left",
    )


def soften_axes(ax, grid_axis: str = "y") -> None:
    ax.grid(axis=grid_axis, linestyle="-", linewidth=0.8, alpha=0.4)
    ax.set_axisbelow(True)


def dataset_label(name: str) -> str:
    return DATASET_LABELS.get(name, str(name))


def scaling_label(name: str) -> str:
    return SCALING_LABELS.get(name, str(name))


def model_label(name: str) -> str:
    return MODEL_LABELS.get(name, str(name))


def loss_label(name: str) -> str:
    return LOSS_LABELS.get(name, str(name))

def save_multi(fig, basename: str) -> None:
    OUTFIG.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUTFIG / f"{basename}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)

def load_real() -> pd.DataFrame:
    return pd.read_csv(DATA / "02_real_audit_clean.csv")

def load_disagreement() -> pd.DataFrame:
    return pd.read_csv(DATA / "03_real_metric_disagreement.csv")

def load_near_ties() -> pd.DataFrame:
    return pd.read_csv(DATA / "04_real_near_tie_pairs.csv")

def load_norm() -> pd.DataFrame:
    return pd.read_csv(DATA / "05_normalization_sensitivity.csv")

def load_modern() -> pd.DataFrame:
    return pd.read_csv(DATA / "06_modern_sanity_vs_real_best.csv")

def load_loss_seed() -> pd.DataFrame:
    return pd.read_csv(DATA / "07_loss_audit_seed_mean.csv")

def load_loss_best() -> pd.DataFrame:
    return pd.read_csv(DATA / "08_loss_best_vs_mse.csv")

def get_winner_summary(real: pd.DataFrame | None = None) -> pd.DataFrame:
    if real is None:
        real = load_real()
    views = {
        "MAE": ("mae", False),
        "legacy_pointwise": ("legacy_point_score", True),
        "ASTROLABE-Min": ("astrolabe_min", True),
        "ASTROLABE-Full": ("astrolabe_full", True),
        "utility": ("proxy_utility_score", True),
    }
    rows = []
    for (dataset, scaling), g in real.groupby(["dataset", "scaling"], sort=True):
        row = {"dataset": dataset, "scaling": scaling, "horizon": int(g["horizon"].iloc[0])}
        for name, (col, higher) in views.items():
            idx = g[col].idxmax() if higher else g[col].idxmin()
            row[name] = g.loc[idx, "model"]
        rows.append(row)
    return pd.DataFrame(rows)

def rank_stats(real: pd.DataFrame | None = None):
    if real is None:
        real = load_real()
    views = [
        ("legacy_pointwise", "legacy_point_score", True),
        ("ASTROLABE-Min", "astrolabe_min", True),
        ("ASTROLABE-Full", "astrolabe_full", True),
        ("utility", "proxy_utility_score", True),
        ("MAE", "mae", False),
    ]
    pair_rows = []
    for left_name, left_col, left_higher in views:
        for right_name, right_col, right_higher in views:
            diffs = []
            cors = []
            for _, g in real.groupby(["dataset", "scaling"], sort=True):
                lr = g[left_col].rank(ascending=not left_higher, method="average")
                rr = g[right_col].rank(ascending=not right_higher, method="average")
                diffs.extend((lr - rr).abs().to_list())
                cors.append(np.corrcoef(lr, rr)[0, 1])
            pair_rows.append(
                {
                    "left": left_name,
                    "right": right_name,
                    "mean_abs_rank_diff": float(np.mean(diffs)),
                    "mean_rank_corr": float(np.mean(cors)),
                }
            )
    return pd.DataFrame(pair_rows)

def augment_near_ties(near: pd.DataFrame | None = None, real: pd.DataFrame | None = None) -> pd.DataFrame:
    if near is None:
        near = load_near_ties()
    if real is None:
        real = load_real()
    near = near.copy()
    metrics = [
        ("astrolabe_full", True),
        ("proxy_utility_score", True),
        ("legacy_point_score", True),
        ("mae", False),
    ]
    for metric, higher in metrics:
        left = near[["dataset", "scaling", "model_left"]].merge(
            real[["dataset", "scaling", "model", metric]],
            left_on=["dataset", "scaling", "model_left"],
            right_on=["dataset", "scaling", "model"],
            how="left",
        ).rename(columns={metric: f"left_{metric}"}).drop(columns=["model"])
        right = near[["dataset", "scaling", "model_right"]].merge(
            real[["dataset", "scaling", "model", metric]],
            left_on=["dataset", "scaling", "model_right"],
            right_on=["dataset", "scaling", "model"],
            how="left",
        ).rename(columns={metric: f"right_{metric}"}).drop(columns=["model"])
        near = near.join(left[f"left_{metric}"]).join(right[f"right_{metric}"])
        if higher:
            near[f"{metric}_margin_signed"] = near[f"left_{metric}"] - near[f"right_{metric}"]
        else:
            near[f"{metric}_margin_signed"] = near[f"right_{metric}"] - near[f"left_{metric}"]
    return near

def build_table1(real: pd.DataFrame | None = None) -> pd.DataFrame:
    if real is None:
        real = load_real()
    winners = get_winner_summary(real)
    ranks = rank_stats(real)
    rows = []
    for view in ["MAE", "legacy_pointwise", "ASTROLABE-Min", "ASTROLABE-Full"]:
        rows.append(
            {
                "view": view,
                "winner_matches_current_utility": int((winners[view] == winners["utility"]).sum()),
                "winner_disagrees_with_MAE": int((winners[view] != winners["MAE"]).sum()),
                "mean_rank_corr_with_utility": float(ranks.query("left == @view and right == 'utility'")["mean_rank_corr"].iloc[0]),
                "mean_abs_rank_diff_to_utility": float(ranks.query("left == @view and right == 'utility'")["mean_abs_rank_diff"].iloc[0]),
            }
        )
    return pd.DataFrame(rows)

def build_table2(near_aug: pd.DataFrame | None = None) -> pd.DataFrame:
    if near_aug is None:
        near_aug = augment_near_ties()
    rows = []
    for anchor in ["mae", "legacy_point_score"]:
        sub = near_aug[near_aug["anchor_metric"] == anchor].copy()
        anchor_margin_col = "mae_margin_signed" if anchor == "mae" else "legacy_point_score_margin_signed"
        util_sign = np.sign(sub["proxy_utility_score_margin_signed"])
        ast_sign = np.sign(sub["astrolabe_full_margin_signed"])
        anchor_sign = np.sign(sub[anchor_margin_col])
        rows.append(
            {
                "anchor_view": anchor,
                "n_pairs": int(len(sub)),
                "n_astrolabe_utility_concordant": int(((ast_sign == util_sign) & (util_sign != 0)).sum()),
                "n_anchor_utility_concordant": int(((anchor_sign == util_sign) & (util_sign != 0)).sum()),
                "median_abs_astrolabe_margin": float(sub["astrolabe_full_margin_signed"].abs().median()),
                "median_abs_anchor_margin": float(sub[anchor_margin_col].abs().median()),
            }
        )
    return pd.DataFrame(rows)

def build_table3(norm: pd.DataFrame | None = None) -> pd.DataFrame:
    if norm is None:
        norm = load_norm()
    cols = [
        "dataset", "model",
        "astrolabe_full_train_frozen", "astrolabe_full_oracle_global",
        "astrolabe_full_delta", "proxy_utility_score_delta",
    ]
    return norm[cols].sort_values(["dataset", "model"]).reset_index(drop=True)

def build_table4(loss_best: pd.DataFrame | None = None) -> pd.DataFrame:
    if loss_best is None:
        loss_best = load_loss_best()
    cols = [
        "dataset", "model", "loss", "astrolabe_full_mean", "mse_astrolabe_full_mean",
        "delta_astrolabe_full_vs_mse", "mae_mean", "mse_mae_mean", "delta_mae_vs_mse",
    ]
    return loss_best[cols].sort_values(["dataset", "model"]).reset_index(drop=True)

def build_table5(modern: pd.DataFrame | None = None) -> pd.DataFrame:
    if modern is None:
        modern = load_modern()
    return modern.sort_values("dataset").reset_index(drop=True)

def export_table(df: pd.DataFrame, stem: str) -> None:
    OUTTAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTTAB / f"{stem}.csv", index=False)
    df.to_markdown(OUTTAB / f"{stem}.md", index=False)
    latex = df.to_latex(index=False, float_format=lambda x: f"{x:.4f}" if isinstance(x, (float, np.floating)) else str(x))
    (OUTTAB / f"{stem}.tex").write_text(latex, encoding="utf-8")

def draw_round_box(ax, xy, width, height, text, fc="#f5f5f5", ec="#444444", fontsize=10, radius=0.05):
    x, y = xy
    patch = FancyBboxPatch((x, y), width, height, boxstyle=f"round,pad=0.02,rounding_size={radius}",
                           linewidth=1.2, edgecolor=ec, facecolor=fc)
    ax.add_patch(patch)
    ax.text(x + width/2, y + height/2, text, ha="center", va="center", fontsize=fontsize)

def draw_arrow(ax, start, end, color="#444444"):
    arr = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, linewidth=1.2, color=color)
    ax.add_patch(arr)


def parse_distortion_label(label: str) -> tuple[str, float]:
    distortion, severity = label.split("@")
    return distortion, float(severity)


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


def _error_score(value: float) -> float:
    return 1.0 / (1.0 + max(0.0, value))


def _signed_score(value: float) -> float:
    return max(0.0, min(1.0, 0.5 * (value + 1.0)))


def compute_metrics_for_pair(y_true: np.ndarray, y_pred: np.ndarray, train_history: np.ndarray | None = None) -> dict[str, float]:
    history = np.asarray(train_history if train_history is not None else y_true, dtype=float)
    metric_mae = float(np.mean(np.abs(y_true - y_pred)))
    metric_rmse = float(np.sqrt(np.mean(np.square(y_true - y_pred))))
    denom = np.mean(np.abs(np.diff(history))) if len(history) > 1 else metric_mae
    if not np.isfinite(denom) or denom <= 1e-8:
        denom = 1.0
    metric_mase = metric_mae / denom
    metric_corr = 0.0
    if np.std(y_true) > 1e-8 and np.std(y_pred) > 1e-8:
        metric_corr = float(np.corrcoef(y_true, y_pred)[0, 1])
    true_diff = np.sign(np.diff(y_true))
    pred_diff = np.sign(np.diff(y_pred))
    metric_trend = float(np.mean(true_diff == pred_diff)) if len(y_true) > 1 else 1.0
    threshold = np.quantile(y_true, 0.8)
    true_peak = y_true >= threshold
    pred_peak = y_pred >= threshold
    tp = float(np.logical_and(true_peak, pred_peak).sum())
    fp = float(np.logical_and(~true_peak, pred_peak).sum())
    fn = float(np.logical_and(true_peak, ~pred_peak).sum())
    metric_peak = 0.0
    if tp > 0.0:
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        metric_peak = float(2 * precision * recall / (precision + recall + 1e-8))
    std_true = float(np.std(y_true))
    std_pred = float(np.std(y_pred))
    if std_true <= 1e-8 and std_pred <= 1e-8:
        metric_vol = 1.0
    else:
        ratio = std_pred / max(std_true, 1e-8)
        metric_vol = float(1.0 / (1.0 + abs(ratio - 1.0)))
    return {
        "mae": metric_mae,
        "rmse": metric_rmse,
        "mase": metric_mase,
        "pearson_r": metric_corr,
        "proxy_utility_score": float(np.mean([metric_trend, metric_peak, metric_vol])),
        "legacy_point_score": float(np.mean([_error_score(metric_mae), _error_score(metric_rmse), _error_score(metric_mase)])),
        "astrolabe_full": float(
            np.mean(
                [
                    _error_score(metric_mae),
                    _error_score(metric_rmse),
                    _error_score(metric_mase),
                    _signed_score(metric_corr),
                    metric_trend,
                    metric_peak,
                    metric_vol,
                ]
            )
        ),
    }

def parse_synthetic_summary(md_path: Path | None = None):
    if md_path is None:
        md_path = DATA / "09_synthetic_evidence_zh.md"
    text = md_path.read_text(encoding="utf-8")
    metrics = {}
    for key, pattern in {
        "corr_ast": r"corr\(astrolabe_full, proxy_utility\)\s*=\s*([0-9.]+)",
        "corr_legacy": r"corr\(legacy_point_score, proxy_utility\)\s*=\s*([0-9.]+)",
        "gap_ast": r"\|astrolabe - proxy\|\s*=\s*([0-9.]+)",
        "gap_legacy": r"\|legacy - proxy\|\s*=\s*([0-9.]+)",
        "decline_ast": r"astrolabe_full.*下降量为 `([0-9.]+)`",
        "decline_legacy": r"legacy_point_score.*下降量为 `([0-9.]+)`",
        "decline_proxy": r"proxy_utility_score.*下降量为 `([0-9.]+)`",
    }.items():
        m = re.search(pattern, text)
        metrics[key] = float(m.group(1)) if m else np.nan

    code_blocks = re.findall(r"```text\n(.*?)```", text, re.S)
    regimes_df = None
    counter_df = None
    if len(code_blocks) >= 1:
        regimes_df = pd.read_fwf(StringIO(code_blocks[0]))
    if len(code_blocks) >= 2:
        counter_df = pd.read_fwf(StringIO(code_blocks[1]))
    return metrics, regimes_df, counter_df

def clean_dataset_order(vals):
    preferred = ["electricity","etth1","ettm1","exchange","traffic","weather"]
    present = [v for v in preferred if v in vals]
    extras = [v for v in vals if v not in preferred]
    return present + sorted(extras)
