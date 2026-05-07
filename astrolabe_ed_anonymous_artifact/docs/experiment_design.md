# Experiment design summary

The experiments are designed to support a focused evaluation-audit claim:

> In long-horizon forecasting, benchmark conclusions can depend jointly on the evaluation view, preprocessing regime, and training loss. A benchmark should expose these dependencies directly rather than report only one headline score.

## Core real-data audit

The real-data panel uses six common long-horizon forecasting datasets:

- electricity
- ETTh1
- ETTm1
- exchange
- traffic
- weather

The compact panel is a univariate target-column slice. The current target
selection is recorded in `configs/datasets.yaml` and uses the `OT` column for
the six released compact-panel datasets. Model-including rerun scripts expose
`--target` for explicit overrides; otherwise the data loader warns before any
last-numeric-column fallback.

The core model panel is:

- naive
- seasonal naive
- ridge regression
- lightweight DLinear-style implementation
- small PatchTST-style implementation

The DLinear-style and PatchTST-style models are in-artifact implementations for
controlled protocol auditing. They should not be read as official
leaderboard-tuned baseline implementations.

Each available dataset/model cell is evaluated under two scaling regimes:

- `train_frozen`: normalization statistics computed from the training split.
- `oracle_global`: full-series global statistics, treated as an audited information-availability regime rather than a canonical deployment setting.

## Evaluation views

The audit compares:

- primitive pointwise errors: MAE, RMSE, MASE
- correlation: Pearson r
- trajectory/event primitives: trend-direction accuracy, peak F1, volatility similarity
- `legacy_point_score`
- `ASTROLABE-Min`
- `ASTROLABE-Full`
- a proxy utility construct used for post hoc construct-level comparison
- external downstream tasks based on exceedance alerts and turning-point recovery

## Local ambiguity analysis

Near ties are reconstructed from all model pairs within each `dataset x scaling x anchor` cell. The primary threshold is:

```text
abs(anchor gap) <= min(5% of within-cell anchor range, 25th percentile of pairwise anchor gaps)
```

The purpose is to test whether structured auditing changes decisions specifically where a pointwise anchor is nearly indifferent.

## Synthetic mechanism evidence

Synthetic regimes are used as controlled mechanism evidence. The synthetic experiments show how equal or near-equal single-anchor scores can mask trajectory differences such as lag, scale, bias, event capture, and volatility mismatch.

## Loss audit

The loss audit uses DLinear and PatchTST on Weather, ETTm1, and Exchange with six loss families:

- MSE
- MAE
- Huber
- first-difference MAE
- hybrid balanced
- hybrid extreme-sensitive

The loss audit supports the narrower claim that training loss can act as a hidden evaluation prior. It is not presented as a universal recommendation for one canonical loss.

## Modern-model sanity slice

TimesFM is included as a bounded modern-model sanity slice on a small set of datasets. It is not used as a full modern foundation-model leaderboard.

## Scope limits

The artifact supports an evaluation-audit paper. It does not claim to provide:

- a finished general-purpose forecasting benchmark platform
- a universal replacement metric
- deployment-level utility validation
- exhaustive modern-model coverage
- complete coverage of wide, hierarchical, exogenous, or irregular forecasting regimes
