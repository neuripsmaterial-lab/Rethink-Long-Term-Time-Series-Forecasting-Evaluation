# WS1 Metric Formalization

## Source implementation

The formulas below are aligned with the current implementation in [audit_loss_bench/metrics.py](audit_loss_bench/metrics.py).

## Primitive metrics

For a target trajectory `y_true`, prediction `y_pred`, and training history `h`:

- `MAE = mean(abs(y_true - y_pred))`
- `RMSE = sqrt(mean((y_true - y_pred)^2))`
- `MASE = MAE / mean(abs(diff(h)))`, with the denominator clipped to `1.0` if it is non-finite or near zero
- `pearson_r = corr(y_true, y_pred)`, with fallback `0.0` if either series is nearly constant
- `trend_direction_acc = mean(sign(diff(y_true)) == sign(diff(y_pred)))`
- `peak_f1 = F1(true_peak, pred_peak)`, where `true_peak` and `pred_peak` are defined by the `0.8` quantile threshold on `y_true`
- `volatility_similarity = 1 / (1 + abs(std(y_pred) / std(y_true) - 1))`, with fallback `1.0` if both standard deviations are near zero

## Normalized transforms

- `e_mae = 1 / (1 + MAE)`
- `e_rmse = 1 / (1 + RMSE)`
- `e_mase = 1 / (1 + MASE)`
- `c_r = clip((1 + pearson_r) / 2, 0, 1)`

## Composite views

- `legacy_point_score = mean(e_mae, e_rmse, e_mase)`
- `proxy_utility_construct = mean(trend_direction_acc, peak_f1, volatility_similarity)`
- `ASTROLABE-Min = mean(e_mae, e_rmse, c_r, trend_direction_acc)`
- `ASTROLABE-Full = mean(e_mae, e_rmse, e_mase, c_r, trend_direction_acc, peak_f1, volatility_similarity)`

## Interpretation notes

- `legacy_point_score` is a transformed pointwise-fidelity composite.
- `proxy_utility_construct` is not external downstream utility. It is an internal construct built from trend, peak, and volatility preservation.
- `ASTROLABE-Min` mixes transformed pointwise error with correlation and trend preservation.
- `ASTROLABE-Full` contains both pointwise and structural terms, including all three terms used by the current proxy utility construct.

## Implication for manuscript claims

Because `proxy_utility_construct` overlaps directly with `ASTROLABE-Full` through `trend_direction_acc`, `peak_f1`, and `volatility_similarity`, any current result comparing ASTROLABE-Full to the proxy construct should be described as **construct-level alignment evidence**, not as independent external utility validation.
