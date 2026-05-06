# Claim Context for the Released Source Tables

This note summarizes how the compact source tables support the manuscript-level
claims. It is reviewer-facing context only; the numeric anchors remain in the
CSV files in this directory.

## Main Conclusions

The released direct-result tables support six cautious claims:

1. No single model dominates every dataset in the real forecasting panel.
2. After fixing the scaling regime, `MAE` and `ASTROLABE-Full` often select
   different winners, so the evaluation view can change the paper conclusion.
3. `ASTROLABE-Full` is closer to the internal proxy utility construct than the
   legacy pointwise score.
4. `PatchTST` is sensitive to normalization, with the direction changing by
   dataset: it improves on `traffic` and weakens on `weather`.
5. `TimesFM` clearly improves over the current best real-panel configuration on
   `traffic` and `weather`, but not across all datasets.
6. The strongest loss-audit evidence is on `weather`, where the best mean loss
   for `PatchTST` is closer to `first_diff_mae` than to `mse`.

## Real-Panel Result

Under `oracle_global`, the `ASTROLABE-Full` and `MAE` winners disagree in `5/6`
datasets. Under `train_frozen`, they disagree in `4/6` datasets.

`ASTROLABE-Full` winners:

- `electricity`: `patchtst`
- `etth1`: `dlinear`
- `ettm1`: `ridge`
- `exchange`: `patchtst`
- `traffic`: `patchtst`
- `weather`: `dlinear`

The `MAE` view continues to favor simple baselines in several cells, including
`etth1`, `ettm1`, and `weather`; it also selects `ridge` on `traffic` and
`dlinear` on `exchange`.

## Metric Alignment

Across the clean core blocks (`real`, `modern`, `loss`, and synthetic direct
validation), the proxy correlations are:

```text
legacy_point_score: 0.5595
astrolabe_min:      0.8141
astrolabe_full:     0.8954
```

Restricted to the `real + modern` slice, the same ordering remains:

```text
legacy_point_score: 0.2912
astrolabe_min:      0.5845
astrolabe_full:     0.7424
```

The real-panel rank-flip summary also shows the largest average rank difference
for `legacy_pointwise` versus the proxy utility construct, while
`ASTROLABE-Full` is closer to the proxy ranking.

## Normalization Sensitivity

`PatchTST` shows the clearest sign-changing sensitivity:

```text
dataset   model    astrolabe_full_delta  proxy_utility_score_delta
traffic   patchtst              0.050328                   0.082806
weather   patchtst             -0.041680                  -0.067691
exchange  dlinear               0.028381                   0.050994
ettm1     patchtst              0.013649                   0.002994
etth1     patchtst             -0.009621                  -0.031625
```

This supports a restrained preprocessing claim: normalization choices can alter
model conclusions, and the effect is strongest for `PatchTST` in the released
panel.

## TimesFM Sanity Slice

The source tables support a limited statement. `TimesFM` improves over the
current best real-panel configuration on `traffic` and `weather`, while
`electricity` and `etth1` remain stronger under the traditional or lightweight
models represented in the real panel.

```text
dataset      delta_astrolabe_vs_best_real  delta_mae_vs_best_real
electricity                     -0.020592                8.822371
etth1                           -0.028743                0.324014
traffic                          0.030833               -0.000887
weather                          0.064898               -0.470186
```

## Loss Audit

The strongest seed-mean loss-audit evidence is on `weather`:

```text
dataset  model     loss                      delta_astrolabe_full_vs_mse
weather  patchtst  first_diff_mae                                   0.258088
weather  dlinear   hybrid_extreme_sensitive                         0.099583
ettm1    patchtst  hybrid_balanced                                  0.024598
```

The cautious manuscript framing should emphasize that derivative-aware or
extreme-sensitive losses can improve the audit view in specific regimes, rather
than claiming a universal best training loss.

## Synthetic Evidence

The synthetic direct-validation summary supports the benchmark mechanism:

```text
mean corr(astrolabe_full, proxy_utility):       0.9180
mean corr(legacy_point_score, proxy_utility):   0.8727
mean |astrolabe - proxy|:                       0.0756
mean |legacy - proxy|:                          0.1915
```

The strongest equal-score counterexamples are concentrated under `pearson_r`
anchors, which is consistent with the claim that a single correlation metric can
tie predictions that differ structurally in trend, peak, or volatility behavior.
