# Synthetic Evidence Summary

## Aggregate Means

- Mean `corr(astrolabe_full, proxy_utility) = 0.9180`
- Mean `corr(legacy_point_score, proxy_utility) = 0.8727`
- Mean drop in `astrolabe_full` from severity `0.25 -> 1.25`: `0.1044`
- Mean drop in `legacy_point_score`: `0.1513`
- Mean drop in `proxy_utility_score`: `0.0798`
- Mean `|astrolabe - proxy| = 0.0756`
- Mean `|legacy - proxy| = 0.1915`

Within the synthetic block, `ASTROLABE-Full` is closer to the proxy utility
construct than the legacy pointwise score, with a much smaller average gap.

## Regime And Distortion Cases Where Legacy Deviates From Proxy

```text
            regime distortion  corr_ast_proxy  corr_legacy_proxy  mean_abs_gap_ast_proxy  mean_abs_gap_legacy_proxy
      intermittent       bias   -1.552373e-15      -3.326514e-16                0.245595                   0.573056
    trend_dominant       bias    9.729920e-01       9.427699e-01                0.190466                   0.482035
   smooth_seasonal       bias    9.995285e-01       9.991253e-01                0.169311                   0.438613
      regime_break       bias    9.762020e-01       9.586144e-01                0.148874                   0.402862
   heteroskedastic       bias    9.996955e-01       9.994681e-01                0.146806                   0.385851
    trend_dominant        lag    9.867808e-01       9.682516e-01                0.127468                   0.304648
bursty_event_heavy       bias    9.532896e-01       9.283751e-01                0.098171                   0.295975
    trend_dominant      scale    9.985855e-01       9.966517e-01                0.106529                   0.285319
      intermittent        lag   -4.407799e-01      -4.988934e-01                0.155883                   0.255568
   smooth_seasonal        lag    9.944431e-01       9.836329e-01                0.087537                   0.227866
```

The largest discrepancies concentrate in `bias` distortions, especially for
`intermittent`, `trend_dominant`, and `smooth_seasonal` regimes. This supports
the paper's bounded mechanism claim: pointwise metrics can mix systematic
offsets with genuine trajectory-utility degradation.

## Equal-Score Counterexamples

```text
anchor_file             regime left_label right_label  anchor_diff  astrolabe_full_diff
  pearson_r bursty_event_heavy  bias@1.00  scale@0.25          0.0             0.316129
  pearson_r bursty_event_heavy  bias@0.75  scale@0.25          0.0             0.288046
  pearson_r bursty_event_heavy  bias@1.00  scale@0.50          0.0             0.286898
  pearson_r    smooth_seasonal  bias@1.25  scale@0.25          0.0             0.285363
  pearson_r    smooth_seasonal  bias@1.00  scale@0.25          0.0             0.260381
  pearson_r bursty_event_heavy  bias@0.75  scale@0.50          0.0             0.258815
  pearson_r       intermittent  bias@1.25  scale@0.50          0.0             0.249354
  pearson_r bursty_event_heavy  bias@0.50  scale@0.25          0.0             0.239155
  pearson_r bursty_event_heavy  bias@1.00  scale@1.00          0.0             0.238902
  pearson_r    smooth_seasonal  bias@1.25  scale@0.50          0.0             0.236943
  pearson_r       intermittent  bias@1.00  scale@0.50          0.0             0.232064
  pearson_r    smooth_seasonal  bias@0.75  scale@0.25          0.0             0.228478
```

Recommended manuscript or appendix phrasing:

> In the synthetic equal-score search, `pearson_r` can have
> `anchor_diff = 0` while `astrolabe_full_diff` reaches `0.3161`, showing that
> a single correlation view can assign the same score to structurally different
> forecasts.
