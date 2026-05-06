# Synthetic 证据摘要

## 汇总均值

- 平均 `corr(astrolabe_full, proxy_utility) = 0.9180`
- 平均 `corr(legacy_point_score, proxy_utility) = 0.8727`
- 平均 `astrolabe_full` 从 severity `0.25 -> 1.25` 的下降量为 `0.1044`
- 平均 `legacy_point_score` 的下降量为 `0.1513`
- 平均 `proxy_utility_score` 的下降量为 `0.0798`
- 平均 `|astrolabe - proxy| = 0.0756`
- 平均 `|legacy - proxy| = 0.1915`

这说明 synthetic block 里，`ASTROLABE-Full` 整体上比 legacy pointwise 更贴近 proxy utility，且 gap 小很多。

## legacy 最容易偏离 proxy 的 regime / distortion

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

最显著的问题集中在 `bias` 扭曲，尤其是 `intermittent`、`trend_dominant` 和 `smooth_seasonal`。这很适合在论文里用来说明：pointwise 指标会把“系统性偏移但结构仍部分可用”的情形和真正的 utility degradation 混在一起。

## equal-score counterexamples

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

最值得写进正文或 appendix caption 的一句话是：

> 在 synthetic equal-score search 中，`pearson_r` 可以出现 `anchor_diff = 0` 但 `astrolabe_full_diff` 仍高达 `0.3161` 的反例，说明单一相关性视角会把结构明显不同的预测视为同分。
