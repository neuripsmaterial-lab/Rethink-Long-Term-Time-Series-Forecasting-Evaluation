# WS5 Synthetic Evidence Locking

- Search space: `6 regimes × 6 distortions × 5 severities × 8 seeds = 1440 synthetic forecasts`
- Pair space per regime-seed cell: `30 choose 2 = 435`
- Total pair candidates evaluated: `20880`
- Anchor fixed for Fig. 3 case selection: `pearson_r`
- Primary filter: `anchor_diff <= 1e-6` and `correlation_gap <= 0.02`
- Since the anchor is `pearson_r`, `correlation_gap` is numerically identical to `anchor_diff`; the explicit `<= 0.02` rule is retained as a reporting guardrail.
- Qualified equal-anchor pairs: `2208`
- Selected case ID: `fig3_case__bursty_event_heavy__seed7__bias_1p25__vs__scale_0p25`
- Selected regime/seed: `bursty_event_heavy / 7`
- Selected pair: `bias@1.25` vs `scale@0.25`
- Selected metrics: `anchor_diff=0.000000`, `astrolabe_full_diff=0.340910`, `proxy_utility_score_diff=0.180150`

This package is intended to make Figure 3 reproducible from raw CSV outputs rather than from prose summaries.
