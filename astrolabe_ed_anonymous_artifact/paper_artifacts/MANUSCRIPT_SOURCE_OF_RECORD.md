# Manuscript Source of Record

This file is the reviewer-facing boundary for the current manuscript evidence.
If a legacy aggregate file disagrees with the files listed here, use this list
and `docs/source_of_record.md` as the current authority.

## Current Source Tables

- `source_tables/02_real_audit_clean.csv`
- `source_tables/03_real_metric_disagreement.csv`
- `source_tables/04_real_near_tie_pairs.csv`
- `source_tables/05_normalization_sensitivity.csv`
- `source_tables/06_modern_sanity_vs_real_best.csv`
- `source_tables/06_modern_sanity_provenance.md`
- `source_tables/07_loss_audit_seed_mean.csv`
- `source_tables/08_loss_best_vs_mse.csv`
- `source_tables/09_synthetic_evidence_en.md`
- `source_tables/09_synthetic_evidence_zh.md`
- `source_tables/10_rank_flip_matrix.csv`
- `source_tables/11_proxy_utility_correlations.csv`
- `evidence/horizon_protocol/*.csv`
- `evidence/horizon_protocol/practical_horizon_protocol_common_datasets.yaml`

The directory `evidence/final_tables/` is a legacy aggregate archive. The two
rank/proxy rows still used by the manuscript have been copied into
`source_tables/10_rank_flip_matrix.csv` and
`source_tables/11_proxy_utility_correlations.csv`; other files in
`evidence/final_tables/` are not current source-of-record evidence.

## Expected Claim Checks

- Benchmark-grid horizon endpoint winner changes: `2/8`.
- Task-grounded practical-horizon endpoint winner changes: `7/8`.
- Oracle-global MAE versus ASTROLABE-Full winner disagreement: `5/6`.
- All compact dataset/scaling cells MAE versus ASTROLABE-Full disagreement:
  `9/12`.
- Rank disagreement: ASTROLABE-Full versus Pointwise baseline mean absolute
  rank difference `2.3583`, maximum `25`.
- Rank disagreement: Pointwise baseline versus Proxy Utility mean absolute rank
  difference `4.7782`, maximum `28`.
- Proxy Utility correlations: Pointwise baseline `0.3615`, ASTROLABE-Min
  `0.7251`, ASTROLABE-Full `0.8362`.
- Top normalization absolute ASTROLABE-Full deltas:
  `traffic/patchtst +0.050328`, `weather/patchtst -0.041680`,
  `exchange/dlinear +0.028381`, `ettm1/patchtst +0.013649`,
  `etth1/patchtst -0.009621`.
- Positive loss-prior improvements over MSE are the rows in
  `source_tables/08_loss_best_vs_mse.csv` with
  `delta_astrolabe_full_vs_mse > 0`.
- TimesFM beats the best compact baseline on ASTROLABE-Full and MAE for
  `traffic` and `weather` only in the retained bounded model-scope sanity
  slice.

Run the hard check:

```bash
python scripts/assert_manuscript_claims.py \
  --artifact-root paper_artifacts \
  --expectations configs/claim_expectations.json
```
